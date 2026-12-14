"""
Training Loop for RHIZO-NET Segmentation Models (Stage 2)
=========================================================

Supports all segmentation architectures from ``rhizo_architectures`` with:
- Proper validation split evaluation (best checkpoint selected by ``val_loss``)
- Staged curriculum activation (BCE+Dice -> +clDice -> +Focal -> +PIET) or BCEDiceLoss
- Safe ``torch.amp`` mixed precision and dtype-safe checkpoint ensemble averaging
- Automatic model-kwarg filtering via ``rhizo_architectures.create_model``
"""

import argparse
import inspect
import math
import os
from collections import defaultdict
from pathlib import Path

import yaml
import torch

from .model import RhizoUNet
from .rhizo_attention_net import RhizoAttentionNet
from .dual_stream_root_net import DualStreamRootNet
from .rhizo_hybrid_transformer import RhizoHybridTransformer
from .losses import TopologyAwareLoss, BCEDiceLoss
from .dataset import create_multi_dataset_loader, KAGGLE_DATASET_PATHS

MODEL_REGISTRY = {
    "rhizo_unet": RhizoUNet,
    "rhizo_attention_net": RhizoAttentionNet,
    "dual_stream_root_net": DualStreamRootNet,
    "rhizo_hybrid_transformer": RhizoHybridTransformer,
}


def create_model(model_name: str, **kwargs):
    """Instantiate a registered segmentation model passing only accepted kwargs."""
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(MODEL_REGISTRY.keys())}")
    cls = MODEL_REGISTRY[model_name]
    accepted = set(inspect.signature(cls.__init__).parameters.keys()) - {"self"}
    filtered = {k: v for k, v in kwargs.items() if k in accepted}
    return cls(**filtered)


def compute_metrics(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5):
    pred_binary = (torch.sigmoid(pred) > threshold).float()
    target_binary = target.float()

    intersection = (pred_binary * target_binary).sum()
    union = pred_binary.sum() + target_binary.sum() - intersection
    iou = (intersection + 1e-8) / (union + 1e-8)
    dice = (2.0 * intersection + 1e-8) / (pred_binary.sum() + target_binary.sum() + 1e-8)

    tp = intersection
    fp = (pred_binary * (1.0 - target_binary)).sum()
    fn = ((1.0 - pred_binary) * target_binary).sum()
    precision = (tp + 1e-8) / (tp + fp + 1e-8)
    recall = (tp + 1e-8) / (tp + fn + 1e-8)

    return {
        "iou": iou.item(),
        "dice": dice.item(),
        "precision": precision.item(),
        "recall": recall.item(),
    }


class CosineWarmupScheduler:
    """Cosine annealing with linear warmup."""

    def __init__(self, optimizer, warmup_epochs: int, total_epochs: int, min_lr: float = 1e-6):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        self.base_lrs = [pg["lr"] for pg in optimizer.param_groups]

    def step(self, epoch: int):
        if epoch < self.warmup_epochs:
            scale = (epoch + 1) / max(self.warmup_epochs, 1)
        else:
            progress = (epoch - self.warmup_epochs) / max(self.total_epochs - self.warmup_epochs, 1)
            scale = 0.5 * (1.0 + math.cos(math.pi * progress))

        for pg, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            pg["lr"] = max(self.min_lr, base_lr * scale)


def _curriculum_scales(epoch: int, total_epochs: int):
    """Compute progressive loss scaling factors across 4 curriculum phases."""
    if total_epochs <= 1:
        return 1.0, 1.0, 1.0
    frac = (epoch + 1) / total_epochs
    cldice_scale = 1.0 if frac > 0.25 else 0.0
    focal_scale = 1.0 if frac > 0.50 else 0.0
    piet_scale = 1.0 if frac > 0.75 else 0.0
    return cldice_scale, focal_scale, piet_scale


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, epoch: int, total_epochs: int, curriculum: bool = True):
    model.train()
    total_loss = 0.0
    metrics = defaultdict(float)
    num_batches = 0
    supports_deep = "return_deep" in inspect.signature(model.forward).parameters
    supports_scales = isinstance(criterion, TopologyAwareLoss)
    cl_s, foc_s, piet_s = _curriculum_scales(epoch, total_epochs) if curriculum else (1.0, 1.0, 1.0)

    for batch in loader:
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, enabled=scaler is not None):
            if supports_deep:
                pred, deep = model(images, return_deep=True)
                loss = (
                    criterion(pred, masks, deep, cldice_scale=cl_s, focal_scale=foc_s, piet_scale=piet_s)
                    if supports_scales
                    else criterion(pred, masks)
                )
            else:
                pred = model(images)
                loss = (
                    criterion(pred, masks, cldice_scale=cl_s, focal_scale=foc_s, piet_scale=piet_s)
                    if supports_scales
                    else criterion(pred, masks)
                )

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        total_loss += float(loss.item())
        batch_metrics = compute_metrics(pred, masks)
        for k, v in batch_metrics.items():
            metrics[k] += v
        num_batches += 1

    avg_loss = total_loss / max(num_batches, 1)
    return avg_loss, {k: v / max(num_batches, 1) for k, v in metrics.items()}


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    metrics = defaultdict(float)
    num_batches = 0

    for batch in loader:
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)
        raw_out = model(images)
        pred = raw_out[0] if isinstance(raw_out, tuple) else raw_out
        loss = criterion(pred, masks)
        total_loss += float(loss.item())
        for k, v in compute_metrics(pred, masks).items():
            metrics[k] += v
        num_batches += 1

    return total_loss / max(num_batches, 1), {k: v / max(num_batches, 1) for k, v in metrics.items()}


def average_checkpoints(checkpoint_paths):
    """Average floating-point state_dict tensors while preserving integer buffers."""
    states = [torch.load(p, map_location="cpu", weights_only=True) for p in checkpoint_paths]
    if not states:
        return None
    ensemble = {}
    n = len(states)
    for key, val in states[0].items():
        if val.is_floating_point():
            acc = sum(s[key].float() for s in states) / n
            ensemble[key] = acc.to(dtype=val.dtype)
        else:
            ensemble[key] = states[-1][key].clone()
    return ensemble


def _build_criterion(loss_cfg: dict):
    loss_type = loss_cfg.get("type", "topology_aware")
    if loss_type == "bce_dice":
        return BCEDiceLoss(
            bce_weight=loss_cfg.get("bce_weight", 0.5),
            dice_weight=loss_cfg.get("dice_weight", 0.5),
            smooth=loss_cfg.get("smooth", 1.0),
        )
    return TopologyAwareLoss(
        bce_weight=loss_cfg.get("bce_weight", 0.25),
        dice_weight=loss_cfg.get("dice_weight", 0.25),
        cldice_weight=loss_cfg.get("cldice_weight", 0.35),
        focal_weight=loss_cfg.get("focal_weight", 0.10),
        piet_weight=loss_cfg.get("piet_weight", 0.05),
        smooth=loss_cfg.get("smooth", 1.0),
    )


def train(config_path=None, model_name="rhizo_unet", output_dir="./outputs"):
    if config_path:
        with open(config_path, encoding="utf-8") as f:
            config = yaml.safe_load(f)
    else:
        config = {
            "training": {
                "batch_size": 8,
                "num_epochs": 20,
                "learning_rate": 0.001,
                "weight_decay": 0.0001,
                "warmup_epochs": 3,
                "tile_size": 512,
                "loss": {"type": "topology_aware"},
            },
            "model": {"features": [16, 32, 64, 128, 256]},
            "data": {"num_workers": 4, "seed": 42},
        }

    train_cfg = config.get("training", {})
    model_cfg = config.get("model", {})
    data_cfg = config.get("data", {})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = create_model(model_name, in_channels=3, out_channels=1, **model_cfg).to(device)

    dataset_dirs = {}
    kaggle_base = data_cfg.get("kaggle_input_base", "/kaggle/input")
    for ds in data_cfg.get("datasets", []):
        path = ds.get("path", "")
        full_path = f"{kaggle_base}/{path}" if not os.path.isabs(path) else path
        if os.path.exists(full_path):
            dataset_dirs[ds.get("name", path)] = full_path

    if not dataset_dirs:
        dataset_dirs = {k: v for k, v in KAGGLE_DATASET_PATHS.items() if os.path.exists(v)}

    if not dataset_dirs:
        print("No datasets found on disk; skipping training loop.")
        return

    tile_size = train_cfg.get("tile_size", 512)
    batch_size = train_cfg.get("batch_size", 8)
    num_workers = data_cfg.get("num_workers", 4)
    seed = data_cfg.get("seed", 42)

    train_loader = create_multi_dataset_loader(dataset_dirs, "train", tile_size, batch_size, num_workers, seed)
    val_loader = create_multi_dataset_loader(dataset_dirs, "val", tile_size, batch_size, num_workers, seed)

    criterion = _build_criterion(train_cfg.get("loss", {}))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg.get("learning_rate", 0.001),
        weight_decay=train_cfg.get("weight_decay", 0.0001),
    )
    num_epochs = train_cfg.get("num_epochs", 20)
    scheduler = CosineWarmupScheduler(optimizer, train_cfg.get("warmup_epochs", 3), num_epochs)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    output_path = Path(output_dir)
    (output_path / "weights").mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    checkpoints = []

    for epoch in range(num_epochs):
        scheduler.step(epoch)
        train_loss, train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, epoch, num_epochs
        )
        val_loss, val_metrics = validate(model, val_loader, criterion, device)

        print(
            f"Epoch {epoch + 1}/{num_epochs} | "
            f"Train Loss: {train_loss:.4f} IoU: {train_metrics['iou']:.4f} | "
            f"Val Loss: {val_loss:.4f} IoU: {val_metrics['iou']:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), output_path / "weights" / f"{model_name}_best.pth")

        ckpt_path = output_path / "weights" / f"{model_name}_epoch_{epoch + 1}.pth"
        torch.save(model.state_dict(), ckpt_path)
        checkpoints.append(ckpt_path)
        if len(checkpoints) > 5:
            old = checkpoints.pop(0)
            if old.exists():
                old.unlink()

    ensemble_state = average_checkpoints(checkpoints)
    if ensemble_state is not None:
        torch.save(ensemble_state, output_path / "weights" / f"{model_name}_ensemble.pth")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--model", type=str, default="rhizo_unet", choices=list(MODEL_REGISTRY.keys()))
    parser.add_argument("--output", type=str, default="./outputs")
    args = parser.parse_args()
    train(args.config, args.model, args.output)

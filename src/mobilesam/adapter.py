"""
MobileSAM Adapter for RHIZO-NET (Stage 3: Uncertainty Routing)
=============================================================

Routes ambiguous patches (foreground confidence < threshold or normalized binary
Shannon entropy > entropy_threshold) to a MobileSAM prompt-based refiner.
"""

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_mask_confidence_and_entropy(probs: torch.Tensor):
    """
    Compute per-sample foreground-calibrated confidence and normalized binary entropy.

    Args:
        probs: Tensor of shape ``[B, 1, H, W]`` in ``[0, 1]``.

    Returns:
        (confidence [B], entropy [B])
    """
    eps = 1e-6
    p = probs.clamp(eps, 1.0 - eps)
    # Normalized binary Shannon entropy per pixel in [0, 1] (base 2)
    pixel_entropy = -(p * torch.log2(p) + (1.0 - p) * torch.log2(1.0 - p))
    certainty = torch.abs(2.0 * p - 1.0)

    active = (p > 0.1).float()
    active_count = active.sum(dim=[1, 2, 3])
    fg_conf = (certainty * active).sum(dim=[1, 2, 3]) / (active_count + eps)
    fg_ent = (pixel_entropy * active).sum(dim=[1, 2, 3]) / (active_count + eps)

    confidence = torch.where(active_count > 0, fg_conf, certainty.mean(dim=[1, 2, 3]))
    entropy = torch.where(active_count > 0, fg_ent, pixel_entropy.mean(dim=[1, 2, 3]))
    return confidence, entropy


class MobileSAMAdapter(nn.Module):
    """Uncertainty-gated fallback adapter wrapping MobileSAM."""

    def __init__(
        self,
        primary_model: nn.Module,
        mobilesam_weights: str = None,
        confidence_threshold: float = 0.50,
        entropy_threshold: float = 0.45,
    ):
        super().__init__()
        self.primary = primary_model
        self.confidence_threshold = confidence_threshold
        self.entropy_threshold = entropy_threshold
        self.sam_loaded = False

        if mobilesam_weights and Path(mobilesam_weights).exists():
            self._load_mobilesam(mobilesam_weights)

    def _load_mobilesam(self, weights_path: str) -> None:
        try:
            from ultralytics import SAM

            self.sam_model = SAM(weights_path)
            self.sam_loaded = True
        except ImportError:
            try:
                from mobile_sam import sam_model_registry, SamPredictor

                sam = sam_model_registry["vit_t"](checkpoint=weights_path)
                self.sam_predictor = SamPredictor(sam)
                self.sam_loaded = True
            except ImportError:
                self.sam_loaded = False

    def generate_point_prompts(self, prob_map: torch.Tensor, num_points: int = 5) -> np.ndarray:
        """Sample up to ``num_points`` ``(x, y)`` prompts weighted by pixel uncertainty."""
        uncertainty = 1.0 - torch.abs(prob_map - 0.5) * 2.0
        uncertainty_np = uncertainty.detach().squeeze().cpu().numpy()
        if uncertainty_np.ndim != 2:
            uncertainty_np = uncertainty_np.reshape(prob_map.shape[-2], prob_map.shape[-1])

        h, w = uncertainty_np.shape
        flat = np.clip(uncertainty_np.ravel(), a_min=0.0, a_max=None)
        total = float(flat.sum())
        if total <= 1e-8:
            # Uniform deterministic grid fallback
            ys = np.linspace(h * 0.2, h * 0.8, num_points, dtype=int)
            xs = np.full(num_points, w // 2, dtype=int)
            return np.stack([xs, ys], axis=1)

        probs = flat / total
        nonzero = int(np.count_nonzero(probs > 0))
        k = min(num_points, max(nonzero, 1))
        replace = nonzero < k
        indices = np.random.choice(len(probs), size=k, replace=replace, p=probs)
        return np.array([(int(idx % w), int(idx // w)) for idx in indices])

    def forward(self, images: torch.Tensor, force_sam: bool = False) -> torch.Tensor:
        with torch.no_grad() if not self.training else torch.enable_grad():
            raw_out = self.primary(images)
            primary_logits = raw_out[0] if isinstance(raw_out, tuple) else raw_out
            primary_probs = torch.sigmoid(primary_logits)
            confidence, entropy = compute_mask_confidence_and_entropy(primary_probs)

        needs_sam = (confidence < self.confidence_threshold) | (entropy > self.entropy_threshold)
        if not force_sam and (not self.sam_loaded or not bool(needs_sam.any())):
            return primary_logits

        outputs = []
        for i in range(images.size(0)):
            if (not needs_sam[i] and not force_sam) or not self.sam_loaded:
                outputs.append(primary_logits[i : i + 1])
                continue

            try:
                sam_mask = self._run_mobilesam(images[i], primary_probs[i])
                alpha = confidence[i].clamp(0.2, 0.8)
                blended = alpha * primary_probs[i : i + 1] + (1.0 - alpha) * sam_mask
                outputs.append(torch.logit(blended.clamp(1e-6, 1.0 - 1e-6)))
            except Exception:
                outputs.append(primary_logits[i : i + 1])

        return torch.cat(outputs, dim=0)

    def _run_mobilesam(self, image_tensor: torch.Tensor, prob_map: torch.Tensor) -> torch.Tensor:
        # Un-normalize approximately into uint8 [0, 255] if standardized
        img = image_tensor.detach().permute(1, 2, 0).cpu().numpy()
        if img.min() < 0.0 or img.max() <= 1.0:
            img_min, img_max = img.min(), img.max()
            if img_max > img_min:
                img = (img - img_min) / (img_max - img_min)
        image_np = np.clip(img * 255.0, 0, 255).astype(np.uint8)

        points = self.generate_point_prompts(prob_map)
        labels = np.ones(len(points), dtype=np.int32)

        if hasattr(self, "sam_predictor"):
            self.sam_predictor.set_image(image_np)
            masks, scores, _ = self.sam_predictor.predict(
                point_coords=points,
                point_labels=labels,
                multimask_output=True,
            )
            mask = masks[int(scores.argmax())]
        elif hasattr(self, "sam_model"):
            results = self.sam_model.predict(image_np, points=points, labels=labels)
            mask = results[0].masks.data[0].cpu().numpy()
        else:
            return prob_map.unsqueeze(0)

        mask_tensor = torch.from_numpy(mask.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(image_tensor.device)
        if mask_tensor.shape[2:] != image_tensor.shape[1:]:
            mask_tensor = F.interpolate(mask_tensor, size=image_tensor.shape[1:], mode="bilinear", align_corners=False)
        return mask_tensor

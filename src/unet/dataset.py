"""
Multi-Dataset Loader for RHIZO-NET Root Segmentation (Stage 1)
==============================================================

Unified dataset loader supporting all 6 root imagery benchmarks with:
- Deterministic train / val / test splitting (default 70% / 15% / 15%)
- Support for both {0, 1} and {0, 255} binary mask encodings
- ImageNet normalization across both Albumentations and PyTorch-only fallbacks
- Single-dimension tile crop protection (h > tile_size OR w > tile_size)
"""

import random
from pathlib import Path
from typing import List, Dict, Optional

import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset

try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    HAS_ALBUM = True
except ImportError:
    HAS_ALBUM = False


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class RootDatasetAdapter:
    """Base adapter for loading image/mask path pairs."""

    def __init__(self, root_dir: str, split: str = "train"):
        self.root_dir = Path(root_dir)
        self.split = split
        self.samples: List[Dict[str, str]] = []

    def load_samples(self) -> List[Dict[str, str]]:
        raise NotImplementedError


class PNGMaskAdapter(RootDatasetAdapter):
    """Adapter for datasets with paired image and mask directories."""

    def __init__(self, root_dir, split="train", image_dir="images", mask_dir="masks"):
        super().__init__(root_dir, split)
        self.image_dir = image_dir
        self.mask_dir = mask_dir

    def load_samples(self) -> List[Dict[str, str]]:
        img_dir = self.root_dir / self.image_dir
        mask_dir = self.root_dir / self.mask_dir

        if not img_dir.exists():
            for alt in ["Images", "imgs", "img", "train_images", "raw"]:
                alt_dir = self.root_dir / alt
                if alt_dir.exists():
                    img_dir = alt_dir
                    break

        if not mask_dir.exists():
            for alt in ["Masks", "labels", "annotations", "segmentation", "train_masks"]:
                alt_dir = self.root_dir / alt
                if alt_dir.exists():
                    mask_dir = alt_dir
                    break

        if not img_dir.exists() or not mask_dir.exists():
            return []

        img_extensions = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
        images = {f.stem: str(f) for f in img_dir.iterdir() if f.suffix.lower() in img_extensions}
        masks = {f.stem: str(f) for f in mask_dir.iterdir() if f.suffix.lower() in img_extensions}

        return [{"image": images[stem], "mask": masks[stem]} for stem in sorted(set(images) & set(masks))]


class AutoDetectAdapter(RootDatasetAdapter):
    """Recursively detects paired image-mask folders or filename-paired masks."""

    def load_samples(self) -> List[Dict[str, str]]:
        split_dir = self.root_dir / self.split
        if split_dir.exists():
            direct = PNGMaskAdapter(split_dir, self.split).load_samples()
            if direct:
                return direct

        adapter = PNGMaskAdapter(self.root_dir, self.split)
        samples = adapter.load_samples()
        if samples:
            return samples

        for subdir in sorted(self.root_dir.rglob("*")):
            if subdir.is_dir() and subdir.name.lower() in ("images", "image", "imgs", "raw"):
                parent = subdir.parent
                for mask_name in ("masks", "mask", "labels", "annotations", "segmentation"):
                    mask_dir = parent / mask_name
                    if mask_dir.exists():
                        samples.extend(
                            PNGMaskAdapter(parent, self.split, image_dir=subdir.name, mask_dir=mask_name).load_samples()
                        )

        if not samples:
            img_extensions = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
            all_files = sorted(f for f in self.root_dir.rglob("*") if f.suffix.lower() in img_extensions)
            by_stem = {f.stem.lower(): f for f in all_files}
            for f in all_files:
                stem = f.stem.lower()
                for token in ("_mask", "_label", "_seg", "mask_", "label_"):
                    if token in stem:
                        candidate = stem.replace(token, "")
                        match = by_stem.get(candidate)
                        if match is not None and match != f:
                            samples.append({"image": str(match), "mask": str(f)})
                            break
        return samples


def split_samples(
    samples: List[Dict[str, str]],
    split: str = "train",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> List[Dict[str, str]]:
    """Deterministically partition a sample list into train / val / test splits."""
    if not samples:
        return []
    ordered = list(samples)
    rng = random.Random(seed)
    rng.shuffle(ordered)

    n = len(ordered)
    n_train = max(1, int(round(n * train_ratio)))
    n_val = max(0, int(round(n * val_ratio)))
    if split == "train":
        return ordered[:n_train]
    if split == "val":
        subset = ordered[n_train : n_train + n_val]
        return subset if subset else ordered[-1:]
    if split == "test":
        subset = ordered[n_train + n_val :]
        return subset if subset else ordered[-1:]
    raise ValueError(f"Unknown split '{split}'. Expected 'train', 'val', or 'test'.")


def get_train_augmentations(tile_size: int = 512):
    if not HAS_ALBUM:
        return None
    return A.Compose([
        A.RandomCrop(height=tile_size, width=tile_size, p=1.0),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.Affine(translate_percent=(-0.05, 0.05), scale=(0.9, 1.1), rotate=(-15, 15), p=0.5),
        A.OneOf([
            A.CLAHE(clip_limit=4.0, p=0.3),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.3, p=0.3),
            A.RandomGamma(gamma_limit=(80, 120), p=0.3),
        ], p=0.5),
        A.Normalize(mean=IMAGENET_MEAN.tolist(), std=IMAGENET_STD.tolist()),
        ToTensorV2(),
    ])


def get_val_augmentations(tile_size: int = 512):
    if not HAS_ALBUM:
        return None
    return A.Compose([
        A.CenterCrop(height=tile_size, width=tile_size, p=1.0),
        A.Normalize(mean=IMAGENET_MEAN.tolist(), std=IMAGENET_STD.tolist()),
        ToTensorV2(),
    ])


class RootSegmentationDataset(Dataset):
    """Unified root segmentation dataset with deterministic splitting and ImageNet normalization."""

    def __init__(
        self,
        root_dir: str,
        dataset_name: str = "auto",
        split: str = "train",
        tile_size: int = 512,
        transform=None,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        seed: int = 42,
        samples: Optional[List[Dict[str, str]]] = None,
    ):
        self.root_dir = Path(root_dir)
        self.dataset_name = dataset_name
        self.split = split
        self.tile_size = tile_size
        self.transform = transform

        if samples is not None:
            self.samples = list(samples)
        else:
            raw_samples = AutoDetectAdapter(self.root_dir, split).load_samples()
            # Split only if directory did not already isolate train/val/test subfolders
            has_split_dir = (self.root_dir / split).exists()
            self.samples = raw_samples if has_split_dir else split_samples(raw_samples, split, train_ratio, val_ratio, seed)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        sample = self.samples[idx]
        image = np.array(Image.open(sample["image"]).convert("RGB"))

        raw_mask = np.array(Image.open(sample["mask"]).convert("L"))
        thresh = 0.5 if raw_mask.max() <= 1 else 127.0
        mask = (raw_mask > thresh).astype(np.float32)

        h, w = image.shape[:2]
        if h < self.tile_size or w < self.tile_size:
            pad_h = max(self.tile_size - h, 0)
            pad_w = max(self.tile_size - w, 0)
            image = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
            mask = np.pad(mask, ((0, pad_h), (0, pad_w)), mode="reflect")

        if self.transform and HAS_ALBUM:
            transformed = self.transform(image=image, mask=mask)
            image_t = transformed["image"]
            mask_t = transformed["mask"]
        else:
            h_cur, w_cur = image.shape[:2]
            if h_cur > self.tile_size or w_cur > self.tile_size:
                if self.split == "train":
                    top = random.randint(0, h_cur - self.tile_size)
                    left = random.randint(0, w_cur - self.tile_size)
                else:
                    top = (h_cur - self.tile_size) // 2
                    left = (w_cur - self.tile_size) // 2
                image = image[top : top + self.tile_size, left : left + self.tile_size]
                mask = mask[top : top + self.tile_size, left : left + self.tile_size]

            img_norm = (image.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
            image_t = torch.from_numpy(img_norm.transpose(2, 0, 1))
            mask_t = torch.from_numpy(mask)

        if mask_t.dim() == 2:
            mask_t = mask_t.unsqueeze(0)

        return {
            "image": image_t,
            "mask": mask_t,
            "dataset": self.dataset_name,
            "path": sample["image"],
        }


def create_multi_dataset_loader(
    dataset_dirs: Dict[str, str],
    split: str = "train",
    tile_size: int = 512,
    batch_size: int = 8,
    num_workers: int = 4,
    seed: int = 42,
) -> DataLoader:
    """Create a unified DataLoader from multiple root imagery datasets."""
    transform = get_train_augmentations(tile_size) if split == "train" else get_val_augmentations(tile_size)

    datasets = []
    for name, path in dataset_dirs.items():
        ds = RootSegmentationDataset(path, name, split, tile_size, transform, seed=seed)
        if len(ds) > 0:
            datasets.append(ds)

    if not datasets:
        raise ValueError("No datasets found! Check dataset paths.")

    combined = ConcatDataset(datasets)
    return DataLoader(
        combined,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=(split == "train" and len(combined) >= batch_size),
        generator=torch.Generator().manual_seed(seed),
    )


KAGGLE_DATASET_PATHS = {
    "rootnav2": "/kaggle/input/rhizonet-rootnav2",
    "prmi": "/kaggle/input/rhizonet-prmi",
    "deeprootlab": "/kaggle/input/rhizonet-deeprootlab",
    "seminal_root_angle": "/kaggle/input/rhizonet-seminalrootangle",
    "chicory": "/kaggle/input/rhizonet-chicory",
    "grassland": "/kaggle/input/rhizonet-grassland",
}

"""Compatibility re-export for RHIZO-NET losses from rhizo_architectures."""

import sys
from pathlib import Path

_ARCH_REPO = Path(__file__).resolve().parents[3] / "RhizoWhisperer-Model-Architectures"
if _ARCH_REPO.exists() and str(_ARCH_REPO) not in sys.path:
    sys.path.insert(0, str(_ARCH_REPO))

from rhizo_architectures.losses import (  # noqa: E402, F401
    DiceLoss,
    BCEDiceLoss,
    FocalLoss,
    soft_skeletonize,
    clDiceLoss,
    PhysicsInformedEdaphicTransportLoss,
    TopologyAwareLoss,
)

__all__ = [
    "DiceLoss",
    "BCEDiceLoss",
    "FocalLoss",
    "soft_skeletonize",
    "clDiceLoss",
    "PhysicsInformedEdaphicTransportLoss",
    "TopologyAwareLoss",
]

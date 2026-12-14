"""Compatibility re-export for DualStreamRootNet from rhizo_architectures."""

import sys
from pathlib import Path

_ARCH_REPO = Path(__file__).resolve().parents[3] / "RhizoWhisperer-Model-Architectures"
if _ARCH_REPO.exists() and str(_ARCH_REPO) not in sys.path:
    sys.path.insert(0, str(_ARCH_REPO))

from rhizo_architectures.segmentation.dual_stream_root_net import (  # noqa: E402, F401
    AdaptiveContrastModule,
    HessianTubularityExtractor,
    CrossStreamAttentionFusion,
    DualStreamEncoder,
    DualStreamRootNet,
)

__all__ = [
    "AdaptiveContrastModule",
    "HessianTubularityExtractor",
    "CrossStreamAttentionFusion",
    "DualStreamEncoder",
    "DualStreamRootNet",
]

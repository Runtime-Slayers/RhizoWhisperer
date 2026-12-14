"""Compatibility re-export for RhizoAttentionNet from rhizo_architectures."""

import sys
from pathlib import Path

_ARCH_REPO = Path(__file__).resolve().parents[3] / "RhizoWhisperer-Model-Architectures"
if _ARCH_REPO.exists() and str(_ARCH_REPO) not in sys.path:
    sys.path.insert(0, str(_ARCH_REPO))

from rhizo_architectures.segmentation.rhizo_attention_net import (  # noqa: E402, F401
    OrientedTubularAttention,
    RootAwareSE,
    MultiScaleRootPyramid,
    RhizoAttnEncoderBlock,
    RhizoAttnDecoderBlock,
    RhizoAttentionNet,
)

__all__ = [
    "OrientedTubularAttention",
    "RootAwareSE",
    "MultiScaleRootPyramid",
    "RhizoAttnEncoderBlock",
    "RhizoAttnDecoderBlock",
    "RhizoAttentionNet",
]

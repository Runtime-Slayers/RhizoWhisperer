"""Compatibility re-export for RhizoUNet from rhizo_architectures."""

import sys
from pathlib import Path

_ARCH_REPO = Path(__file__).resolve().parents[3] / "RhizoWhisperer-Model-Architectures"
if _ARCH_REPO.exists() and str(_ARCH_REPO) not in sys.path:
    sys.path.insert(0, str(_ARCH_REPO))

from rhizo_architectures.segmentation.rhizo_unet import (  # noqa: E402, F401
    ConvBlock,
    EncoderBlock,
    DecoderBlock,
    RhizoUNet,
    count_parameters,
)

__all__ = ["ConvBlock", "EncoderBlock", "DecoderBlock", "RhizoUNet", "count_parameters"]

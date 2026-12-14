"""Compatibility re-export for RootGNNEncoder from rhizo_architectures."""

import sys
from pathlib import Path

_ARCH_REPO = Path(__file__).resolve().parents[3] / "RhizoWhisperer-Model-Architectures"
if _ARCH_REPO.exists() and str(_ARCH_REPO) not in sys.path:
    sys.path.insert(0, str(_ARCH_REPO))

from rhizo_architectures.graph.gnn_encoder import RootGNNEncoder  # noqa: E402, F401

__all__ = ["RootGNNEncoder"]

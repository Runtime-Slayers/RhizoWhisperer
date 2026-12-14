"""Utility helpers for SoilGrids, Kaggle, and visualization."""

__all__ = [
    "plot_root_segmentation",
    "plot_root_graph",
    "plot_pipeline_summary",
    "fetch_soilgrids_data",
    "fetch_soilgrids_with_metadata",
    "is_kaggle_environment",
    "setup_kaggle_env",
]


def __getattr__(name: str):
    if name in ("plot_root_segmentation", "plot_root_graph", "plot_pipeline_summary"):
        from . import visualization

        return getattr(visualization, name)
    if name in ("fetch_soilgrids_data", "fetch_soilgrids_with_metadata"):
        from . import soilgrids_client

        return getattr(soilgrids_client, name)
    if name in ("is_kaggle_environment", "setup_kaggle_env"):
        from . import kaggle_utils

        return getattr(kaggle_utils, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

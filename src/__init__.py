"""RHIZO-NET: Root Health and Integrated Zonal Optimization Network."""

__version__ = "0.2.0"
__all__ = ["RhizoNetPipeline", "RhizoPredictionResult", "__version__"]


def __getattr__(name: str):
    if name in ("RhizoNetPipeline", "RhizoPredictionResult"):
        from .pipeline import RhizoNetPipeline, RhizoPredictionResult

        return RhizoNetPipeline if name == "RhizoNetPipeline" else RhizoPredictionResult
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

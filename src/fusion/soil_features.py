"""
SoilGrids Feature Preprocessing & Vector Assembly
=================================================

Converts ISRIC SoilGrids mapped units into conventional agronomic units and
builds the calibrated 17-element numerical vector for RhizoFusionNet.
"""

from collections import defaultdict
from typing import Dict
import numpy as np


SOILGRIDS_CONVERSIONS = {
    "bdod": 0.01,       # cg/cm^3 -> kg/dm^3
    "cec": 0.1,         # mmol(c)/kg -> cmol(c)/kg
    "clay": 0.1,        # g/kg -> %
    "nitrogen": 0.01,   # cg/kg -> g/kg
    "soc": 0.1,         # dg/kg -> g/kg
    "phh2o": 0.1,       # pH*10 -> pH
    "wv0033": 0.1,      # vol permille -> vol %
}


def process_soilgrids_features(raw_soil_data: Dict[str, float]) -> Dict[str, float]:
    """
    Convert raw SoilGrids mapped values into standard agronomic units.

    Supports both unsuffixed keys (``bdod``) and depth-suffixed keys
    (``bdod_0-5cm``), computing topsoil/mean base keys automatically when only
    depth-suffixed keys are supplied.
    """
    converted: Dict[str, float] = {}
    grouped = defaultdict(list)

    for key, val in raw_soil_data.items():
        if key.startswith("_") or not isinstance(val, (int, float)):
            continue
        base_key = key.split("_")[0]
        factor = SOILGRIDS_CONVERSIONS.get(base_key, 1.0)
        scaled = float(val) * factor
        converted[key] = scaled
        if "_" in key:
            grouped[base_key].append(scaled)

    for base_key, vals in grouped.items():
        if base_key not in converted and vals:
            converted[base_key] = float(sum(vals) / len(vals))

    return converted


def build_numerical_vector(
    soil_features: Dict[str, float],
    phenotype_features: Dict[str, float],
) -> np.ndarray:
    """Build the 17-element float32 vector expected by RhizoFusionNet."""
    vector = [
        soil_features.get("bdod", 1.35),
        soil_features.get("cec", 18.0),
        soil_features.get("clay", 32.0),
        soil_features.get("nitrogen", 1.4),
        soil_features.get("soc", 11.0),
        soil_features.get("phh2o", 7.2),
        soil_features.get("wv0033", 22.0),
        phenotype_features.get("mean_tortuosity", 1.1),
        phenotype_features.get("mean_branch_length", 25.0),
        phenotype_features.get("total_root_length", 500.0),
        phenotype_features.get("tip_count", 15.0),
        phenotype_features.get("junction_count", 10.0),
        phenotype_features.get("seminal_angle", 45.0),
        phenotype_features.get("sholl_max_intersections", 8.0),
        phenotype_features.get("sholl_critical_radius", 100.0),
        phenotype_features.get("mean_pixel_intensity", 120.0),
        phenotype_features.get("stdev_pixel_intensity", 35.0),
    ]
    return np.array(vector, dtype=np.float32)

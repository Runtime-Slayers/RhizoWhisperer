"""
Climate-Adaptive Root Resiliency & Water-Stress Simulator (CARRS, Stage 9)
==========================================================================

Models root hydraulic conductivity (K_rh), water uptake flux, and Drought
Resilience Index (DRI in [0, 1]) under IPCC RCP 4.5 and RCP 8.5 scenarios.
"""

import math
from typing import Dict, Any, List


def simulate_climate_water_stress(
    phenotype_features: Dict[str, Any],
    soil_water_potential_kpa: float = -500.0,
    rcp_scenario: str = "RCP 8.5",
    pixel_to_cm: float = 0.05,
) -> Dict[str, Any]:
    """Simulate instantaneous root water-uptake flux and Drought Resilience Index."""
    raw_px = phenotype_features.get(
        "total_root_length",
        phenotype_features.get("total_root_length_pixels", 200.0),
    )
    root_length_cm = max(float(raw_px) * pixel_to_cm, 1.0)
    seminal_angle = float(phenotype_features.get("seminal_angle", 45.0))
    tortuosity = max(float(phenotype_features.get("mean_tortuosity", 1.0)), 1e-3)

    angle_efficiency = max(0.5, 1.0 - abs(seminal_angle - 45.0) / 45.0)
    k_rh_base = 0.0025 * angle_efficiency / tortuosity

    if soil_water_potential_kpa > -100.0:
        stress_factor = 1.0
    elif soil_water_potential_kpa > -800.0:
        stress_factor = math.exp(0.002 * (soil_water_potential_kpa + 100.0))
    else:
        stress_factor = 0.15

    temp_multiplier = 1.25 if "8.5" in rcp_scenario else 1.10
    transpiration_demand = 8.5 * temp_multiplier

    water_flux = k_rh_base * root_length_cm * abs(soil_water_potential_kpa) * stress_factor * 0.01
    dri = min(1.0, (water_flux / (transpiration_demand + 1e-5)) * angle_efficiency)

    return {
        "rcp_scenario": rcp_scenario,
        "soil_water_potential_kpa": float(soil_water_potential_kpa),
        "hydraulic_conductivity_krh": float(k_rh_base),
        "water_uptake_flux_l_m2_day": float(water_flux),
        "transpiration_demand_mm_day": float(transpiration_demand),
        "drought_resilience_index": float(dri),
        "climate_resilience_class": "HIGH" if dri > 0.7 else ("MODERATE" if dri > 0.4 else "VULNERABLE"),
        "irrigation_alert_triggered": dri < 0.40,
    }


def simulate_seasonal_drought_trajectory(
    phenotype_features: Dict[str, Any],
    rcp_scenario: str = "RCP 8.5",
    days: int = 120,
) -> Dict[str, Any]:
    """Generate a 120-day seasonal DRI progression tracking irrigation triggers (DRI < 0.40)."""
    trajectory: List[float] = []
    first_alert_day = None
    max_drydown = -950.0 if "8.5" in rcp_scenario else -450.0

    for day in range(1, days + 1):
        psi = -50.0 + (max_drydown + 50.0) * (day / float(days))
        res = simulate_climate_water_stress(phenotype_features, soil_water_potential_kpa=psi, rcp_scenario=rcp_scenario)
        dri = res["drought_resilience_index"]
        trajectory.append(dri)
        if first_alert_day is None and dri < 0.40:
            first_alert_day = day

    return {
        "rcp_scenario": rcp_scenario,
        "days": days,
        "dri_trajectory": trajectory,
        "first_alert_day": first_alert_day,
        "final_dri": trajectory[-1] if trajectory else 0.0,
    }

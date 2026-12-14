"""
Rhizosphere Carbon Sequestration & Root Exudate Flux Predictor (RCS-Flux, Stage 10)
====================================================================================

Estimates annual root biomass carbon input, rhizodeposition exudate flux,
CO2-equivalent sequestration (t CO2e / ha / yr), and voluntary carbon credit revenue.
"""

from typing import Dict, Any


def _cylinder_volume_cm3(length_cm: float, diameter_mm: float) -> float:
    r_cm = (diameter_mm / 10.0) / 2.0
    return 3.141592653589793 * (r_cm ** 2) * length_cm


def calculate_root_carbon_sequestration(
    phenotype_features: Dict[str, Any],
    plant_density_per_ha: float = 80000.0,
    pixel_to_cm: float = 0.05,
    carbon_price_usd_per_ton: float = 20.0,
) -> Dict[str, Any]:
    """
    Calculate annual belowground root carbon sequestration and carbon credit value.
    """
    raw_px = phenotype_features.get(
        "total_root_length",
        phenotype_features.get("total_root_length_pixels", 200.0),
    )
    total_length_cm = float(raw_px) * pixel_to_cm
    avg_diameter_mm = 1.2
    root_volume_cm3 = _cylinder_volume_cm3(total_length_cm, avg_diameter_mm)

    root_dry_biomass_g = root_volume_cm3 * 0.12  # 0.12 g/cm^3 tissue density
    carbon_fraction = 0.44
    plant_carbon_g = root_dry_biomass_g * carbon_fraction

    field_root_carbon_kg_ha = (plant_carbon_g * plant_density_per_ha) / 1000.0
    exudate_carbon_kg_ha = field_root_carbon_kg_ha * 0.15
    total_carbon_sequestration_kg_ha = field_root_carbon_kg_ha + exudate_carbon_kg_ha

    co2_equivalent_tons_ha = (total_carbon_sequestration_kg_ha * 3.67) / 1000.0
    carbon_credit_value_usd_ha = co2_equivalent_tons_ha * carbon_price_usd_per_ton

    return {
        "root_volume_cm3": float(root_volume_cm3),
        "root_dry_biomass_g": float(root_dry_biomass_g),
        "field_root_carbon_kg_ha": float(field_root_carbon_kg_ha),
        "exudate_carbon_kg_ha": float(exudate_carbon_kg_ha),
        "total_carbon_sequestration_kg_ha": float(total_carbon_sequestration_kg_ha),
        "co2_equivalent_tons_ha": float(co2_equivalent_tons_ha),
        "carbon_price_usd_per_ton": float(carbon_price_usd_per_ton),
        "carbon_credit_value_usd_ha": float(carbon_credit_value_usd_ha),
    }

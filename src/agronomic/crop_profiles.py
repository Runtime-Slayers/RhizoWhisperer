"""
TNAU Crop Profiles & Blanket Recommendations
===========================================

Blanket NPK schedules calibrated to TNAU Crop Production Guides plus canonical
aliases and explicit error handling for unknown crops.
"""

from typing import Dict, Any


CROP_PROFILES = {
    "turmeric": {
        "name": "Turmeric",
        "scientific_name": "Curcuma longa",
        "blanket_npk_kg_ha": {"N": 25, "P2O5": 60, "K2O": 18},
        "fym_t_ha": 25,
        "biofertilizer": "Azospirillum @ 2 kg/ha basally",
        "notes": "Apply 25 t/ha FYM basally; requires early biofertilizer integration.",
    },
    "sorghum_irrigated": {
        "name": "Sorghum (Irrigated)",
        "scientific_name": "Sorghum bicolor",
        "blanket_npk_kg_ha": {"N": 90, "P2O5": 45, "K2O": 45},
        "split_n": "50:25:25% at 0, 15, and 30 Days After Sowing (DAS)",
        "notes": "Split N application @ 50:25:25% at 0, 15, and 30 DAS.",
    },
    "tomato_hybrid": {
        "name": "Tomato (Hybrid)",
        "scientific_name": "Solanum lycopersicum",
        "blanket_npk_kg_ha": {"N": 200, "P2O5": 250, "K2O": 250},
        "fertigation": "Daily water-soluble fertilizers (19:19:19, Urea) for 1 hour/day via drip",
        "notes": "Split via daily water soluble fertilizers.",
    },
    "groundnut_rainfed": {
        "name": "Groundnut (Rainfed)",
        "scientific_name": "Arachis hypogaea",
        "blanket_npk_kg_ha": {"N": 25, "P2O5": 50, "K2O": 75},
        "gypsum_kg_ha": 400,
        "gypsum_das": 45,
        "notes": "Requires 400 kg/ha Gypsum at 45 DAS to encourage pod formation (suppress if calcareous pH >= 8.2).",
    },
    "african_marigold": {
        "name": "African Marigold",
        "scientific_name": "Tagetes erecta",
        "blanket_npk_kg_ha": {"N": 45, "P2O5": 90, "K2O": 75},
        "top_dress_n_kg_ha": 45,
        "top_dress_das": 45,
        "notes": "Apply basal NPK, followed by 45 kg N/ha top dressing at 45 DAS.",
    },
    "wheat": {
        "name": "Wheat",
        "scientific_name": "Triticum aestivum",
        "blanket_npk_kg_ha": {"N": 120, "P2O5": 60, "K2O": 40},
        "split_n": "50:50% at basal and crown-root initiation (21 DAS)",
        "notes": "Apply 50% N + full P & K basally; top-dress 50% N at CRI stage (21 DAS).",
    },
}

CROP_ALIASES = {
    "sorghum": "sorghum_irrigated",
    "tomato": "tomato_hybrid",
    "groundnut": "groundnut_rainfed",
    "marigold": "african_marigold",
}

SPECIES_TO_ID = {
    "sorghum_irrigated": 0,
    "tomato_hybrid": 1,
    "turmeric": 2,
    "groundnut_rainfed": 3,
    "african_marigold": 4,
    "wheat": 5,
}


def resolve_crop_key(crop_key: str) -> str:
    """Resolve user-provided crop name or alias to canonical profile key."""
    clean = crop_key.strip().lower().replace(" ", "_")
    return CROP_ALIASES.get(clean, clean)


def get_crop_profile(crop_key: str, allow_default_fallback: bool = False) -> Dict[str, Any]:
    """Retrieve TNAU crop profile; raises ValueError if unknown unless fallback enabled."""
    canonical = resolve_crop_key(crop_key)
    if canonical in CROP_PROFILES:
        return CROP_PROFILES[canonical]
    if allow_default_fallback:
        return CROP_PROFILES["sorghum_irrigated"]
    raise ValueError(f"Unknown crop '{crop_key}'. Supported crops: {sorted(CROP_PROFILES.keys())}")

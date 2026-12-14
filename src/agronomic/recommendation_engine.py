"""
TNAU-Based Agronomic Recommendation Engine (Stage 8)
====================================================

Combines predicted deficiency class, TNAU Soil Fertility Ratings, crop blanket
NPK schedules, and morphological/pH lockout alerts (high pH, calcareous soil,
root clustering) aligned with ``configs/tnau_fertilizer_db.json``.
"""

from typing import Dict, Any
from .soil_rating import rate_soil_fertility
from .crop_profiles import get_crop_profile, resolve_crop_key


class TNAUAgronomicEngine:
    """Deterministic TNAU fertilizer & lockout intervention recommender."""

    def generate_recommendation(
        self,
        deficiency_class: str,
        crop_name: str,
        soil_n_kg_ha: float,
        soil_p_kg_ha: float,
        soil_k_kg_ha: float,
        soil_ph: float,
        soil_oc_pct: float = 0.5,
        root_clustering_detected: bool = False,
    ) -> Dict[str, Any]:
        soil_ratings = rate_soil_fertility(soil_n_kg_ha, soil_p_kg_ha, soil_k_kg_ha, soil_ph, soil_oc_pct)
        crop_key = resolve_crop_key(crop_name)
        crop = get_crop_profile(crop_key)
        blanket = crop["blanket_npk_kg_ha"].copy()
        adjusted_npk = {k: float(v) for k, v in blanket.items()}

        special_interventions = []
        notes = []

        # 1. Nitrogen differential adjustment
        if deficiency_class == "nitrogen_deficiency":
            if soil_ratings["N"] == "low":
                adjusted_npk["N"] *= 1.5
                notes.append("Soil N is Low + Model detected N deficiency -> Increased N by 50%.")
            elif soil_ratings["N"] == "medium":
                adjusted_npk["N"] *= 1.25
                notes.append("Soil N is Medium + Model detected N deficiency -> Increased N by 25%.")
            else:
                special_interventions.append({
                    "type": "lockout_warning",
                    "element": "Nitrogen",
                    "action": "Foliar 1-2% Urea Spray",
                    "reason": "High soil N with visual N deficiency indicates uptake lockout or leaching.",
                })
        else:
            if soil_ratings["N"] == "medium":
                adjusted_npk["N"] *= 0.85
            elif soil_ratings["N"] == "high":
                adjusted_npk["N"] *= 0.70

        # 2. Phosphorus differential adjustment & cluster-root mobility intervention
        if deficiency_class == "phosphorus_deficiency":
            if soil_ratings["P"] == "low":
                adjusted_npk["P2O5"] *= 1.5
                notes.append("Soil P is Low -> Increased P2O5 by 50% with localized root-zone placement.")
            elif soil_ratings["P"] == "medium":
                adjusted_npk["P2O5"] *= 1.25
                notes.append("Soil P is Medium -> Increased P2O5 by 25% with root-zone placement.")
            else:
                special_interventions.append({
                    "type": "lockout_warning",
                    "element": "Phosphorus",
                    "action": "Localized root-zone placement / 2% DAP foliar spray",
                    "reason": "High soil P with P-deficiency signals chemical fixation in soil matrix.",
                })
            if root_clustering_detected or soil_ratings["P"] == "low":
                special_interventions.append({
                    "type": "phosphorus_lockout",
                    "title": "Localized Root-Zone Superphosphate Placement",
                    "action": "Band superphosphate in root interception zone (avoid broadcast application)",
                    "reason": "Clustered root morphology / low P mobility limits soil-surface phosphate uptake.",
                })
        else:
            if soil_ratings["P"] == "medium":
                adjusted_npk["P2O5"] *= 0.85
            elif soil_ratings["P"] == "high":
                adjusted_npk["P2O5"] *= 0.70

        # 3. Potassium differential adjustment
        if deficiency_class == "potassium_deficiency":
            if soil_ratings["K"] == "low":
                adjusted_npk["K2O"] *= 1.5
                notes.append("Soil K is Low -> Increased K2O by 50%.")
            elif soil_ratings["K"] == "medium":
                adjusted_npk["K2O"] *= 1.25
                notes.append("Soil K is Medium -> Increased K2O by 25% + suspect pH/compaction lockout.")
            else:
                special_interventions.append({
                    "type": "lockout_warning",
                    "element": "Potassium",
                    "action": "Foliar 1% KNO3 spray to bypass soil matrix",
                    "reason": "High soil K with K-deficiency signals antagonistic cation lockout.",
                })
        else:
            if soil_ratings["K"] == "medium":
                adjusted_npk["K2O"] *= 0.85
            elif soil_ratings["K"] == "high":
                adjusted_npk["K2O"] *= 0.70

        # 4. Crop-specific TNAU agronomic protocols
        if crop_key == "groundnut_rainfed":
            if soil_ph >= 8.2:
                special_interventions.append({
                    "type": "calcareous_gypsum_suppression",
                    "title": "Gypsum Application Suppression",
                    "action": "Suppress standard 400 kg/ha Gypsum application at 45 DAS",
                    "reason": f"Alkaline calcareous soil (pH {soil_ph:.1f}). Gypsum risks severe pH elevation.",
                })
            else:
                special_interventions.append({
                    "type": "pod_development",
                    "title": "Gypsum Requirement",
                    "action": "Apply 400 kg/ha Gypsum at 45 DAS (peg formation stage)",
                    "reason": "Essential calcium supply directly to gynophore pod zone.",
                })
        elif crop_key == "sorghum_irrigated":
            special_interventions.append({
                "type": "split_n_schedule",
                "title": "3-Stage Split Nitrogen Management",
                "action": "Split N @ 50:25:25% (0, 15, and 30 DAS)",
                "reason": "Prevents volatilization and matches peak vegetative N demand.",
            })
        elif crop_key == "tomato_hybrid":
            special_interventions.append({
                "type": "drip_fertigation",
                "title": "Water-Soluble Drip Fertigation Protocol",
                "action": "Apply 19:19:19 + Urea daily for 1 hour/day via drip system",
                "reason": "Supports high nutrient demand during fruit set.",
            })
        elif crop_key == "turmeric":
            special_interventions.append({
                "type": "organic_rhizosphere",
                "title": "Organic Basal FYM & Azospirillum Integration",
                "action": "Apply 25 t/ha FYM + Azospirillum @ 2 kg/ha basally at planting",
                "reason": "Enhances rhizome elongation and rhizosphere microbial health.",
            })
        elif crop_key == "african_marigold":
            special_interventions.append({
                "type": "floral_top_dressing",
                "title": "Floral Top Dressing Schedule",
                "action": "Apply 45 kg N/ha top dressing at 45 DAS (flower-bud initiation)",
                "reason": "Boosts flower density and petal pigment concentration.",
            })

        # 5. Zinc-Iron Lockout Remediation (pH >= 8.5 OR high-pH root clustering)
        if (soil_ph >= 8.5 and deficiency_class == "micronutrient_deficiency") or (
            soil_ph >= 8.2 and root_clustering_detected and deficiency_class == "micronutrient_deficiency"
        ):
            special_interventions.append({
                "type": "micronutrient_protocol",
                "title": "Zinc-Iron Lockout Remediation (TNAU Protocol)",
                "action": "Foliar spray of 0.5% ZnSO4 + 1.0% FeSO4 + 0.1% Citric Acid at 60, 90, 120 DAP",
                "reason": f"Alkaline soil (pH {soil_ph:.1f}) fixes soil Zn/Fe; foliar spray restores bioavailability.",
            })

        return {
            "crop": crop["name"],
            "crop_key": crop_key,
            "deficiency_state": deficiency_class,
            "soil_ratings": soil_ratings,
            "blanket_recommendation_npk": blanket,
            "prescribed_recommendation_npk": {k: round(v, 1) for k, v in adjusted_npk.items()},
            "special_interventions": special_interventions,
            "notes": notes,
            "tnau_crop_notes": crop.get("notes", ""),
        }

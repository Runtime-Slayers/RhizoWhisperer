"""Unit and contract tests for the RhizoWhisperer 10-stage domain pipeline."""

import ast
import importlib.util
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_NUMPY = importlib.util.find_spec("numpy") is not None


class TestStaticContracts(unittest.TestCase):
    """Static syntax, config validity, and pure-Python agronomic/climate tests."""

    def test_all_python_files_parse(self):
        py_files = list((ROOT / "src").rglob("*.py"))
        self.assertGreater(len(py_files), 20)
        for p in py_files:
            ast.parse(p.read_text(encoding="utf-8"), filename=str(p))

    def test_tnau_db_json_valid(self):
        db = json.loads((ROOT / "configs/tnau_fertilizer_db.json").read_text(encoding="utf-8"))
        self.assertIn("blanket_recommendations", db)
        self.assertIn("micronutrient_interventions", db)

    def test_agronomic_engine_and_cluster_root_rules(self):
        from src.agronomic.recommendation_engine import TNAUAgronomicEngine
        from src.agronomic.crop_profiles import get_crop_profile

        engine = TNAUAgronomicEngine()
        # Verify cluster-root P lockout triggers localized placement
        rec_p = engine.generate_recommendation(
            deficiency_class="phosphorus_deficiency",
            crop_name="sorghum",
            soil_n_kg_ha=300.0,
            soil_p_kg_ha=9.0,
            soil_k_kg_ha=200.0,
            soil_ph=7.0,
            root_clustering_detected=True,
        )
        types = {item["type"] for item in rec_p["special_interventions"]}
        self.assertIn("phosphorus_lockout", types)
        self.assertEqual(rec_p["prescribed_recommendation_npk"]["P2O5"], 67.5)

        # Verify calcareous groundnut gypsum suppression at pH >= 8.2
        rec_gn = engine.generate_recommendation(
            deficiency_class="optimal",
            crop_name="groundnut",
            soil_n_kg_ha=260.0,
            soil_p_kg_ha=15.0,
            soil_k_kg_ha=200.0,
            soil_ph=8.4,
        )
        self.assertIn("calcareous_gypsum_suppression", {i["type"] for i in rec_gn["special_interventions"]})

        # Unknown crop must raise rather than silently return sorghum
        with self.assertRaises(ValueError):
            get_crop_profile("unknown_exotic_crop")

    def test_climate_and_carbon_key_consistency(self):
        from src.climate.carbon_sequestration import calculate_root_carbon_sequestration
        from src.climate.resiliency_simulator import simulate_climate_water_stress, simulate_seasonal_drought_trajectory

        feats_small = {"total_root_length": 200.0, "seminal_angle": 45.0, "mean_tortuosity": 1.0}
        feats_large = {"total_root_length": 2000.0, "seminal_angle": 45.0, "mean_tortuosity": 1.0}

        c_small = calculate_root_carbon_sequestration(feats_small)
        c_large = calculate_root_carbon_sequestration(feats_large)
        self.assertAlmostEqual(c_large["co2_equivalent_tons_ha"], 10.0 * c_small["co2_equivalent_tons_ha"], places=5)
        self.assertEqual(c_small["carbon_price_usd_per_ton"], 20.0)

        d_small = simulate_climate_water_stress(feats_small, rcp_scenario="RCP 8.5")
        d_large = simulate_climate_water_stress(feats_large, rcp_scenario="RCP 8.5")
        self.assertGreater(d_large["water_uptake_flux_l_m2_day"], d_small["water_uptake_flux_l_m2_day"])

        traj = simulate_seasonal_drought_trajectory(feats_small, rcp_scenario="RCP 8.5", days=120)
        self.assertEqual(len(traj["dri_trajectory"]), 120)

    def test_soilgrids_respects_offline_fallback_false(self):
        import src.utils.soilgrids_client as sg

        orig_requests = sg.HAS_REQUESTS
        try:
            sg.HAS_REQUESTS = False
            with self.assertRaises(RuntimeError):
                sg.fetch_soilgrids_with_metadata(11.0, 76.9, offline_fallback=False)
            props, src = sg.fetch_soilgrids_with_metadata(11.0, 76.9, offline_fallback=True)
            self.assertEqual(src, "offline_fallback")
            self.assertIn("phh2o", props)
        finally:
            sg.HAS_REQUESTS = orig_requests


@unittest.skipUnless(HAS_NUMPY, "NumPy not installed")
class TestTopologyAndSoilFeatures(unittest.TestCase):
    def test_soil_features_handles_depth_suffixes(self):
        from src.fusion.soil_features import process_soilgrids_features, build_numerical_vector

        raw = {"bdod_0-5cm": 140.0, "bdod_5-15cm": 150.0, "phh2o_0-5cm": 75.0, "_source": "api"}
        conv = process_soilgrids_features(raw)
        self.assertAlmostEqual(conv["bdod"], 1.45, places=4)
        self.assertAlmostEqual(conv["phh2o"], 7.5, places=4)
        vec = build_numerical_vector(conv, {})
        self.assertEqual(vec.shape, (17,))


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class TestEndToEndPipeline(unittest.TestCase):
    def test_pipeline_runs_with_real_graph_tensors(self):
        import numpy as np
        from src.pipeline import RhizoNetPipeline

        pipe = RhizoNetPipeline(model_type="rhizo_hybrid_transformer", device="cpu")
        img = np.zeros((128, 128, 3), dtype=np.uint8)
        res = pipe.predict(img, crop_name="sorghum")
        self.assertEqual(res.image_shape, (128, 128))
        self.assertIn("climate_resilience_class", res.climate_resilience)
        self.assertIn("co2_equivalent_tons_ha", res.carbon_sequestration)


if __name__ == "__main__":
    unittest.main()

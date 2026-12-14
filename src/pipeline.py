"""
RHIZO-NET Unified 10-Stage End-to-End Domain Pipeline API
=========================================================

Stage 1 : Image ingestion & ImageNet normalization (grayscale/RGBA-safe)
Stage 2 : Neural segmentation (RhizoUNet / RhizoAttentionNet / DualStreamRootNet / RhizoHybridTransformer)
Stage 3 : Uncertainty routing (foreground-calibrated MobileSAM fallback adapter)
Stage 4 : Morphological skeletonization + GRSR geodesic gap repair
Stage 5 : Morphometric & topological feature extraction (skan / 8-connected graph, Sholl, seminal angle)
Stage 6 : Graph encoding via RhizoGraphFormer (LPE + edge attention) or RootGNNEncoder
Stage 7 : ISRIC SoilGrids chemical integration + RhizoFusionNet 5-class diagnosis
Stage 8 : TNAU Agronomic Recommendation Engine (NPK + pH/calcareous/cluster-root lockout remediation)
Stage 9 : CARRS Climate-Adaptive Root Resiliency Simulation (RCP 4.5 / 8.5 DRI)
Stage 10: RCS-Flux Rhizosphere Carbon Sequestration & Farmer ROI Valuation
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image

from src.unet.model import RhizoUNet
from src.unet.rhizo_attention_net import RhizoAttentionNet
from src.unet.dual_stream_root_net import DualStreamRootNet
from src.unet.rhizo_hybrid_transformer import RhizoHybridTransformer
from src.unet.dataset import IMAGENET_MEAN, IMAGENET_STD

from src.mobilesam.adapter import MobileSAMAdapter
from src.topology.skeletonize import skeletonize_root_mask
from src.topology.reconstruct import reconstruct_root_gaps
from src.topology.graph_extract import extract_root_graph, graph_to_tensors
from src.topology.phenotype_features import extract_phenotype_features
from src.topology.seminal_angle import calculate_seminal_root_angle

from src.fusion.graph_transformer import RhizoGraphFormer
from src.fusion.gnn_encoder import RootGNNEncoder
from src.fusion.tensor_frame_model import RhizoFusionNet
from src.fusion.soil_features import process_soilgrids_features, build_numerical_vector

from src.agronomic.crop_profiles import SPECIES_TO_ID, resolve_crop_key
from src.agronomic.recommendation_engine import TNAUAgronomicEngine
from src.agronomic.roi_calculator import calculate_agronomic_roi
from src.climate.resiliency_simulator import simulate_climate_water_stress
from src.climate.carbon_sequestration import calculate_root_carbon_sequestration
from src.utils.soilgrids_client import fetch_soilgrids_with_metadata


@dataclass
class RhizoPredictionResult:
    """Typed output contract aggregating all 10 RHIZO-NET pipeline stages."""

    image_shape: Tuple[int, int]
    segmentation_mask: np.ndarray
    skeleton_mask: np.ndarray
    grsr_metadata: Dict[str, Any]
    graph_metadata: Dict[str, Any]
    phenotype_features: Dict[str, float]
    soil_features: Dict[str, float]
    soil_source: str
    fusion_weights_loaded: bool
    deficiency_class: str
    deficiency_probabilities: Dict[str, float]
    agronomic_recommendation: Dict[str, Any]
    climate_resilience: Dict[str, Any]
    carbon_sequestration: Dict[str, Any]
    economic_roi: Dict[str, Any]


def _normalize_image_array(image: Union[str, Path, np.ndarray, Image.Image]) -> Tuple[np.ndarray, torch.Tensor]:
    """Convert path/PIL/numpy image (RGB, grayscale, or RGBA) into RGB uint8 and normalized [1,3,H,W] tensor."""
    if isinstance(image, (str, Path)):
        img_rgb = np.array(Image.open(image).convert("RGB"))
    elif isinstance(image, Image.Image):
        img_rgb = np.array(image.convert("RGB"))
    else:
        arr = np.asarray(image)
        if arr.ndim == 2:
            img_rgb = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            img_rgb = arr[:, :, :3]
        elif arr.ndim == 3 and arr.shape[2] == 3:
            img_rgb = arr
        else:
            raise ValueError(f"Unsupported image shape {arr.shape}; expected [H,W], [H,W,3], or [H,W,4].")

    if img_rgb.dtype != np.uint8:
        scale = 255.0 if img_rgb.max() <= 1.0 else 1.0
        img_rgb = np.clip(img_rgb * scale, 0, 255).astype(np.uint8)

    norm = (img_rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(norm.transpose(2, 0, 1)).unsqueeze(0)
    return img_rgb, tensor


class RhizoNetPipeline:
    """Unified 10-Stage RHIZO-NET Inference Pipeline."""

    def __init__(
        self,
        model_type: str = "rhizo_attention_net",
        graph_encoder_type: str = "graph_former",
        device: Optional[str] = None,
        weights_dir: Optional[str] = None,
        mobilesam_weights: Optional[str] = None,
        soil_cache_dir: Optional[str] = None,
    ):
        self.model_type = model_type
        self.graph_encoder_type = graph_encoder_type
        self.soil_cache_dir = soil_cache_dir

        if device is None:
            if torch.cuda.is_available():
                try:
                    torch.zeros(1, device="cuda")
                    self.device = torch.device("cuda")
                except Exception:
                    self.device = torch.device("cpu")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        if model_type == "rhizo_unet":
            seg_model = RhizoUNet(3, 1)
        elif model_type == "rhizo_attention_net":
            seg_model = RhizoAttentionNet(3, 1)
        elif model_type == "dual_stream_root_net":
            seg_model = DualStreamRootNet(3, 1)
        elif model_type == "rhizo_hybrid_transformer":
            seg_model = RhizoHybridTransformer(3, 1, embed_dim=48, depth=2)
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

        self.segmentation_model = seg_model.to(self.device).eval()

        if graph_encoder_type == "graph_former":
            self.graph_encoder = RhizoGraphFormer(in_channels=8, hidden_dim=64, out_channels=128).to(self.device).eval()
        else:
            self.graph_encoder = RootGNNEncoder(in_channels=8, hidden_channels=64, out_channels=128, pool="mean").to(self.device).eval()

        self.fusion_net = RhizoFusionNet(num_numerical_features=17, num_classes=5).to(self.device).eval()

        self.fusion_weights_loaded = False
        if weights_dir and Path(weights_dir).exists():
            w_dir = Path(weights_dir)
            seg_file = w_dir / f"{model_type}_best.pth"
            if seg_file.exists():
                self.segmentation_model.load_state_dict(
                    torch.load(seg_file, map_location=self.device, weights_only=True)
                )
            gnn_file = w_dir / f"{graph_encoder_type}_best.pth"
            fusion_file = w_dir / "rhizo_fusion_net_best.pth"
            if gnn_file.exists() and fusion_file.exists():
                self.graph_encoder.load_state_dict(
                    torch.load(gnn_file, map_location=self.device, weights_only=True)
                )
                self.fusion_net.load_state_dict(
                    torch.load(fusion_file, map_location=self.device, weights_only=True)
                )
                self.fusion_weights_loaded = True

        self.mobilesam_adapter = MobileSAMAdapter(
            primary_model=self.segmentation_model,
            mobilesam_weights=mobilesam_weights,
        ).to(self.device).eval()
        self.agronomic_engine = TNAUAgronomicEngine()

    def predict(
        self,
        image: Union[str, Path, np.ndarray, Image.Image],
        lat: float = 11.0168,
        lon: float = 76.9558,
        crop_name: str = "sorghum_irrigated",
        species_id: Optional[int] = None,
        stage_id: int = 1,
        soil_n_kg_ha: Optional[float] = None,
        soil_p_kg_ha: Optional[float] = None,
        soil_k_kg_ha: Optional[float] = None,
        rcp_scenario: str = "RCP 8.5",
        soil_water_potential_kpa: float = -500.0,
    ) -> RhizoPredictionResult:
        # Stage 1: Ingestion & Normalization
        img_np, img_tensor = _normalize_image_array(image)
        h, w = img_np.shape[:2]
        img_tensor = img_tensor.to(self.device)

        # Stage 2-3: Segmentation + MobileSAM Uncertainty Routing
        with torch.no_grad():
            logits = self.mobilesam_adapter(img_tensor)
            probs = torch.sigmoid(logits)[0, 0].cpu().numpy()
            pred_mask = (probs > 0.5).astype(np.uint8) * 255

        # Stage 4: Skeletonization + GRSR Geodesic Gap Reconstruction
        raw_skeleton = skeletonize_root_mask(pred_mask)
        skeleton, grsr_meta = reconstruct_root_gaps(raw_skeleton)

        # Stage 5: Morphometric & Topological Extraction
        graph, graph_meta = extract_root_graph(skeleton)
        pheno_feats = extract_phenotype_features(graph, image=img_np, skeleton_mask=skeleton)
        pheno_feats["seminal_angle"] = calculate_seminal_root_angle(graph)

        # Stage 6: Graph Tensorization & Topological Encoding
        node_np, edge_idx_np, edge_attr_np = graph_to_tensors(graph, image_shape=(h, w))
        node_feats = torch.from_numpy(node_np).to(self.device)
        edge_index = torch.from_numpy(edge_idx_np).to(self.device)
        edge_attr = torch.from_numpy(edge_attr_np).to(self.device)

        # Stage 7: ISRIC SoilGrids Integration + Multi-Modal Fusion
        raw_soil, soil_source = fetch_soilgrids_with_metadata(lat, lon, cache_dir=self.soil_cache_dir)
        soil_feats = process_soilgrids_features(raw_soil)
        num_vec = torch.from_numpy(build_numerical_vector(soil_feats, pheno_feats)).unsqueeze(0).to(self.device)

        canonical_crop = resolve_crop_key(crop_name)
        resolved_species = SPECIES_TO_ID.get(canonical_crop, 0) if species_id is None else int(species_id)
        spec_tensor = torch.tensor([resolved_species], dtype=torch.long, device=self.device)
        stg_tensor = torch.tensor([int(stage_id)], dtype=torch.long, device=self.device)

        with torch.no_grad():
            if self.graph_encoder_type == "graph_former":
                graph_embed = self.graph_encoder(node_feats, edge_index, edge_attr=edge_attr)
            else:
                graph_embed = self.graph_encoder(node_feats, edge_index)
            fusion_logits = self.fusion_net(num_vec, spec_tensor, stg_tensor, graph_embed)
            deficiency_probs = torch.softmax(fusion_logits, dim=1)[0].cpu().numpy()

        class_names = [
            "optimal",
            "nitrogen_deficiency",
            "phosphorus_deficiency",
            "potassium_deficiency",
            "micronutrient_deficiency",
        ]
        pred_idx = int(np.argmax(deficiency_probs))
        pred_deficiency = class_names[pred_idx]
        prob_dict = {name: float(p) for name, p in zip(class_names, deficiency_probs)}

        # Stage 8: TNAU Agronomic Recommendation Engine
        # Use measured lab N/P/K when provided; otherwise estimate available N from SoilGrids
        # total N and use TNAU medium fertility baselines (not invalid CEC/BDOD proxies) for P & K.
        eff_n = float(soil_n_kg_ha) if soil_n_kg_ha is not None else float(soil_feats.get("nitrogen", 1.4) * 140.0)
        eff_p = float(soil_p_kg_ha) if soil_p_kg_ha is not None else 15.0
        eff_k = float(soil_k_kg_ha) if soil_k_kg_ha is not None else 180.0
        soil_ph = float(soil_feats.get("phh2o", 7.2))
        soil_oc_pct = float(soil_feats.get("soc", 11.0)) / 10.0  # g/kg -> %

        agronomic_rec = self.agronomic_engine.generate_recommendation(
            deficiency_class=pred_deficiency,
            crop_name=canonical_crop,
            soil_n_kg_ha=eff_n,
            soil_p_kg_ha=eff_p,
            soil_k_kg_ha=eff_k,
            soil_ph=soil_ph,
            soil_oc_pct=soil_oc_pct,
            root_clustering_detected=(pheno_feats.get("junction_count", 0) > 10),
        )
        agronomic_rec["npk_input_source"] = {
            "N": "lab_measured" if soil_n_kg_ha is not None else "soilgrids_total_n_proxy",
            "P": "lab_measured" if soil_p_kg_ha is not None else "tnau_medium_baseline",
            "K": "lab_measured" if soil_k_kg_ha is not None else "tnau_medium_baseline",
        }

        # Stage 9: CARRS Climate Drought Simulation
        climate_res = simulate_climate_water_stress(
            pheno_feats,
            soil_water_potential_kpa=soil_water_potential_kpa,
            rcp_scenario=rcp_scenario,
        )

        # Stage 10: RCS-Flux Carbon Sequestration & Farmer Economic ROI
        carbon_res = calculate_root_carbon_sequestration(pheno_feats)
        roi_res = calculate_agronomic_roi(
            crop_name=agronomic_rec["crop"],
            blanket_npk=agronomic_rec["blanket_recommendation_npk"],
            prescribed_npk=agronomic_rec["prescribed_recommendation_npk"],
        )

        return RhizoPredictionResult(
            image_shape=(h, w),
            segmentation_mask=pred_mask,
            skeleton_mask=skeleton,
            grsr_metadata=grsr_meta,
            graph_metadata=graph_meta,
            phenotype_features=pheno_feats,
            soil_features=soil_feats,
            soil_source=soil_source,
            fusion_weights_loaded=self.fusion_weights_loaded,
            deficiency_class=pred_deficiency,
            deficiency_probabilities=prob_dict,
            agronomic_recommendation=agronomic_rec,
            climate_resilience=climate_res,
            carbon_sequestration=carbon_res,
            economic_roi=roi_res,
        )

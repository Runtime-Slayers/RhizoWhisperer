# RhizoWhisperer: RHIZO-NET Root Health & Edaphic Topology Optimization Network

<!-- STANDARDS_BADGES_START -->
[![CI](https://github.com/Runtime-Slayers/RhizoWhisperer/actions/workflows/ci.yml/badge.svg)](https://github.com/Runtime-Slayers/RhizoWhisperer/actions/workflows/ci.yml)
[![CodeQL](https://github.com/Runtime-Slayers/RhizoWhisperer/actions/workflows/codeql.yml/badge.svg)](https://github.com/Runtime-Slayers/RhizoWhisperer/actions/workflows/codeql.yml)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/Runtime-Slayers/RhizoWhisperer/badge)](https://scorecard.dev/viewer/?uri=github.com/Runtime-Slayers/RhizoWhisperer)
[![fair-software.eu (3/5)](https://img.shields.io/badge/fair--software.eu-%E2%97%8F%20%20%E2%97%8F%20%20%E2%97%8B%20%20%E2%97%8F%20%20%E2%97%8B-yellow)](https://fair-software.eu)
[![REUSE status](https://api.reuse.software/badge/github.com/Runtime-Slayers/RhizoWhisperer)](https://api.reuse.software/info/github.com/Runtime-Slayers/RhizoWhisperer)
[![codecov](https://codecov.io/gh/Runtime-Slayers/RhizoWhisperer/graph/badge.svg)](https://codecov.io/gh/Runtime-Slayers/RhizoWhisperer)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Runtime-Slayers/RhizoWhisperer/blob/main/notebooks/01_data_preparation.ipynb)
[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/Runtime-Slayers/RhizoWhisperer/HEAD)
<!-- ZENODO_DOI_BADGE -->
<!-- SWHID_BADGE -->
<!-- RRID_BADGE -->
<!-- BIOTOOLS_BADGE -->
<!-- OSF_BADGE -->
<!-- OPENSSF_BEST_PRACTICES_BADGE -->
<!-- READTHEDOCS_BADGE -->
<!-- PREPRINT_OR_JOSS_BADGE -->
<!-- STANDARDS_BADGES_END -->

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python: 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![PyTorch: 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![Organization: Runtime Slayers](https://img.shields.io/badge/Organization-Runtime%20Slayers-purple.svg)](https://github.com/Runtime-Slayers)
[![Model Architectures Repo](https://img.shields.io/badge/Architectures-RhizoWhisperer--Model--Architectures-orange.svg)](https://github.com/Runtime-Slayers/RhizoWhisperer-Model-Architectures)

> **RhizoWhisperer (RHIZO-NET)** is the domain-application repository for computational plant root phenotyping, edaphic fusion, precision agronomy, climate resilience simulation, and rhizosphere carbon valuation.
>
> All neural network definitions, topology-preserving losses, and ONNX exports reside in the companion architecture repository: [`Runtime-Slayers/RhizoWhisperer-Model-Architectures`](https://github.com/Runtime-Slayers/RhizoWhisperer-Model-Architectures).

---

## Canonical 10-Stage Pipeline

| Stage | Module(s) | Purpose | Key Output |
|---|---|---|---|
| **1** | `src/unet/dataset.py` | Multi-dataset ingestion (6 root benchmarks, 70/15/15 split, ImageNet norm) | Normalized `[N, 3, H, W]` tensors |
| **2** | `src/unet/train.py` + `rhizo-architectures` | Deep segmentation & 4-phase curriculum training | Root probability logits |
| **3** | `src/mobilesam/adapter.py` | Foreground confidence & Shannon entropy MobileSAM fallback | Uncertainty-refined masks |
| **4** | `src/topology/{skeletonize,reconstruct}.py` | Lee skeletonization, branch-path spur pruning, GRSR gap repair | Continuous 1-px skeletons |
| **5** | `src/topology/{graph_extract,phenotype_features,seminal_angle}.py` | `skan`/8-connected graph, tortuosity, Sholl AUC, seminal root angle | NetworkX graph + phenotype stats |
| **6** | `src/topology/graph_extract.py` + `rhizo-architectures` | `graph_to_tensors` + `RhizoGraphFormer` / `RootGNNEncoder` | 128-d topological embedding |
| **7** | `src/utils/soilgrids_client.py`, `src/fusion/soil_features.py` | ISRIC SoilGrids v2.0 (0–200 cm, caching/backoff) + `RhizoFusionNet` | 5-class deficiency probabilities |
| **8** | `src/agronomic/*.py` | TNAU fertility rating, 6 crop profiles, NPK + lockout remediation | Fertilizer prescription card |
| **9** | `src/climate/resiliency_simulator.py` | CARRS hydraulic conductivity & IPCC RCP 4.5 / 8.5 drought index | DRI + 120-day irrigation alert |
| **10** | `src/climate/carbon_sequestration.py`, `src/agronomic/roi_calculator.py` | RCS-Flux biomass carbon & farmer economic ROI (`$20/tCO2e` default) | `tCO2e/ha/yr` & net `$/ha/yr` |

---

## Repository Separation

- **`Runtime-Slayers/RhizoWhisperer-Model-Architectures`** (Architecture Defining): `RhizoUNet`, `RhizoAttentionNet`, `DualStreamRootNet`, `RhizoHybridTransformer`, `RhizoGraphFormer`, `RootGNNEncoder`, `RhizoFusionNet`, `TopologyAwareLoss` (`PIET-Loss`, `clDiceLoss`, `FocalLoss`), ONNX binaries & manifest.
- **`Runtime-Slayers/RhizoWhisperer`** (Domain Application — this repository): `RhizoNetPipeline`, dataset ingestion, training orchestration, MobileSAM routing, GRSR & `skan` morphometry, SoilGrids client, TNAU agronomic engine, CARRS & RCS-Flux climate/carbon modules, configs, notebooks, and stage-by-stage technical PDFs.

---

## Installation & Quickstart

```bash
# 1. Install architecture package (sibling checkout or GitHub)
pip install -e ../RhizoWhisperer-Model-Architectures

# 2. Install domain pipeline
pip install -e .
```

```python
from src.pipeline import RhizoNetPipeline

pipeline = RhizoNetPipeline(model_type="rhizo_attention_net")
result = pipeline.predict(
    image="root_sample.png",
    lat=11.0168,
    lon=76.9558,
    crop_name="sorghum_irrigated",
)
print(result.deficiency_class)
print(result.agronomic_recommendation["prescribed_recommendation_npk"])
print(result.climate_resilience["drought_resilience_index"])
print(result.carbon_sequestration["co2_equivalent_tons_ha"])
```

---

## Stage-by-Stage Technical Documentation (`docs/stages/`)

Every pipeline stage has a dedicated technical engineering brief PDF in [`docs/stages/`](docs/stages/):
1. `Stage_01_Multi_Dataset_Ingestion_and_Preprocessing.pdf`
2. `Stage_02_Deep_Root_Segmentation_and_Training.pdf`
3. `Stage_03_MobileSAM_Uncertainty_Routing.pdf`
4. `Stage_04_Skeletonization_and_GRSR_Reconstruction.pdf`
5. `Stage_05_Morphometric_and_Topological_Extraction.pdf`
6. `Stage_06_Graph_Representation_and_Encoding.pdf`
7. `Stage_07_SoilGrids_and_MultiModal_Fusion.pdf`
8. `Stage_08_TNAU_Agronomic_Recommendation_Engine.pdf`
9. `Stage_09_CARRS_Climate_Drought_Simulation.pdf`
10. `Stage_10_RCS_Flux_Carbon_and_Economic_ROI.pdf`

---

## Verification Tests

```bash
python -m unittest discover -s tests -v
```

---

## License & Citation
Licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)).

```bibtex
@software{sepas1609_rhizowhisperer,
  title={Runtime-Slayers/RhizoWhisperer: RhizoWhisperer},
  author={sepas1609},
  publisher={Zenodo},
  doi={10.5281/zenodo.21532160},
  year={2026}
}
```

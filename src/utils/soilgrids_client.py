"""
ISRIC SoilGrids v2.0 REST API Client with Offline Fallback
===========================================================

Queries soil properties across all 6 GlobalSoilMap depth intervals
(0-5cm, 5-15cm, 15-30cm, 30-60cm, 60-100cm, 100-200cm) with exponential
backoff for HTTP 429 rate limits, optional disk caching, and explicit
provenance tracking (``api`` | ``cache`` | ``offline_fallback``).
"""

import json
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

try:
    import requests

    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False


SOILGRIDS_PROPERTIES = ["bdod", "cec", "clay", "nitrogen", "soc", "phh2o", "wv0033"]
SOILGRIDS_DEPTHS = ["0-5cm", "5-15cm", "15-30cm", "30-60cm", "60-100cm", "100-200cm"]

# Nominal Tamil Nadu agricultural soil values in SoilGrids mapped units
NOMINAL_SOIL_FALLBACK = {
    "bdod": 135.0,      # 1.35 kg/dm^3
    "cec": 180.0,       # 18.0 cmol(c)/kg
    "clay": 320.0,      # 32.0%
    "nitrogen": 140.0,  # 1.40 g/kg
    "soc": 110.0,       # 11.0 g/kg
    "phh2o": 72.0,      # pH 7.2
    "wv0033": 220.0,    # 22.0 vol%
}


def fetch_soilgrids_with_metadata(
    lat: float,
    lon: float,
    cache_dir: Optional[str] = None,
    offline_fallback: bool = True,
    max_retries: int = 3,
) -> Tuple[Dict[str, float], str]:
    """
    Fetch SoilGrids mapped properties and return ``(properties, source)``.

    Raises ``RuntimeError`` if network fetch fails and ``offline_fallback=False``.
    """
    cache_path = None
    if cache_dir:
        cache_path = Path(cache_dir) / f"soilgrids_{lat:.4f}_{lon:.4f}.json"
        if cache_path.exists():
            with open(cache_path, encoding="utf-8") as f:
                return json.load(f), "cache"

    if HAS_REQUESTS:
        params = (
            [("lon", str(lon)), ("lat", str(lat)), ("value", "mean")]
            + [("property", p) for p in SOILGRIDS_PROPERTIES]
            + [("depth", d) for d in SOILGRIDS_DEPTHS]
        )
        headers = {"User-Agent": "RhizoWhisperer-RHIZONET/0.2"}
        url = "https://rest.isric.org/soilgrids/v2.0/properties/query"

        for attempt in range(max_retries):
            try:
                resp = requests.get(url, params=params, headers=headers, timeout=10)
                if resp.status_code == 200:
                    data = resp.json()
                    properties: Dict[str, float] = {}
                    for layer in data.get("properties", {}).get("layers", []):
                        name = layer.get("name")
                        depths = layer.get("depths", [])
                        topsoil_vals = []
                        for d in depths:
                            label = d.get("label", "")
                            mean_val = d.get("values", {}).get("mean")
                            if mean_val is not None:
                                properties[f"{name}_{label}"] = float(mean_val)
                                if label in ("0-5cm", "5-15cm", "15-30cm"):
                                    topsoil_vals.append(float(mean_val))
                        if topsoil_vals:
                            properties[name] = float(sum(topsoil_vals) / len(topsoil_vals))

                    if properties:
                        if cache_path is not None:
                            cache_path.parent.mkdir(parents=True, exist_ok=True)
                            with open(cache_path, "w", encoding="utf-8") as f:
                                json.dump(properties, f, indent=2)
                        return properties, "api"
                    break
                if resp.status_code == 429:
                    retry_after = float(resp.headers.get("Retry-After", 2 ** attempt))
                    time.sleep(min(retry_after, 10.0))
                elif resp.status_code >= 500:
                    time.sleep(float(2 ** attempt))
                else:
                    break
            except Exception:
                if attempt < max_retries - 1:
                    time.sleep(float(2 ** attempt))

    if not offline_fallback:
        raise RuntimeError(f"Failed to retrieve SoilGrids data for lat={lat}, lon={lon} and offline_fallback=False.")

    return NOMINAL_SOIL_FALLBACK.copy(), "offline_fallback"


def fetch_soilgrids_data(
    lat: float,
    lon: float,
    cache_dir: Optional[str] = None,
    offline_fallback: bool = True,
) -> Dict[str, float]:
    """Backward-compatible SoilGrids fetcher returning raw mapped property dictionary."""
    props, _ = fetch_soilgrids_with_metadata(lat, lon, cache_dir=cache_dir, offline_fallback=offline_fallback)
    return props

"""
Phenotype Features Extraction Module
====================================

Extracts quantitative phenotypic features from root topological graphs:
1. Mean Tortuosity (curvilinear branch length / Euclidean distance)
2. Sholl Analysis (concentric intersections, max count, critical radius, Sholl AUC)
3. Junction & Tip Counts
4. Total & Mean Branch Lengths
5. Root Pixel Intensity Statistics (when raw image + skeleton mask are provided)
"""

from typing import Dict, Any, Tuple, Optional
import numpy as np
import networkx as nx


def calculate_sholl_analysis(
    graph: nx.Graph,
    center_point: Tuple[float, float],
    step_radius: float = 10.0,
    max_radius: float = 500.0,
) -> Dict[str, Any]:
    """Perform Sholl analysis counting branch intersections at concentric radii."""
    radii = np.arange(step_radius, max_radius + step_radius, step_radius)
    counts = []
    cx, cy = center_point

    node_distances = {}
    for node, data in graph.nodes(data=True):
        if "pos" in data:
            nx_pos, ny_pos = data["pos"]
            node_distances[node] = float(np.hypot(nx_pos - cx, ny_pos - cy))

    for r in radii:
        intersections = 0
        for u, v in graph.edges():
            d1 = node_distances.get(u, 0.0)
            d2 = node_distances.get(v, 0.0)
            if (d1 <= r < d2) or (d2 <= r < d1):
                intersections += 1
        counts.append(intersections)

    counts_arr = np.array(counts, dtype=np.float32)
    max_intersections = int(counts_arr.max()) if len(counts_arr) > 0 else 0
    critical_idx = int(counts_arr.argmax()) if len(counts_arr) > 0 else 0
    critical_radius = float(radii[critical_idx]) if len(radii) > 0 else 0.0
    sholl_auc = float(np.trapezoid(counts_arr, radii)) if hasattr(np, "trapezoid") else float(np.trapz(counts_arr, radii))

    return {
        "sholl_radii": radii.tolist(),
        "sholl_intersections": counts,
        "sholl_max_intersections": max_intersections,
        "sholl_critical_radius": critical_radius,
        "sholl_auc": sholl_auc,
    }


def extract_phenotype_features(
    graph: nx.Graph,
    seed_point: Optional[Tuple[float, float]] = None,
    image: Optional[np.ndarray] = None,
    skeleton_mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Extract quantitative phenotypic traits ready for multi-modal fusion.

    Includes ``mean_pixel_intensity`` and ``stdev_pixel_intensity`` computed over
    foreground skeleton pixels when ``image`` and ``skeleton_mask`` are provided.
    """
    mean_intensity = 120.0
    stdev_intensity = 35.0
    if image is not None and skeleton_mask is not None:
        fg = skeleton_mask > 0
        if fg.any():
            gray = image.mean(axis=2) if image.ndim == 3 else image.astype(np.float32)
            vals = gray[fg]
            mean_intensity = float(np.mean(vals))
            stdev_intensity = float(np.std(vals))

    if graph.number_of_nodes() == 0:
        return {
            "mean_tortuosity": 1.0,
            "mean_branch_length": 0.0,
            "total_root_length": 0.0,
            "tip_count": 0,
            "junction_count": 0,
            "seminal_angle": 0.0,
            "sholl_max_intersections": 0.0,
            "sholl_critical_radius": 0.0,
            "sholl_auc": 0.0,
            "mean_pixel_intensity": mean_intensity,
            "stdev_pixel_intensity": stdev_intensity,
        }

    degrees = dict(graph.degree())
    tips = [n for n, d in degrees.items() if d == 1]
    junctions = [n for n, d in degrees.items() if d >= 3]

    tortuosities = [d.get("tortuosity", 1.0) for _, _, d in graph.edges(data=True)]
    lengths = [d.get("weight", 0.0) for _, _, d in graph.edges(data=True)]

    mean_tort = float(np.mean(tortuosities)) if tortuosities else 1.0
    mean_len = float(np.mean(lengths)) if lengths else 0.0
    total_len = float(np.sum(lengths)) if lengths else 0.0

    if seed_point is None:
        positions = [d["pos"] for _, d in graph.nodes(data=True) if "pos" in d]
        seed_point = min(positions, key=lambda p: p[1]) if positions else (0.0, 0.0)

    sholl = calculate_sholl_analysis(graph, seed_point)

    return {
        "mean_tortuosity": mean_tort,
        "mean_branch_length": mean_len,
        "total_root_length": total_len,
        "tip_count": len(tips),
        "junction_count": len(junctions),
        "seminal_angle": 0.0,
        "sholl_max_intersections": float(sholl["sholl_max_intersections"]),
        "sholl_critical_radius": float(sholl["sholl_critical_radius"]),
        "sholl_auc": float(sholl["sholl_auc"]),
        "mean_pixel_intensity": mean_intensity,
        "stdev_pixel_intensity": stdev_intensity,
    }

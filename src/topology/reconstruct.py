"""
Generative Root Skeleton Reconstruction (GRSR)
==============================================

Detects open endpoints in fragmented skeleton masks and greedily bridges
disconnected connected components within ``max_gap_distance`` pixels using
8-connected Bresenham rasterization clipped to image bounds.
"""

from typing import Tuple, Dict, Any
import numpy as np
from scipy.ndimage import convolve, label


def _bresenham_line(r0: int, c0: int, r1: int, c1: int):
    """Generate integer pixel coordinates along the line from (r0, c0) to (r1, c1)."""
    points = []
    dr = abs(r1 - r0)
    dc = abs(c1 - c0)
    sr = 1 if r0 < r1 else -1
    sc = 1 if c0 < c1 else -1
    err = dr - dc

    r, c = r0, c0
    while True:
        points.append((r, c))
        if r == r1 and c == c1:
            break
        e2 = 2 * err
        if e2 > -dc:
            err -= dc
            r += sr
        if e2 < dr:
            err += dr
            c += sc
    return points


def reconstruct_root_gaps(
    skeleton_mask: np.ndarray,
    max_gap_distance: float = 15.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Connect disconnected root skeleton components across soil occlusion gaps.

    Only bridges pairs of open endpoints belonging to *different* 8-connected
    components (avoiding self-loops/triangles) sorted greedily by distance.
    """
    reconstructed = (skeleton_mask > 0).astype(np.uint8) * 255
    binary = reconstructed > 0

    if not binary.any():
        return reconstructed, {"gaps_reconstructed": 0, "total_gap_length_repaired": 0.0}

    # 8-connected component labels ensure we only bridge genuine breaks
    comp_map, _ = label(binary, structure=np.ones((3, 3), dtype=int))

    # Endpoint detection (exactly 1 neighbor in 3x3)
    kernel = np.array([[1, 1, 1], [1, 10, 1], [1, 1, 1]], dtype=int)
    neighbors = convolve(binary.astype(int), kernel, mode="constant", cval=0)
    endpoints = np.argwhere(neighbors == 11)

    if len(endpoints) < 2:
        return reconstructed, {"gaps_reconstructed": 0, "total_gap_length_repaired": 0.0}

    # Build candidate cross-component pairs sorted by ascending distance
    candidates = []
    for i in range(len(endpoints)):
        r1, c1 = int(endpoints[i][0]), int(endpoints[i][1])
        comp1 = int(comp_map[r1, c1])
        for j in range(i + 1, len(endpoints)):
            r2, c2 = int(endpoints[j][0]), int(endpoints[j][1])
            comp2 = int(comp_map[r2, c2])
            if comp1 == comp2:
                continue
            dist = float(np.hypot(r1 - r2, c1 - c2))
            if 1.5 < dist <= max_gap_distance:
                candidates.append((dist, i, j, (r1, c1), (r2, c2), comp1, comp2))

    candidates.sort(key=lambda item: item[0])

    # Union-Find over component IDs so each pair merges disjoint root trees once
    parent = {}

    def find(x):
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    used_endpoints = set()
    gaps_reconstructed = 0
    total_length_repaired = 0.0
    h, w = reconstructed.shape[:2]

    for dist, i, j, p1, p2, comp1, comp2 in candidates:
        if i in used_endpoints or j in used_endpoints:
            continue
        root1, root2 = find(comp1), find(comp2)
        if root1 == root2:
            continue

        for r, c in _bresenham_line(p1[0], p1[1], p2[0], p2[1]):
            if 0 <= r < h and 0 <= c < w:
                reconstructed[r, c] = 255

        parent[root2] = root1
        used_endpoints.add(i)
        used_endpoints.add(j)
        gaps_reconstructed += 1
        total_length_repaired += dist

    return reconstructed, {
        "gaps_reconstructed": gaps_reconstructed,
        "total_gap_length_repaired": float(total_length_repaired),
    }

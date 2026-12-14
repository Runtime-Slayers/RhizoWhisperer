"""
Skeletonization Module using skan & skimage
==========================================

Performs 1-pixel morphological skeletonization and full-branch spur pruning
(removing terminal spur paths without severing junction nodes).
"""

import numpy as np
from skimage.morphology import skeletonize, remove_small_objects


def skeletonize_root_mask(
    mask: np.ndarray,
    min_size: int = 15,
    prune_spurs: bool = True,
    spur_length_threshold: int = 5,
) -> np.ndarray:
    """
    Skeletonize a binary root mask to 1-pixel wide centerlines.

    Args:
        mask: Binary or probability mask ``[H, W]``.
        min_size: Minimum connected component area in pixels.
        prune_spurs: Remove short terminal (degree-1) artifact branches.
        spur_length_threshold: Maximum spur branch length in pixels to prune.

    Returns:
        Binary skeleton image ``[H, W]`` as uint8 (0 or 255).
    """
    binary = mask > 0.5 if mask.dtype in (np.float32, np.float64) else mask > 0
    if not binary.any():
        return np.zeros(mask.shape[:2], dtype=np.uint8)

    if min_size > 0:
        binary = remove_small_objects(binary, min_size=min_size)

    if not binary.any():
        return np.zeros(mask.shape[:2], dtype=np.uint8)

    skel = skeletonize(binary, method="lee")

    if prune_spurs and skel.any():
        try:
            from skan import Skeleton, summarize

            skan_skel = Skeleton(skel)
            summary = summarize(skan_skel)
            spurs = summary[
                (summary["branch-type"] == 1) & (summary["branch-distance"] < spur_length_threshold)
            ]

            pruned_skel = skel.copy()
            junction_coords = set()
            # Protect nodes with degree >= 3 from deletion
            degrees = skan_skel.degrees
            for idx, deg in enumerate(degrees):
                if deg >= 3:
                    r, c = skan_skel.coordinates[idx].astype(int)
                    junction_coords.add((int(r), int(c)))

            for branch_idx in spurs.index:
                path_coords = skan_skel.path_coordinates(int(branch_idx))
                for pt in path_coords:
                    r, c = int(round(pt[0])), int(round(pt[1]))
                    if (r, c) not in junction_coords:
                        pruned_skel[r, c] = False

            return pruned_skel.astype(np.uint8) * 255
        except Exception:
            pass

    return skel.astype(np.uint8) * 255

"""
Seminal Root Angle Calculation Module
=====================================

Measures the maximum opening angle (in degrees) between primary seminal root
branches extending from the crown/seed node out to ``distance_threshold`` px.
"""

from collections import deque
from typing import Tuple, Optional
import numpy as np
import networkx as nx


def _find_branch_target(
    graph: nx.Graph,
    seed_node,
    start_neighbor,
    positions: dict,
    distance_threshold: float,
) -> Tuple[float, float]:
    """Traverse from ``start_neighbor`` outward via BFS up to ``distance_threshold`` px."""
    seed_pos = positions[seed_node]
    visited = {seed_node, start_neighbor}
    queue = deque([start_neighbor])
    furthest = positions[start_neighbor]
    furthest_dist = float(np.hypot(furthest[0] - seed_pos[0], furthest[1] - seed_pos[1]))

    while queue:
        curr = queue.popleft()
        curr_pos = positions[curr]
        d = float(np.hypot(curr_pos[0] - seed_pos[0], curr_pos[1] - seed_pos[1]))
        if d >= distance_threshold:
            return curr_pos
        if d > furthest_dist:
            furthest_dist = d
            furthest = curr_pos

        for nb in graph.neighbors(curr):
            if nb not in visited:
                visited.add(nb)
                queue.append(nb)

    return furthest


def calculate_seminal_root_angle(
    graph: nx.Graph,
    seed_point: Optional[Tuple[float, float]] = None,
    distance_threshold: float = 25.0,
) -> float:
    """
    Calculate seminal root opening angle in degrees [0, 180].
    """
    if graph.number_of_nodes() < 3:
        return 0.0

    positions = {n: data["pos"] for n, data in graph.nodes(data=True) if "pos" in data}
    if not positions:
        return 0.0

    if seed_point is None:
        seed_node = min(positions.keys(), key=lambda n: positions[n][1])
    else:
        seed_node = min(
            positions.keys(),
            key=lambda n: (positions[n][0] - seed_point[0]) ** 2 + (positions[n][1] - seed_point[1]) ** 2,
        )
    seed_pos = positions[seed_node]

    neighbors = list(graph.neighbors(seed_node))
    # If crown pixel has single neighbor, advance down main stem until first bifurcation
    visited = {seed_node}
    curr = seed_node
    while len(neighbors) == 1:
        nxt = neighbors[0]
        if nxt in visited:
            break
        visited.add(nxt)
        curr = nxt
        neighbors = [nb for nb in graph.neighbors(curr) if nb not in visited]

    if len(neighbors) < 2:
        return 45.0  # Nominal angle when only a single unbranched axis exists

    anchor_pos = positions[curr]
    vectors = []
    for nb in neighbors:
        target_pos = _find_branch_target(graph, curr, nb, positions, distance_threshold)
        dx = target_pos[0] - anchor_pos[0]
        dy = target_pos[1] - anchor_pos[1]
        norm = float(np.hypot(dx, dy)) + 1e-6
        vectors.append((dx / norm, dy / norm))

    max_angle_deg = 0.0
    for i in range(len(vectors)):
        for j in range(i + 1, len(vectors)):
            dot = float(np.clip(vectors[i][0] * vectors[j][0] + vectors[i][1] * vectors[j][1], -1.0, 1.0))
            angle_deg = float(np.degrees(np.arccos(dot)))
            if angle_deg > max_angle_deg:
                max_angle_deg = angle_deg

    return max_angle_deg

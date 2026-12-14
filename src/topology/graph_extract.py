"""
Graph Extraction & Tensorization Module (skan / 8-connected fallback -> NetworkX)
=================================================================================

Converts 1-pixel skeleton images into topological NetworkX graphs where nodes
are junctions/tips and edges are root segments, and exports deterministic 8-D
node features + edge_index + 4-D edge_attr tensors for RhizoGraphFormer/GNNs.
"""

import math
from typing import Tuple, Dict, Any
import numpy as np
import networkx as nx

try:
    from skan import Skeleton, summarize

    HAS_SKAN = True
except ImportError:
    HAS_SKAN = False


def extract_root_graph(skeleton_mask: np.ndarray) -> Tuple[nx.Graph, Dict[str, Any]]:
    """
    Extract a NetworkX graph from a binary skeleton mask.

    Uses ``skan`` branch summarization when installed; otherwise constructs a
    true 8-connected pixel adjacency graph (with 1.0 orthogonal and sqrt(2)
    diagonal edge weights) so downstream metrics remain valid.
    """
    binary_skel = skeleton_mask > 0
    if not binary_skel.any():
        return nx.Graph(), {"node_count": 0, "edge_count": 0, "total_length": 0.0, "mean_tortuosity": 1.0}

    if HAS_SKAN:
        try:
            skan_obj = Skeleton(binary_skel)
            summary = summarize(skan_obj)

            # Use MultiGraph-safe accumulation into nx.Graph (sum/keep shortest parallel or MultiGraph)
            G = nx.MultiGraph()
            for idx, coord in enumerate(skan_obj.coordinates):
                G.add_node(idx, pos=(float(coord[1]), float(coord[0])))  # (x, y)

            for _, row in summary.iterrows():
                u = int(row["node-id-0"])
                v = int(row["node-id-1"])
                dist = float(row["branch-distance"])
                euclidean = float(row["euclidean-distance"])
                tortuosity = dist / (euclidean + 1e-6)
                G.add_edge(u, v, weight=dist, euclidean=euclidean, tortuosity=tortuosity)

            total_dist = float(summary["branch-distance"].sum())
            total_euclid = float(summary["euclidean-distance"].sum())
            metadata = {
                "node_count": G.number_of_nodes(),
                "edge_count": G.number_of_edges(),
                "total_length": total_dist,
                "mean_tortuosity": float(total_dist / (total_euclid + 1e-6)),
            }
            return G, metadata
        except Exception:
            pass

    # Fallback: true 8-connected pixel adjacency graph
    coords = np.argwhere(binary_skel)
    coord_to_idx = {(int(r), int(c)): idx for idx, (r, c) in enumerate(coords)}
    G = nx.Graph()
    for idx, (r, c) in enumerate(coords):
        G.add_node(idx, pos=(float(c), float(r)))

    neighbors_8 = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    total_len = 0.0
    for idx, (r, c) in enumerate(coords):
        r_i, c_i = int(r), int(c)
        for dr, dc in neighbors_8:
            nb = (r_i + dr, c_i + dc)
            j = coord_to_idx.get(nb)
            if j is not None and j > idx:
                dist = math.sqrt(2.0) if (dr != 0 and dc != 0) else 1.0
                G.add_edge(idx, j, weight=dist, euclidean=dist, tortuosity=1.0)
                total_len += dist

    return G, {
        "node_count": G.number_of_nodes(),
        "edge_count": G.number_of_edges(),
        "total_length": float(total_len),
        "mean_tortuosity": 1.0,
    }


def graph_to_tensors(
    graph: nx.Graph,
    image_shape: Tuple[int, int] = (128, 128),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert a NetworkX root graph into deterministic arrays for GNN / RhizoGraphFormer:

    Returns:
        node_features: float32 array ``[N, 8]``:
            ``(x_norm, y_norm, degree_norm, mean_inc_len_norm, mean_inc_tort, is_tip, is_junction, radial_dist_norm)``
        edge_index: int64 array ``[2, 2E]`` (undirected edges as bidirectional pairs)
        edge_attr: float32 array ``[2E, 4]``:
            ``(branch_len_norm, euclidean_norm, tortuosity, orientation_cos)``
    """
    h, w = max(int(image_shape[0]), 1), max(int(image_shape[1]), 1)
    diag = math.hypot(w, h)

    if graph.number_of_nodes() == 0:
        return (
            np.zeros((1, 8), dtype=np.float32),
            np.zeros((2, 0), dtype=np.int64),
            np.zeros((0, 4), dtype=np.float32),
        )

    nodes = sorted(graph.nodes())
    node_to_idx = {n: i for i, n in enumerate(nodes)}
    positions = {n: graph.nodes[n].get("pos", (0.0, 0.0)) for n in nodes}
    crown = min(positions.values(), key=lambda p: p[1])

    node_feats = np.zeros((len(nodes), 8), dtype=np.float32)
    for idx, n in enumerate(nodes):
        x, y = positions[n]
        deg = graph.degree(n)
        inc_edges = list(graph.edges(n, data=True))
        mean_len = float(np.mean([d.get("weight", 0.0) for _, _, d in inc_edges])) if inc_edges else 0.0
        mean_tort = float(np.mean([d.get("tortuosity", 1.0) for _, _, d in inc_edges])) if inc_edges else 1.0
        radial = math.hypot(x - crown[0], y - crown[1]) / diag

        node_feats[idx] = [
            x / w,
            y / h,
            min(deg / 6.0, 1.0),
            min(mean_len / diag, 1.0),
            min(mean_tort, 5.0),
            1.0 if deg == 1 else 0.0,
            1.0 if deg >= 3 else 0.0,
            radial,
        ]

    src_list, dst_list, attr_list = [], [], []
    for u, v, data in graph.edges(data=True):
        ui, vi = node_to_idx[u], node_to_idx[v]
        ux, uy = positions[u]
        vx, vy = positions[v]
        dx, dy = vx - ux, vy - uy
        euclid = float(data.get("euclidean", math.hypot(dx, dy)))
        weight = float(data.get("weight", euclid))
        tort = float(data.get("tortuosity", weight / (euclid + 1e-6)))
        orient_cos = abs(dy) / (math.hypot(dx, dy) + 1e-6)  # Alignment with vertical gravity axis

        feat_uv = [min(weight / diag, 1.0), min(euclid / diag, 1.0), min(tort, 5.0), orient_cos]
        src_list.extend([ui, vi])
        dst_list.extend([vi, ui])
        attr_list.extend([feat_uv, feat_uv])

    if src_list:
        edge_index = np.array([src_list, dst_list], dtype=np.int64)
        edge_attr = np.array(attr_list, dtype=np.float32)
    else:
        edge_index = np.zeros((2, 0), dtype=np.int64)
        edge_attr = np.zeros((0, 4), dtype=np.float32)

    return node_feats, edge_index, edge_attr

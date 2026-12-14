"""
Visualization Utilities for RHIZO-NET
=====================================

Plots RGB/mask/prediction overlays, NetworkX topological graphs (embedded cleanly
into passed Matplotlib Axes), and full agronomic decision reports.
"""

from typing import Dict, Any, Optional
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx


def plot_root_segmentation(
    image: np.ndarray,
    mask: np.ndarray,
    pred_mask: Optional[np.ndarray] = None,
    title: str = "Root Segmentation",
    save_path: Optional[str] = None,
):
    """Plot RGB image, ground truth mask, and optional predicted mask side-by-side."""
    num_cols = 3 if pred_mask is not None else 2
    fig, axes = plt.subplots(1, num_cols, figsize=(5 * num_cols, 5))

    axes[0].imshow(image)
    axes[0].set_title("Input Image")
    axes[0].axis("off")

    axes[1].imshow(mask, cmap="gray")
    axes[1].set_title("Ground Truth Mask")
    axes[1].axis("off")

    if pred_mask is not None:
        axes[2].imshow(pred_mask, cmap="magma")
        axes[2].set_title("Predicted Mask")
        axes[2].axis("off")

    plt.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        plt.close(fig)
    else:
        plt.show()


def plot_root_graph(
    graph: nx.Graph,
    background_image: Optional[np.ndarray] = None,
    title: str = "Topological Root Graph",
    save_path: Optional[str] = None,
    ax: Optional[plt.Axes] = None,
):
    """Plot extracted NetworkX root graph over an optional background image and Axes."""
    owns_fig = ax is None
    if owns_fig:
        fig, ax = plt.subplots(figsize=(8, 8))
    else:
        fig = ax.figure

    if background_image is not None:
        ax.imshow(background_image, cmap="gray" if background_image.ndim == 2 else None)

    pos = nx.get_node_attributes(graph, "pos")
    if not pos:
        pos = {n: (i, i) for i, n in enumerate(graph.nodes())}

    if graph.number_of_edges() > 0:
        nx.draw_networkx_edges(graph, pos, ax=ax, edge_color="lime", width=1.5, alpha=0.8)

    # Color nodes by degree: 1=tip [red], 3+=junction [cyan], 2=segment [yellow]
    node_colors = []
    for n in graph.nodes():
        deg = graph.degree(n)
        if deg == 1:
            node_colors.append("red")
        elif deg >= 3:
            node_colors.append("cyan")
        else:
            node_colors.append("yellow")

    if graph.number_of_nodes() > 0:
        nx.draw_networkx_nodes(graph, pos, ax=ax, node_color=node_colors, node_size=20)

    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.axis("off")

    if owns_fig:
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, bbox_inches="tight", dpi=150)
            plt.close(fig)
        else:
            plt.show()


def plot_pipeline_summary(
    image: np.ndarray,
    mask: np.ndarray,
    graph: nx.Graph,
    recommendation: Dict[str, Any],
    save_path: Optional[str] = None,
):
    """Plot end-to-end RHIZO-NET pipeline execution summary."""
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 3)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(image)
    ax1.set_title("1. Input Root Image", fontweight="bold")
    ax1.axis("off")

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(mask, cmap="magma")
    ax2.set_title("2. Segmentation Mask", fontweight="bold")
    ax2.axis("off")

    ax3 = fig.add_subplot(gs[0, 2])
    plot_root_graph(graph, mask, title="3. Root Graph Topology", ax=ax3)

    ax4 = fig.add_subplot(gs[1, :])
    ax4.axis("off")

    def_state = str(recommendation.get("deficiency_state") or "N/A").upper()
    report_text = (
        f"RHIZO-NET AGRONOMIC RECOMMENDATION REPORT\n"
        f"{'=' * 60}\n"
        f"Crop: {recommendation.get('crop', 'N/A')}\n"
        f"Predicted Deficiency State: {def_state}\n\n"
        f"Soil Fertility Ratings: {recommendation.get('soil_ratings', {})}\n"
        f"Blanket NPK (kg/ha): {recommendation.get('blanket_recommendation_npk', {})}\n"
        f"PRESCRIBED NPK (kg/ha): {recommendation.get('prescribed_recommendation_npk', {})}\n\n"
        f"Special Interventions: {recommendation.get('special_interventions', [])}\n"
        f"Notes: {recommendation.get('notes', [])}\n"
    )

    ax4.text(
        0.05,
        0.95,
        report_text,
        transform=ax4.transAxes,
        fontsize=11,
        verticalalignment="top",
        fontfamily="monospace",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        plt.close(fig)
    else:
        plt.show()

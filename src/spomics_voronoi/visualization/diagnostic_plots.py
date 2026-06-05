from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import anndata
import networkx as nx

from .spatial_plots import CELL_TYPE_COLORS, FS_TITLE, FS_LABEL, FS_TICK, FS_LEGEND


def plot_expression_heatmap(
    adata: anndata.AnnData,
    top_genes: int = 30,
    figsize: tuple = (10, 8),
) -> plt.Figure:
    """Seaborn clustermap of expression matrix, rows sorted by cell type."""
    X = np.array(adata.X, dtype=float)
    cell_types = adata.obs["cell_type"].cat.codes.values

    order = np.argsort(cell_types)
    X_sorted = X[order, :]

    gene_var = X.var(axis=0)
    top_idx = np.argsort(gene_var)[-top_genes:][::-1]
    X_plot = X_sorted[:, top_idx]

    row_colors = [CELL_TYPE_COLORS[t % len(CELL_TYPE_COLORS)] for t in cell_types[order]]

    g = sns.clustermap(
        X_plot,
        row_colors=row_colors,
        row_cluster=False,
        col_cluster=True,
        cmap="viridis",
        figsize=figsize,
        xticklabels=False,
        yticklabels=False,
        cbar_pos=(0.02, 0.8, 0.03, 0.15),
    )
    g.fig.suptitle(f"Expression heatmap (top {top_genes} variable genes)",
                   fontsize=FS_TITLE, y=1.01)
    return g.fig


def plot_graph_weights(
    graph: nx.Graph,
    adata: anndata.AnnData,
    position_key: str = "X_true",
    max_edges: int = 2000,
    figsize: tuple = (9, 9),
) -> plt.Figure:
    """Draw graph edges colored by sign (blue=attractive, red=repulsive)."""
    fig, ax = plt.subplots(figsize=figsize)
    positions = adata.obsm[position_key]
    pos_dict = {i: positions[i] for i in range(len(positions))}

    edges = list(graph.edges(data=True))
    if len(edges) > max_edges:
        rng = np.random.default_rng(0)
        idx = rng.choice(len(edges), max_edges, replace=False)
        edges = [edges[i] for i in idx]

    pos_edges = [(u, v) for u, v, d in edges if d["weight"] > 0]
    neg_edges = [(u, v) for u, v, d in edges if d["weight"] <= 0]

    nx.draw_networkx_edges(graph, pos_dict, edgelist=pos_edges, edge_color="steelblue",
                           alpha=0.3, width=0.5, ax=ax)
    nx.draw_networkx_edges(graph, pos_dict, edgelist=neg_edges, edge_color="tomato",
                           alpha=0.3, width=0.5, ax=ax)

    cell_types = adata.obs["cell_type"].cat.codes.values
    node_colors = [CELL_TYPE_COLORS[t % len(CELL_TYPE_COLORS)] for t in cell_types]
    nx.draw_networkx_nodes(graph, pos_dict, node_color=node_colors, node_size=15,
                           alpha=0.9, ax=ax)

    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Molecular graph (blue=same-type, red=diff-type)", fontsize=FS_TITLE)
    return fig


def plot_metrics_bar(
    metrics_dict: dict,
    title: str = "Evaluation metrics",
    figsize: tuple = (9, 5),
) -> plt.Figure:
    """Horizontal bar chart of scalar evaluation metrics."""
    fig, ax = plt.subplots(figsize=figsize)
    keys = list(metrics_dict.keys())
    values = [float(metrics_dict[k]) for k in keys]

    colors = ["steelblue" if "optimized" in k else
              "tomato" if "initial" in k else
              "gray" for k in keys]

    bars = ax.barh(keys, values, color=colors, alpha=0.8, edgecolor="white")
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=FS_TICK)
    ax.set_xlabel("Value", fontsize=FS_LABEL)
    ax.set_title(title, fontsize=FS_TITLE)
    ax.tick_params(axis="both", labelsize=FS_TICK)
    ax.invert_yaxis()
    fig.tight_layout()
    return fig

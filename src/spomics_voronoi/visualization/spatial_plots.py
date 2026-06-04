from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.collections import PatchCollection
import anndata


CELL_TYPE_COLORS = plt.cm.tab10.colors


def _well_extent(adata: anndata.AnnData) -> tuple[float, float, float, float]:
    """Return (xmin, ymin, xmax, ymax) covering the full tissue."""
    wg = adata.uns.get("well_grid", {})
    well_size = wg.get("well_size_um", 100.0)
    n_rows = wg.get("n_rows", 10)
    n_cols = wg.get("n_cols", 10)
    return 0.0, 0.0, n_cols * well_size, n_rows * well_size


def _draw_well_grid(ax: plt.Axes, adata: anndata.AnnData) -> None:
    wg = adata.uns.get("well_grid", {})
    well_size = wg.get("well_size_um", 100.0)
    n_rows = wg.get("n_rows", 10)
    n_cols = wg.get("n_cols", 10)
    for r in range(n_rows + 1):
        ax.axhline(r * well_size, color="gray", lw=0.5, alpha=0.6)
    for c in range(n_cols + 1):
        ax.axvline(c * well_size, color="gray", lw=0.5, alpha=0.6)


def _label_codes(adata: anndata.AnnData, color_by: str) -> tuple[np.ndarray, list]:
    labels = adata.obs[color_by]
    if hasattr(labels, "cat"):
        return labels.cat.codes.values, list(labels.cat.categories)
    unique = np.unique(labels)
    return np.searchsorted(unique, labels.values), list(unique)


def plot_well_grid(
    adata: anndata.AnnData,
    position_key: str = "X_true",
    color_by: str = "cell_type",
    ax: plt.Axes | None = None,
    title: str | None = None,
    show_well_grid: bool = True,
) -> plt.Figure:
    """Scatter plot of cell positions colored by cell_type or domain_id."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 8))
    else:
        fig = ax.get_figure()

    positions = adata.obsm[position_key]
    codes, unique_labels = _label_codes(adata, color_by)
    colors = [CELL_TYPE_COLORS[c % len(CELL_TYPE_COLORS)] for c in codes]
    ax.scatter(positions[:, 0], positions[:, 1], c=colors, s=20, alpha=0.8, linewidths=0)

    xmin, ymin, xmax, ymax = _well_extent(adata)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)

    if show_well_grid:
        _draw_well_grid(ax, adata)

    patches = [
        mpatches.Patch(color=CELL_TYPE_COLORS[i % len(CELL_TYPE_COLORS)], label=str(lbl))
        for i, lbl in enumerate(unique_labels)
    ]
    ax.legend(handles=patches, title=color_by, loc="upper right", fontsize=8)
    ax.set_aspect("equal")
    ax.set_xlabel("x (μm)")
    ax.set_ylabel("y (μm)")
    ax.set_title(title or f"{position_key} ({color_by})")
    return fig


def plot_voronoi_territories(
    adata: anndata.AnnData,
    tessellator,
    position_key: str | None = None,
    color_by: str = "cell_type",
    ax: plt.Axes | None = None,
    title: str | None = None,
    show_seeds: bool = True,
    show_well_grid: bool = True,
) -> plt.Figure:
    """Draw Voronoi polygons clipped to well boundaries, filled by cell type.

    Territories fill the entire well area — every pixel inside a well belongs
    to exactly one cell's territory.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 9))
    else:
        fig = ax.get_figure()

    codes, unique_labels = _label_codes(adata, color_by)

    mpl_patches, face_colors = [], []
    for cell_i, poly in tessellator.territories.items():
        coords = np.array(poly.exterior.coords)
        mpl_patches.append(MplPolygon(coords, closed=True))
        c = codes[cell_i] % len(CELL_TYPE_COLORS)
        face_colors.append(CELL_TYPE_COLORS[c])

    coll = PatchCollection(
        mpl_patches,
        facecolors=face_colors,
        edgecolors="white",
        linewidths=0.4,
        alpha=0.75,
    )
    ax.add_collection(coll)

    if show_seeds:
        # Draw seed positions used for this tessellator
        key = position_key if position_key else (
            "X_optimized" if "X_optimized" in adata.obsm else "X_true"
        )
        pos = adata.obsm[key]
        seed_colors = [CELL_TYPE_COLORS[c % len(CELL_TYPE_COLORS)] for c in codes]
        ax.scatter(pos[:, 0], pos[:, 1], c=seed_colors, s=10, zorder=5,
                   edgecolors="k", linewidths=0.3)

    xmin, ymin, xmax, ymax = _well_extent(adata)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)

    if show_well_grid:
        _draw_well_grid(ax, adata)

    patches_legend = [
        mpatches.Patch(color=CELL_TYPE_COLORS[i % len(CELL_TYPE_COLORS)], label=str(lbl))
        for i, lbl in enumerate(unique_labels)
    ]
    ax.legend(handles=patches_legend, title=color_by, loc="upper right", fontsize=8)
    ax.set_aspect("equal")
    ax.set_xlabel("x (μm)")
    ax.set_ylabel("y (μm)")
    ax.set_title(title or "Voronoi territories")
    return fig


def plot_voronoi_comparison(
    adata: anndata.AnnData,
    tessellator_true,
    tessellator_opt,
    color_by: str = "cell_type",
    figsize: tuple = (16, 7),
) -> plt.Figure:
    """Side-by-side Voronoi territories: ground truth seed positions vs optimized.

    Both panels show complete territory fill — no empty space inside wells.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    plot_voronoi_territories(
        adata, tessellator_true,
        position_key="X_true",
        color_by=color_by,
        ax=ax1,
        title="Ground truth — Voronoi territories",
    )
    plot_voronoi_territories(
        adata, tessellator_opt,
        position_key="X_optimized",
        color_by=color_by,
        ax=ax2,
        title="Optimized — Voronoi territories",
    )
    fig.tight_layout()
    return fig


def plot_optimization_trajectory(
    loss_history: list[float],
    ax: plt.Axes | None = None,
) -> plt.Figure:
    """Line plot of objective value vs. optimizer iteration."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4))
    else:
        fig = ax.get_figure()

    ax.plot(loss_history, color="steelblue", lw=1.5)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Objective value")
    ax.set_title("Optimization trajectory")
    ax.grid(True, alpha=0.3)
    return fig


def plot_position_comparison(
    adata: anndata.AnnData,
    figsize: tuple = (14, 6),
) -> plt.Figure:
    """Side-by-side scatter plots: ground truth | random init | optimized."""
    keys = ["X_true", "X_initial", "X_optimized"]
    titles = ["Ground truth", "Random init", "Optimized"]
    available = [(k, t) for k, t in zip(keys, titles) if k in adata.obsm]

    fig, axes = plt.subplots(1, len(available), figsize=figsize)
    if len(available) == 1:
        axes = [axes]

    for ax, (key, title) in zip(axes, available):
        plot_well_grid(adata, position_key=key, ax=ax, title=title)

    fig.tight_layout()
    return fig

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.collections import PatchCollection
from scipy.stats import entropy as _shannon_entropy
import anndata

plt.rcParams["font.family"] = "Arial"
plt.rcParams["figure.facecolor"] = "none"
plt.rcParams["axes.facecolor"] = "none"
plt.rcParams["savefig.transparent"] = True

CELL_TYPE_COLORS = plt.cm.tab10.colors

FS_TITLE  = 20
FS_LABEL  = 18
FS_TICK   = 15
FS_LEGEND = 15


def _well_extent(adata: anndata.AnnData) -> tuple[float, float, float, float]:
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


def _style_ax(ax: plt.Axes, title: str | None = None,
              xlabel: str = "x (μm)", ylabel: str = "y (μm)") -> None:
    """Apply uniform font sizes to an axes."""
    if title:
        ax.set_title(title, fontsize=FS_TITLE, pad=8)
    ax.set_xlabel(xlabel, fontsize=FS_LABEL)
    ax.set_ylabel(ylabel, fontsize=FS_LABEL)
    ax.tick_params(axis="both", labelsize=FS_TICK)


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
    ax.legend(handles=patches, title=color_by, loc="upper right",
              fontsize=FS_LEGEND, title_fontsize=FS_LEGEND)
    ax.set_aspect("equal")
    _style_ax(ax, title or f"{position_key} ({color_by})")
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
    show_legend: bool = True,
) -> plt.Figure:
    """Draw Voronoi polygons clipped to well boundaries, filled by cell type."""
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
        linewidths=2.0,
        alpha=0.6,
    )
    ax.add_collection(coll)

    if show_seeds:
        key = position_key if position_key else (
            "X_optimized" if "X_optimized" in adata.obsm else "X_true"
        )
        pos = adata.obsm[key]
        seed_colors = [CELL_TYPE_COLORS[c % len(CELL_TYPE_COLORS)] for c in codes]
        ax.scatter(pos[:, 0], pos[:, 1], c=seed_colors, s=12, zorder=5,
                   edgecolors="k", linewidths=0.4)

    xmin, ymin, xmax, ymax = _well_extent(adata)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)

    if show_well_grid:
        _draw_well_grid(ax, adata)

    if show_legend:
        legend_patches = [
            mpatches.Patch(color=CELL_TYPE_COLORS[i % len(CELL_TYPE_COLORS)], label=str(lbl))
            for i, lbl in enumerate(unique_labels)
        ]
        ax.legend(handles=legend_patches, title=color_by, loc="upper right",
                  fontsize=FS_LEGEND, title_fontsize=FS_LEGEND)

    ax.set_aspect("equal")
    _style_ax(ax, title or "Voronoi territories")
    return fig


def plot_voronoi_comparison(
    adata: anndata.AnnData,
    tessellator_true,
    tessellator_opt,
    color_by: str = "cell_type",
    figsize: tuple = (18, 8),
) -> plt.Figure:
    """Side-by-side: ground truth vs optimized Voronoi territories."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    plot_voronoi_territories(adata, tessellator_true, position_key="X_true",
                             color_by=color_by, ax=ax1,
                             title="Ground truth — Voronoi territories")
    plot_voronoi_territories(adata, tessellator_opt, position_key="X_optimized",
                             color_by=color_by, ax=ax2,
                             title="Optimized — Voronoi territories",
                             show_legend=False)
    fig.tight_layout()
    return fig


def plot_voronoi_triple(
    adata: anndata.AnnData,
    tessellator_naive,
    tessellator_true,
    tessellator_opt,
    color_by: str = "cell_type",
    figsize: tuple = (24, 8),
) -> plt.Figure:
    """Three-panel comparison: naive equal-partition | ground truth | optimized."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=figsize)

    plot_voronoi_territories(
        adata, tessellator_naive,
        position_key=None,
        color_by=color_by, ax=ax1,
        title="Naive — equal partition",
        show_seeds=False,
        show_legend=False,
        show_well_grid=False,
    )
    plot_voronoi_territories(
        adata, tessellator_true,
        position_key="X_true",
        color_by=color_by, ax=ax2,
        title="Ground truth — Voronoi",
        show_legend=False,
    )
    plot_voronoi_territories(
        adata, tessellator_opt,
        position_key="X_optimized",
        color_by=color_by, ax=ax3,
        title="Optimized — Voronoi",
        show_legend=False,
    )

    fig.tight_layout()
    return fig


def find_mixed_bbox(
    adata: anndata.AnnData,
    window_wells: int = 3,
    color_by: str = "cell_type",
) -> tuple[float, float, float, float]:
    """Find the well-block with the most cell-type diversity.

    Slides a window of `window_wells × window_wells` wells across the grid and
    picks the block whose cell-type distribution has the highest Shannon entropy
    (most balanced mix).  Returns (xmin, ymin, xmax, ymax) in μm.
    """
    wg = adata.uns.get("well_grid", {})
    well_size = wg.get("well_size_um", 100.0)
    n_rows = wg.get("n_rows", 10)
    n_cols = wg.get("n_cols", 10)

    positions = adata.obsm["X_true"]
    codes, _ = _label_codes(adata, color_by)
    n_types = len(np.unique(codes))

    best_score = -1.0
    best_bbox = (0.0, 0.0, window_wells * well_size, window_wells * well_size)

    for r0 in range(n_rows - window_wells + 1):
        for c0 in range(n_cols - window_wells + 1):
            xmin = c0 * well_size
            ymin = r0 * well_size
            xmax = xmin + window_wells * well_size
            ymax = ymin + window_wells * well_size

            mask = (
                (positions[:, 0] >= xmin) & (positions[:, 0] < xmax) &
                (positions[:, 1] >= ymin) & (positions[:, 1] < ymax)
            )
            if mask.sum() < n_types:
                continue

            counts = np.bincount(codes[mask], minlength=n_types).astype(float)
            score = float(_shannon_entropy(counts + 1e-9))  # higher = more uniform mix
            if score > best_score:
                best_score = score
                best_bbox = (xmin, ymin, xmax, ymax)

    return best_bbox


def _apply_zoom(ax: plt.Axes, bbox: tuple[float, float, float, float],
                adata: anndata.AnnData, grid_emphasis: bool = False) -> None:
    """Set axis limits to bbox and redraw well-grid lines clipped to bbox.

    grid_emphasis=True draws the grid as bold solid black lines (for the
    naive panel, where there is no Voronoi structure to anchor the eye).
    """
    xmin, ymin, xmax, ymax = bbox
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)

    if grid_emphasis:
        grid_kwargs = dict(color="black", lw=2.5, alpha=1.0, linestyle="-")
    else:
        grid_kwargs = dict(color="gray", lw=0.8, alpha=0.7)

    # Redraw well grid clipped to zoom region
    wg = adata.uns.get("well_grid", {})
    well_size = wg.get("well_size_um", 100.0)
    n_rows = wg.get("n_rows", 10)
    n_cols = wg.get("n_cols", 10)
    for r in range(n_rows + 1):
        y = r * well_size
        if ymin <= y <= ymax:
            ax.axhline(y, **grid_kwargs)
    for c in range(n_cols + 1):
        x = c * well_size
        if xmin <= x <= xmax:
            ax.axvline(x, **grid_kwargs)


def plot_voronoi_triple_zoom(
    adata: anndata.AnnData,
    tessellator_naive,
    tessellator_true,
    tessellator_opt,
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
    color_by: str = "cell_type",
    figsize: tuple = (7,16),
) -> plt.Figure:
    """Zoomed triple comparison over a user-specified region.

    Reuses precomputed tessellators — only the axis limits change.

    Args:
        xmin, ymin, xmax, ymax: zoom region in μm (tissue coordinates).

    Example::

        # First call find_mixed_bbox to discover a good region, then pass it:
        bbox = find_mixed_bbox(adata, window_wells=3)
        fig = plot_voronoi_triple_zoom(adata, naive, true, opt, *bbox)

        # Or specify manually:
        fig = plot_voronoi_triple_zoom(adata, naive, true, opt,
                                       xmin=300, ymin=200, xmax=600, ymax=500)
    """
    zoom_label = f"x [{xmin:.0f}, {xmax:.0f}]  y [{ymin:.0f}, {ymax:.0f}] μm"

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=figsize)

    for ax, tessellator, pos_key, show_s, ttl, grid_emphasis in [
        (ax1, tessellator_naive, None,          True, None, True),
        (ax2, tessellator_true,  "X_true",      True, None, False),
        (ax3, tessellator_opt,   "X_optimized", True, None, False),
    ]:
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
            linewidths=2.,
            alpha=0.7,
        )
        ax.add_collection(coll)

        if show_s and pos_key:
            pos = adata.obsm[pos_key]
            seed_colors = [CELL_TYPE_COLORS[c % len(CELL_TYPE_COLORS)] for c in codes]
            # show only seeds inside the zoom box
            mask = (
                (pos[:, 0] >= xmin) & (pos[:, 0] <= xmax) &
                (pos[:, 1] >= ymin) & (pos[:, 1] <= ymax)
            )
            ax.scatter(pos[mask, 0], pos[mask, 1],
                       c=[seed_colors[i] for i in np.where(mask)[0]],
                       s=40, zorder=5, edgecolors="k", linewidths=0.6)

        _apply_zoom(ax, (xmin, ymin, xmax, ymax), adata, grid_emphasis=grid_emphasis)
        ax.set_aspect("equal")
        _style_ax(ax, ttl)

    # # Shared legend on first panel
    # codes, unique_labels = _label_codes(adata, color_by)
    # legend_patches = [
    #     mpatches.Patch(color=CELL_TYPE_COLORS[i % len(CELL_TYPE_COLORS)], label=str(lbl))
    #     for i, lbl in enumerate(unique_labels)
    # ]
    # ax1.legend(handles=legend_patches, title=color_by, loc="upper right",
    #            fontsize=FS_LEGEND, title_fontsize=FS_LEGEND)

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
    ax.grid(True, alpha=0.3)
    _style_ax(ax, "Optimization trajectory", xlabel="Iteration", ylabel="Objective value")
    return fig


def plot_position_comparison(
    adata: anndata.AnnData,
    figsize: tuple = (16, 6),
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

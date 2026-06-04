import numpy as np
import pytest

from spomics_voronoi.optimization import VoronoiSeedOptimizer
from spomics_voronoi.optimization.objective import total_objective


def test_gradient_is_finite(small_adata, small_graph, small_well_grid):
    opt = VoronoiSeedOptimizer(
        small_adata, small_graph, small_well_grid,
        alpha=1.0, beta=0.5, gamma=0.5, max_iter=5, random_state=0
    )
    flat0 = opt.initialize_positions("random")
    _, grad = total_objective(
        flat0,
        n_cells=small_adata.n_obs,
        same_type_edges=opt._same_type_edges,
        neighboring_well_pairs=opt._neighboring_well_pairs,
        well_to_cells=opt._well_to_cells,
        cell_types=opt._cell_types,
        alpha=1.0, beta=0.5, gamma=0.5, sigma=25.0,
    )
    assert np.isfinite(grad).all(), "Gradient contains non-finite values at initialization"


def test_loss_decreases(small_adata, small_graph, small_well_grid):
    opt = VoronoiSeedOptimizer(
        small_adata, small_graph, small_well_grid,
        alpha=1.0, beta=0.5, gamma=0.5, max_iter=50, random_state=1
    )
    result = opt.run("random")
    assert len(opt.loss_history) >= 2
    assert opt.loss_history[-1] <= opt.loss_history[0] + 1e-6, (
        f"Loss did not decrease: {opt.loss_history[0]:.4f} → {opt.loss_history[-1]:.4f}"
    )


def test_bounds_respected_after_optimization(small_adata, small_graph, small_well_grid):
    opt = VoronoiSeedOptimizer(
        small_adata, small_graph, small_well_grid,
        alpha=1.0, beta=0.5, gamma=0.5, max_iter=20, random_state=2
    )
    opt.run("random")
    positions = opt.get_optimized_positions()
    well_indices = small_adata.obs["well_idx"].values
    for i, well_idx in enumerate(well_indices):
        xmin, ymin, xmax, ymax = small_well_grid.well_bbox(int(well_idx))
        assert positions[i, 0] >= xmin - 0.01, f"Cell {i} x below lower bound"
        assert positions[i, 0] <= xmax + 0.01, f"Cell {i} x above upper bound"
        assert positions[i, 1] >= ymin - 0.01, f"Cell {i} y below lower bound"
        assert positions[i, 1] <= ymax + 0.01, f"Cell {i} y above upper bound"


def test_update_adata(small_adata, small_graph, small_well_grid):
    opt = VoronoiSeedOptimizer(
        small_adata, small_graph, small_well_grid, max_iter=10, random_state=3
    )
    opt.run("random")
    opt.update_adata()
    assert "X_optimized" in small_adata.obsm
    assert "optimization_uncertainty" in small_adata.obs.columns

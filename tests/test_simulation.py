import numpy as np
import pytest
from scipy import stats

from spomics_voronoi.simulation import SPOMICSSimulator
from spomics_voronoi.simulation.cell_types import CellTypeLibrary


def test_adata_shape(small_adata):
    assert small_adata.X.shape[1] == 20
    assert small_adata.n_obs > 0


def test_obs_columns(small_adata):
    for col in ["cell_type", "well_idx", "well_row", "well_col", "domain_id"]:
        assert col in small_adata.obs.columns


def test_obsm_keys(small_adata):
    assert "X_true" in small_adata.obsm
    assert "X_well_center" in small_adata.obsm
    assert small_adata.obsm["X_true"].shape == (small_adata.n_obs, 2)


def test_positions_inside_well(small_adata):
    """Each cell's ground truth position must lie strictly within its well bbox."""
    grid = small_adata.uns["well_grid_obj"]
    true_pos = small_adata.obsm["X_true"]
    well_indices = small_adata.obs["well_idx"].values
    for i, well_idx in enumerate(well_indices):
        xmin, ymin, xmax, ymax = grid.well_bbox(int(well_idx))
        assert xmin < true_pos[i, 0] < xmax, f"Cell {i} x out of well {well_idx}"
        assert ymin < true_pos[i, 1] < ymax, f"Cell {i} y out of well {well_idx}"


def test_expression_poisson_marker_genes():
    """Marker genes should have significantly higher mean expression than non-markers."""
    lib = CellTypeLibrary(n_cell_types=2, n_genes=20, random_state=1)
    expr = lib.sample_expression(0, n_cells=200)
    marker_idx = lib.get_marker_genes(0)
    non_marker_idx = [i for i in range(20) if i not in marker_idx]

    marker_mean = expr[:, marker_idx].mean()
    non_marker_mean = expr[:, non_marker_idx].mean()
    assert marker_mean > non_marker_mean * 5, "Marker genes should be much higher expressed"


def test_reproducibility():
    sim1 = SPOMICSSimulator(grid_shape=(3, 3), n_cell_types=2, n_genes=10, random_state=99)
    sim2 = SPOMICSSimulator(grid_shape=(3, 3), n_cell_types=2, n_genes=10, random_state=99)
    a1 = sim1.simulate()
    a2 = sim2.simulate()
    np.testing.assert_array_equal(a1.X, a2.X)
    np.testing.assert_array_equal(a1.obsm["X_true"], a2.obsm["X_true"])


def test_cells_per_well(small_adata):
    counts = small_adata.obs["well_idx"].value_counts()
    assert counts.min() >= 1
    assert counts.max() <= 3

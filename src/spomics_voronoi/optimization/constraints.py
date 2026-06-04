from __future__ import annotations

import numpy as np
import anndata
from scipy.optimize import Bounds

from ..simulation.well_grid import WellGrid


def build_bounds(
    adata: anndata.AnnData,
    well_grid: WellGrid,
    margin_um: float = 1.0,
) -> Bounds:
    """Build per-cell bounding box constraints.

    The flat position vector is [x_0, y_0, x_1, y_1, ...] of length 2*n_cells.
    Each cell is confined to its well bounding box (minus a small margin so
    the optimizer never sits exactly on the boundary).
    """
    n_cells = adata.n_obs
    lb = np.empty(2 * n_cells)
    ub = np.empty(2 * n_cells)

    well_indices = adata.obs["well_idx"].values
    for i, well_idx in enumerate(well_indices):
        xmin, ymin, xmax, ymax = well_grid.well_bbox(int(well_idx))
        lb[2 * i] = xmin + margin_um
        lb[2 * i + 1] = ymin + margin_um
        ub[2 * i] = xmax - margin_um
        ub[2 * i + 1] = ymax - margin_um

    return Bounds(lb=lb, ub=ub)

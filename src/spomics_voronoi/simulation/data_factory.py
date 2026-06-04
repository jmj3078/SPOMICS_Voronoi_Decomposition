from __future__ import annotations

import numpy as np
import pandas as pd
import anndata

from .cell_types import CellTypeLibrary
from .well_grid import WellGrid


class SPOMICSSimulator:
    """Simulates a SPOMICS experiment with spatial co-occupancy.

    Each well in a 2D grid is assigned a spatial domain, and each domain is
    dominated by one cell type.  Multiple cells per well are drawn; ground
    truth positions are placed uniformly inside the well with a small same-type
    cohesion nudge so recovery is non-trivial.
    """

    def __init__(
        self,
        grid_shape: tuple[int, int] = (10, 10),
        well_size_um: float = 100.0,
        n_cell_types: int = 4,
        n_genes: int = 50,
        cells_per_well_range: tuple[int, int] = (1, 5),
        n_spatial_domains: int = 4,
        domain_type_map: dict[int, int] | None = None,
        lambda_high: float = 20.0,
        lambda_low: float = 1.0,
        cohesion_strength: float = 0.15,
        random_state: int | None = 42,
    ) -> None:
        self.grid_shape = grid_shape
        self.well_size_um = well_size_um
        self.n_cell_types = n_cell_types
        self.n_genes = n_genes
        self.cells_per_well_range = cells_per_well_range
        self.n_spatial_domains = n_spatial_domains
        self.domain_type_map = domain_type_map
        self.lambda_high = lambda_high
        self.lambda_low = lambda_low
        self.cohesion_strength = cohesion_strength
        self.random_state = random_state
        self.rng = np.random.default_rng(random_state)

    def simulate(self) -> anndata.AnnData:
        cell_lib = CellTypeLibrary(
            self.n_cell_types,
            self.n_genes,
            self.lambda_high,
            self.lambda_low,
            random_state=self.random_state,
        )
        grid = WellGrid(
            self.grid_shape,
            self.well_size_um,
            random_state=self.random_state,
        )
        domain_assignment = grid.assign_spatial_domains(self.n_spatial_domains)

        if self.domain_type_map is None:
            n_domains = len(np.unique(domain_assignment))
            domain_type_map = {d: d % self.n_cell_types for d in range(n_domains)}
        else:
            domain_type_map = self.domain_type_map

        records: list[dict] = []
        expressions: list[np.ndarray] = []

        for well_idx in range(grid.n_wells):
            n_cells = int(
                self.rng.integers(
                    self.cells_per_well_range[0],
                    self.cells_per_well_range[1] + 1,
                )
            )
            domain_id = domain_assignment[well_idx]
            dominant_type = domain_type_map[domain_id]

            for local_i in range(n_cells):
                # Assign cell type: dominant type with high probability, minority otherwise
                if self.rng.random() < 0.80:
                    cell_type = dominant_type
                else:
                    other_types = [t for t in range(self.n_cell_types) if t != dominant_type]
                    cell_type = int(self.rng.choice(other_types))

                expr = cell_lib.sample_expression(cell_type, n_cells=1)[0]
                expressions.append(expr)

                records.append(
                    {
                        "cell_type": cell_type,
                        "well_idx": well_idx,
                        "well_row": well_idx // grid.n_cols,
                        "well_col": well_idx % grid.n_cols,
                        "domain_id": domain_id,
                        "_local_i": local_i,
                        "_n_local": n_cells,
                    }
                )

        n_cells_total = len(records)
        X = np.vstack(expressions)

        obs = pd.DataFrame(records)
        obs.index = [f"cell_{i:05d}" for i in range(n_cells_total)]
        obs["cell_id"] = obs.index

        # Ground truth positions: uniform random per well + cohesion nudge
        true_positions = self._place_cells(obs, grid)

        var = pd.DataFrame(
            {
                "gene_id": [f"gene_{i}" for i in range(self.n_genes)],
                "marker_type": np.repeat(
                    np.arange(self.n_cell_types),
                    [
                        len(cell_lib.get_marker_genes(t))
                        for t in range(self.n_cell_types)
                    ],
                )[: self.n_genes],
            }
        )
        var.index = var["gene_id"]

        adata = anndata.AnnData(X=X, obs=obs, var=var)
        adata.obsm["X_true"] = true_positions
        adata.obsm["X_well_center"] = grid.well_centers[obs["well_idx"].values]

        # Drop internal helper columns
        adata.obs.drop(columns=["_local_i", "_n_local"], inplace=True)

        adata.obs["cell_type"] = adata.obs["cell_type"].astype("category")

        adata.uns["simulation_params"] = {
            "grid_shape": self.grid_shape,
            "well_size_um": self.well_size_um,
            "n_cell_types": self.n_cell_types,
            "n_genes": self.n_genes,
            "cells_per_well_range": self.cells_per_well_range,
            "n_spatial_domains": self.n_spatial_domains,
            "random_state": self.random_state,
        }
        adata.uns["well_grid"] = {
            "well_centers": grid.well_centers,
            "domain_assignment": domain_assignment,
            "n_rows": grid.n_rows,
            "n_cols": grid.n_cols,
            "well_size_um": grid.well_size_um,
        }
        adata.uns["cell_type_lambdas"] = cell_lib.lambdas
        adata.uns["domain_type_map"] = domain_type_map
        adata.uns["well_grid_obj"] = grid

        return adata

    def _place_cells(self, obs: pd.DataFrame, grid: WellGrid) -> np.ndarray:
        """Sample positions; nudge same-type cells toward each other within each well."""
        n = len(obs)
        positions = np.zeros((n, 2))

        for well_idx, group in obs.groupby("well_idx"):
            idxs = group.index.tolist()
            row_indices = [obs.index.get_loc(i) for i in idxs]
            n_w = len(row_indices)

            raw = grid.sample_position_in_well(well_idx, n_w)
            xmin, ymin, xmax, ymax = grid.well_bbox(well_idx)

            types = obs.loc[idxs, "cell_type"].values
            nudged = raw.copy()

            for t in np.unique(types):
                mask = types == t
                if mask.sum() > 1:
                    centroid = raw[mask].mean(axis=0)
                    nudged[mask] = raw[mask] + self.cohesion_strength * (centroid - raw[mask])

            # Clip to well bbox
            nudged[:, 0] = np.clip(nudged[:, 0], xmin + 0.5, xmax - 0.5)
            nudged[:, 1] = np.clip(nudged[:, 1], ymin + 0.5, ymax - 0.5)

            for li, ri in enumerate(row_indices):
                positions[ri] = nudged[li]

        return positions.astype(np.float64)


def build_well_to_cells(adata: anndata.AnnData) -> dict[int, list[int]]:
    """Map well_idx → list of integer row indices in adata."""
    mapping: dict[int, list[int]] = {}
    for row_i, well_idx in enumerate(adata.obs["well_idx"].values):
        mapping.setdefault(int(well_idx), []).append(row_i)
    return mapping

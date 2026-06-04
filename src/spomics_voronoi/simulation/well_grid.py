from __future__ import annotations

import numpy as np
from scipy.spatial import KDTree


class WellGrid:
    """2D grid of square wells with spatial domain assignment.

    Wells are arranged in a regular grid; each well has a unique flat index
    mapping to a (row, col) pair.  Spatial domains are contiguous regions
    assigned via nearest-centroid seeded Voronoi on the well grid.
    """

    def __init__(
        self,
        grid_shape: tuple[int, int],
        well_size_um: float,
        random_state: int | None = None,
    ) -> None:
        self.n_rows, self.n_cols = grid_shape
        self.n_wells = self.n_rows * self.n_cols
        self.well_size_um = well_size_um
        self.rng = np.random.default_rng(random_state)

        rows, cols = np.meshgrid(np.arange(self.n_rows), np.arange(self.n_cols), indexing="ij")
        self.well_centers = np.column_stack(
            [
                (cols.ravel() + 0.5) * well_size_um,
                (rows.ravel() + 0.5) * well_size_um,
            ]
        ).astype(float)

        self.domain_assignment: np.ndarray | None = None

    # ------------------------------------------------------------------
    # Geometry helpers
    # ------------------------------------------------------------------

    def well_bbox(self, well_idx: int) -> tuple[float, float, float, float]:
        cx, cy = self.well_centers[well_idx]
        half = self.well_size_um / 2.0
        return cx - half, cy - half, cx + half, cy + half

    def sample_position_in_well(self, well_idx: int, n: int = 1) -> np.ndarray:
        xmin, ymin, xmax, ymax = self.well_bbox(well_idx)
        x = self.rng.uniform(xmin, xmax, n)
        y = self.rng.uniform(ymin, ymax, n)
        return np.column_stack([x, y])

    def get_neighbors(self, well_idx: int, radius_um: float) -> list[int]:
        cx, cy = self.well_centers[well_idx]
        dists = np.linalg.norm(self.well_centers - np.array([cx, cy]), axis=1)
        return [i for i in np.where((dists > 0) & (dists <= radius_um))[0]]

    def get_adjacent_wells(self, well_idx: int) -> list[int]:
        """Return the 4-connected (N/S/E/W) well neighbours."""
        row = well_idx // self.n_cols
        col = well_idx % self.n_cols
        neighbors = []
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            r2, c2 = row + dr, col + dc
            if 0 <= r2 < self.n_rows and 0 <= c2 < self.n_cols:
                neighbors.append(r2 * self.n_cols + c2)
        return neighbors

    def shared_edge_info(
        self, well_u: int, well_v: int
    ) -> tuple[float, int] | None:
        """Return (shared_coordinate, axis) for adjacent wells.

        axis=0 → vertical edge (x=const), axis=1 → horizontal edge (y=const).
        Returns None if wells are not adjacent.
        """
        ru, cu = divmod(well_u, self.n_cols)
        rv, cv = divmod(well_v, self.n_cols)
        if ru == rv and abs(cu - cv) == 1:
            x_edge = (max(cu, cv)) * self.well_size_um
            return x_edge, 0
        if cu == cv and abs(ru - rv) == 1:
            y_edge = (max(ru, rv)) * self.well_size_um
            return y_edge, 1
        return None

    # ------------------------------------------------------------------
    # Spatial domain assignment
    # ------------------------------------------------------------------

    def assign_spatial_domains(self, n_domains: int) -> np.ndarray:
        """Assign each well to a spatial domain via seeded nearest-centroid."""
        seed_indices = self.rng.choice(self.n_wells, size=n_domains, replace=False)
        seed_centers = self.well_centers[seed_indices]
        tree = KDTree(seed_centers)
        _, domain_ids = tree.query(self.well_centers)
        self.domain_assignment = domain_ids.astype(int)
        return self.domain_assignment

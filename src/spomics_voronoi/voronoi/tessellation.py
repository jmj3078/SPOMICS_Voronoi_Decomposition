from __future__ import annotations

import numpy as np
from scipy.spatial import Voronoi
from shapely.geometry import Polygon, MultiPolygon
from shapely.validation import make_valid

from ..simulation.well_grid import WellGrid


class WellVoronoiTessellator:
    """Computes a proper Voronoi tessellation over ALL cell seed positions.

    A single Voronoi diagram is computed for the full tissue extent — every
    point in the tissue belongs to exactly one cell's territory (the nearest
    seed).  Well grid lines are just a visualization overlay; they do NOT act
    as boundaries for the tessellation.

    The tissue bounding box (0 to n_cols*well_size × n_rows*well_size) is used
    as the clip polygon, so every territory polygon is finite.
    """

    def __init__(
        self,
        positions: np.ndarray,          # (n_cells, 2) seed coordinates
        well_to_cells: dict[int, list[int]],
        well_grid: WellGrid,
    ) -> None:
        self.positions = np.asarray(positions, dtype=float)
        self.well_to_cells = well_to_cells
        self.well_grid = well_grid
        self._territories: dict[int, Polygon] | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compute(self) -> dict[int, Polygon]:
        """Compute the full-tissue Voronoi tessellation.

        Returns a dict mapping cell index → Shapely Polygon (the cell's
        Voronoi region clipped to the tissue bounding box).
        """
        tissue_box = self._tissue_box()
        seeds = self._deduplicate(self.positions)
        polys = self._bounded_voronoi(seeds, tissue_box)
        self._territories = {i: polys[i] for i in range(len(self.positions))}
        return self._territories

    @property
    def territories(self) -> dict[int, Polygon]:
        if self._territories is None:
            self.compute()
        return self._territories

    def get_territory_areas(self) -> np.ndarray:
        n = len(self.positions)
        areas = np.zeros(n)
        for cell_i, poly in self.territories.items():
            areas[cell_i] = poly.area
        return areas

    def territory_overlap(self, cell_i: int, cell_j: int) -> float:
        pi = self.territories.get(cell_i)
        pj = self.territories.get(cell_j)
        if pi is None or pj is None:
            return 0.0
        return float(pi.intersection(pj).area)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _tissue_box(self) -> Polygon:
        w = self.well_grid.well_size_um
        xmax = self.well_grid.n_cols * w
        ymax = self.well_grid.n_rows * w
        return Polygon([(0, 0), (xmax, 0), (xmax, ymax), (0, ymax)])

    def _deduplicate(self, seeds: np.ndarray, min_dist: float = 2.0) -> np.ndarray:
        """Perturb near-coincident seeds so Voronoi is non-degenerate.

        Uses random angular displacement for each point that is too close to
        any earlier point.  Runs until no pair is within min_dist or 50 iters.
        """
        seeds = seeds.copy()
        rng = np.random.default_rng(0)
        xmax = self.well_grid.n_cols * self.well_grid.well_size_um
        ymax = self.well_grid.n_rows * self.well_grid.well_size_um

        for _ in range(50):
            diffs = seeds[:, None, :] - seeds[None, :, :]       # (n,n,2)
            dists = np.sqrt((diffs ** 2).sum(axis=-1))           # (n,n)
            np.fill_diagonal(dists, np.inf)
            close = (dists < min_dist).any(axis=0)               # (n,)
            if not close.any():
                break
            for j in np.where(close)[0]:
                angle = rng.uniform(0, 2 * np.pi)
                seeds[j, 0] = np.clip(seeds[j, 0] + np.cos(angle) * min_dist * 1.5,
                                      0.5, xmax - 0.5)
                seeds[j, 1] = np.clip(seeds[j, 1] + np.sin(angle) * min_dist * 1.5,
                                      0.5, ymax - 0.5)
        return seeds

    def _bounded_voronoi(
        self, seeds: np.ndarray, clip_box: Polygon
    ) -> list[Polygon]:
        """Compute Voronoi regions for all seeds, clipped to clip_box.

        Mirror-point technique: reflect every seed across all four edges of
        the bounding box so that all original regions are bounded (no -1
        infinity vertex).  Only the first n regions (original seeds) are
        returned.
        """
        xmin, ymin, xmax, ymax = clip_box.bounds
        n = len(seeds)

        # Reflect seeds across all four edges to bound every region
        mirrors = np.vstack([
            np.column_stack([2 * xmin - seeds[:, 0], seeds[:, 1]]),  # left
            np.column_stack([2 * xmax - seeds[:, 0], seeds[:, 1]]),  # right
            np.column_stack([seeds[:, 0], 2 * ymin - seeds[:, 1]]),  # bottom
            np.column_stack([seeds[:, 0], 2 * ymax - seeds[:, 1]]),  # top
        ])
        all_points = np.vstack([seeds, mirrors])

        try:
            vor = Voronoi(all_points)
        except Exception:
            return [clip_box] * n

        polys: list[Polygon] = []
        for i in range(n):
            region_idx = vor.point_region[i]
            region = vor.regions[region_idx]

            if not region or -1 in region:
                # Should not happen with mirrors, but fall back gracefully
                polys.append(clip_box)
                continue

            try:
                verts = vor.vertices[region]
                raw = Polygon(verts)
                if not raw.is_valid:
                    raw = make_valid(raw)
                clipped = raw.intersection(clip_box)
                if clipped.is_empty:
                    clipped = clip_box
                # Keep only the largest piece if intersection splits the poly
                if isinstance(clipped, MultiPolygon):
                    clipped = max(clipped.geoms, key=lambda p: p.area)
                polys.append(clipped)
            except Exception:
                polys.append(clip_box)

        return polys

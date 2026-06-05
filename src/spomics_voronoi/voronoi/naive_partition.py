from __future__ import annotations

import numpy as np
from shapely.geometry import Polygon

from ..simulation.well_grid import WellGrid


class WellEqualPartition:
    """Divide each well into equal rectangular strips — one per cell.

    This represents the *naive* spatial assignment when no positional
    information is available.  All cells in the same well are treated as
    indistinguishable: each gets an equal share of the well area.

    Strips are arranged horizontally (along the x-axis).  Cell order within
    a well follows the order in well_to_cells.

    This is NOT a Voronoi diagram — no seed positions are needed or used.
    """

    def __init__(
        self,
        well_to_cells: dict[int, list[int]],
        well_grid: WellGrid,
        n_cells_total: int,
    ) -> None:
        self.well_to_cells = well_to_cells
        self.well_grid = well_grid
        self.n_cells_total = n_cells_total
        self._territories: dict[int, Polygon] | None = None

    def compute(self) -> dict[int, Polygon]:
        territories: dict[int, Polygon] = {}

        for well_idx, cells in self.well_to_cells.items():
            xmin, ymin, xmax, ymax = self.well_grid.well_bbox(well_idx)
            n = len(cells)

            if n == 1:
                territories[cells[0]] = Polygon(
                    [(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)]
                )
            else:
                strip_w = (xmax - xmin) / n
                for k, cell_i in enumerate(cells):
                    x0 = xmin + k * strip_w
                    x1 = xmin + (k + 1) * strip_w
                    territories[cell_i] = Polygon(
                        [(x0, ymin), (x1, ymin), (x1, ymax), (x0, ymax)]
                    )

        self._territories = territories
        return territories

    @property
    def territories(self) -> dict[int, Polygon]:
        if self._territories is None:
            self.compute()
        return self._territories

    def get_territory_areas(self) -> np.ndarray:
        areas = np.zeros(self.n_cells_total)
        for cell_i, poly in self.territories.items():
            areas[cell_i] = poly.area
        return areas

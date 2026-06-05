from __future__ import annotations

import numpy as np
import anndata
from scipy.optimize import minimize, OptimizeResult

from ..simulation.well_grid import WellGrid
from ..simulation.data_factory import build_well_to_cells
from ..graph.graph_builder import SpatialMolecularGraph
from .constraints import build_bounds
from .objective import total_objective


class VoronoiSeedOptimizer:
    """Optimizes per-cell 2D positions within well bounding boxes.

    Minimizes a three-term molecular consistency objective using L-BFGS-B.
    After running, call update_adata() to write results back into the AnnData.
    """

    def __init__(
        self,
        adata: anndata.AnnData,
        graph: SpatialMolecularGraph,
        well_grid: WellGrid,
        alpha: float = 1.0,
        beta: float = 0.5,
        gamma: float = 0.5,
        min_cell_dist_um: float = 10.0,
        sigma_um: float = 25.0,
        method: str = "L-BFGS-B",
        max_iter: int = 500,
        random_state: int | None = 42,
    ) -> None:
        self.adata = adata
        self.graph = graph
        self.well_grid = well_grid
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.min_cell_dist_um = min_cell_dist_um
        self.sigma_um = sigma_um
        self.method = method
        self.max_iter = max_iter
        self.rng = np.random.default_rng(random_state)

        self._result: OptimizeResult | None = None
        self._initial_positions: np.ndarray | None = None
        self.loss_history: list[float] = []

        self._cell_types = adata.obs["cell_type"].cat.codes.values.astype(int)
        self._well_to_cells = build_well_to_cells(adata)
        self._same_type_edges = graph.get_same_type_edges()
        self._neighboring_well_pairs = self._build_neighboring_well_pairs()
        self._bounds = build_bounds(adata, well_grid)

        # Auto-normalize repulsion coefficient relative to the clustering force.
        # At d = r_min the clustering gradient is 2·α·w·r_min and the repulsion
        # gradient is 2·coeff·(r_min - d) = 0, so we scale by the max edge weight
        # and multiply by a factor k so repulsion clearly dominates when d << r_min.
        w_max = max((abs(w) for _, _, w in self._same_type_edges), default=1.0)
        k = 10.0  # repulsion is 10× stronger than clustering at equal distance
        self._repulsion_coeff = k * self.alpha * w_max

    def _build_neighboring_well_pairs(self) -> list[tuple[int, int, float, int]]:
        """Collect (well_u, well_v, edge_coord, axis) for all adjacent well pairs."""
        pairs = []
        visited = set()
        for well_u in range(self.well_grid.n_wells):
            for well_v in self.well_grid.get_adjacent_wells(well_u):
                key = (min(well_u, well_v), max(well_u, well_v))
                if key in visited:
                    continue
                visited.add(key)
                info = self.well_grid.shared_edge_info(well_u, well_v)
                if info is not None:
                    edge_coord, axis = info
                    pairs.append((well_u, well_v, edge_coord, axis))
        return pairs

    def initialize_positions(self, strategy: str = "random") -> np.ndarray:
        """Initialize flat position vector.

        Strategies:
          'random'      — uniform random within each well's bounding box.
          'well_center' — all cells start at well center (debug baseline).
          'true'        — initialize from ground truth (sanity check).
        """
        n = self.adata.n_obs
        flat = np.zeros(2 * n)
        well_indices = self.adata.obs["well_idx"].values

        if strategy == "true":
            pos = self.adata.obsm["X_true"]
            flat = pos.ravel().copy()
        elif strategy == "well_center":
            pos = self.adata.obsm["X_well_center"]
            flat = pos.ravel().copy()
        else:  # random
            for i, well_idx in enumerate(well_indices):
                xmin, ymin, xmax, ymax = self.well_grid.well_bbox(int(well_idx))
                flat[2 * i] = self.rng.uniform(xmin + 1, xmax - 1)
                flat[2 * i + 1] = self.rng.uniform(ymin + 1, ymax - 1)

        self._initial_positions = flat.copy()
        return flat

    def run(self, init_strategy: str = "random") -> OptimizeResult:
        """Two-phase optimization.

        Phase 1 — molecular clustering (α, β, γ): converges the spatial
        layout driven by expression similarity.  Repulsion is OFF so the
        clustering term is not drowned out by scale differences.

        Phase 2 — minimum-distance enforcement (r_min): starts from the
        Phase-1 result and runs a repulsion-only objective at high weight.
        Because clustering is excluded, the repulsion is the dominant term
        and L-BFGS-B can cleanly enforce the minimum separation.
        """
        flat0 = self.initialize_positions(init_strategy)
        self.loss_history = []

        # ---- Phase 1: spatial clustering --------------------------------
        def _clustering_obj(flat):
            val, grad = total_objective(
                flat,
                n_cells=self.adata.n_obs,
                same_type_edges=self._same_type_edges,
                neighboring_well_pairs=self._neighboring_well_pairs,
                well_to_cells=self._well_to_cells,
                cell_types=self._cell_types,
                alpha=self.alpha,
                beta=self.beta,
                gamma=self.gamma,
                sigma=self.sigma_um,
                r_min=0.0,           # repulsion OFF in phase 1
                repulsion_coeff=0.0,
            )
            self.loss_history.append(val)
            return val, grad

        result1 = minimize(
            _clustering_obj,
            flat0,
            method=self.method,
            jac=True,
            bounds=self._bounds,
            options={"maxiter": self.max_iter, "ftol": 1e-10, "gtol": 1e-6},
        )

        # ---- Phase 2: enforce minimum separation ------------------------
        if self.min_cell_dist_um > 0.0:
            # Break symmetry: cells collapsed to the same position have a
            # zero gradient (diff = 0), so the optimizer cannot push them.
            # Solution: place every cell in each well on a circle whose radius
            # is chosen so that the minimum pairwise distance is already >= r_min.
            #
            # For n equally-spaced points on a circle of radius R:
            #   d_min = 2·R·sin(π/n)  =>  R = r_min / (2·sin(π/n))
            # A random rotation is applied so no two runs produce the same layout.
            flat2_start = result1.x.copy()
            pos2 = flat2_start.reshape(-1, 2)
            well_indices = self.adata.obs["well_idx"].values
            r_min = self.min_cell_dist_um

            for cells in self._well_to_cells.values():
                n_w = len(cells)
                if n_w < 2:
                    continue

                cell_i0 = cells[0]
                well_idx = int(well_indices[cell_i0])
                xmin, ymin, xmax, ymax = self.well_grid.well_bbox(well_idx)
                cx, cy = (xmin + xmax) / 2.0, (ymin + ymax) / 2.0
                max_r = min(xmax - xmin, ymax - ymin) / 2.0 - 1.0  # 1 μm margin

                # Radius that guarantees d_min >= r_min for n equally-spaced points
                required_r = r_min / (2.0 * np.sin(np.pi / n_w))
                circle_r = min(required_r, max_r)

                start_angle = self.rng.uniform(0, 2 * np.pi)
                for local_k, cell_i in enumerate(cells):
                    angle = start_angle + 2 * np.pi * local_k / n_w
                    px = np.clip(cx + circle_r * np.cos(angle), xmin + 0.5, xmax - 0.5)
                    py = np.clip(cy + circle_r * np.sin(angle), ymin + 0.5, ymax - 0.5)
                    pos2[cell_i, 0] = px
                    pos2[cell_i, 1] = py

            flat2_start = pos2.ravel()

            def _repulsion_obj(flat):
                val, grad = total_objective(
                    flat,
                    n_cells=self.adata.n_obs,
                    same_type_edges=[],   # clustering OFF so scale is clean
                    neighboring_well_pairs=[],
                    well_to_cells=self._well_to_cells,
                    cell_types=self._cell_types,
                    alpha=0.0,
                    beta=0.0,
                    gamma=0.0,
                    sigma=self.sigma_um,
                    r_min=self.min_cell_dist_um,
                    repulsion_coeff=self._repulsion_coeff,
                )
                self.loss_history.append(val)
                return val, grad

            result2 = minimize(
                _repulsion_obj,
                flat2_start,
                method=self.method,
                jac=True,
                bounds=self._bounds,
                options={"maxiter": self.max_iter, "ftol": 1e-15, "gtol": 1e-8},
            )
            self._result = result2
        else:
            self._result = result1

        return self._result

    def get_optimized_positions(self) -> np.ndarray:
        if self._result is None:
            raise RuntimeError("Call run() before get_optimized_positions().")
        return self._result.x.reshape(self.adata.n_obs, 2)

    def get_initial_positions(self) -> np.ndarray:
        if self._initial_positions is None:
            raise RuntimeError("Call run() (or initialize_positions()) first.")
        return self._initial_positions.reshape(self.adata.n_obs, 2)

    def update_adata(self, adata: anndata.AnnData | None = None) -> anndata.AnnData:
        """Write optimized positions and per-cell uncertainty into adata."""
        target = adata if adata is not None else self.adata
        pos = self.get_optimized_positions()
        target.obsm["X_optimized"] = pos
        target.obsm["X_initial"] = self.get_initial_positions()

        # Uncertainty proxy: gradient norm per cell at convergence
        _, grad_flat = total_objective(
            self._result.x,
            n_cells=target.n_obs,
            same_type_edges=self._same_type_edges,
            neighboring_well_pairs=self._neighboring_well_pairs,
            well_to_cells=self._well_to_cells,
            cell_types=self._cell_types,
            alpha=self.alpha,
            beta=self.beta,
            gamma=self.gamma,
            sigma=self.sigma_um,
            r_min=self.min_cell_dist_um,
            repulsion_coeff=self._repulsion_coeff,
        )
        grad = grad_flat.reshape(target.n_obs, 2)
        target.obs["optimization_uncertainty"] = np.linalg.norm(grad, axis=1)

        target.uns["optimization_result"] = {
            "success": self._result.success,
            "message": self._result.message,
            "n_iterations": self._result.nit,
            "final_loss": float(self._result.fun),
            "initial_loss": self.loss_history[0] if self.loss_history else None,
        }
        return target

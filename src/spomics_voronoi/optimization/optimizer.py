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
        delta: float = 5.0,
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
        self.delta = delta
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
        flat0 = self.initialize_positions(init_strategy)
        self.loss_history = []

        def _obj_with_history(flat):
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
                delta=self.delta,
            )
            self.loss_history.append(val)
            return val, grad

        self._result = minimize(
            _obj_with_history,
            flat0,
            method=self.method,
            jac=True,
            bounds=self._bounds,
            options={"maxiter": self.max_iter, "ftol": 1e-10, "gtol": 1e-6},
        )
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
            delta=self.delta,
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

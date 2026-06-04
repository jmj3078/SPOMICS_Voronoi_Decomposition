from __future__ import annotations

import numpy as np


class CellTypeLibrary:
    """Generates Poisson-based RNA expression profiles for each cell type.

    Each cell type owns a non-overlapping block of marker genes with a high
    Poisson rate; all other genes use a low background rate.
    """

    def __init__(
        self,
        n_cell_types: int,
        n_genes: int,
        lambda_high: float = 20.0,
        lambda_low: float = 1.0,
        random_state: int | None = None,
    ) -> None:
        self.n_cell_types = n_cell_types
        self.n_genes = n_genes
        self.lambda_high = lambda_high
        self.lambda_low = lambda_low
        self.rng = np.random.default_rng(random_state)
        self.lambdas = self._build_lambda_matrix()

    def _build_lambda_matrix(self) -> np.ndarray:
        lambdas = np.full((self.n_cell_types, self.n_genes), self.lambda_low, dtype=float)
        genes_per_type = self.n_genes // self.n_cell_types
        for t in range(self.n_cell_types):
            start = t * genes_per_type
            end = start + genes_per_type if t < self.n_cell_types - 1 else self.n_genes
            lambdas[t, start:end] = self.lambda_high
        return lambdas

    def sample_expression(self, cell_type_id: int, n_cells: int = 1) -> np.ndarray:
        return self.rng.poisson(self.lambdas[cell_type_id], size=(n_cells, self.n_genes)).astype(
            np.float32
        )

    def get_marker_genes(self, cell_type_id: int) -> list[int]:
        return list(np.where(self.lambdas[cell_type_id] == self.lambda_high)[0])

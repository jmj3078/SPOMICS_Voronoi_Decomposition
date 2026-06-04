from __future__ import annotations

import numpy as np
import networkx as nx
import anndata
from sklearn.neighbors import NearestNeighbors

from .edge_weights import expression_similarity_matrix, compute_edge_weight


class SpatialMolecularGraph:
    """Builds a kNN graph where edge weights encode molecular + cell-type similarity.

    Same-type edges are positive (attractive); different-type edges are negative
    (repulsive).  The graph is the input to the Voronoi seed optimizer.
    """

    def __init__(
        self,
        adata: anndata.AnnData,
        k_neighbors: int = 10,
        same_type_weight: float = 1.0,
        diff_type_penalty: float = -0.5,
        expression_metric: str = "cosine",
        expression_weight_scale: float = 1.0,
    ) -> None:
        self.adata = adata
        self.k_neighbors = k_neighbors
        self.same_type_weight = same_type_weight
        self.diff_type_penalty = diff_type_penalty
        self.expression_metric = expression_metric
        self.expression_weight_scale = expression_weight_scale
        self._graph: nx.Graph | None = None

    def build(self) -> nx.Graph:
        X = np.array(self.adata.X, dtype=np.float32)
        cell_types = self.adata.obs["cell_type"].cat.codes.values

        sim_matrix = expression_similarity_matrix(X, self.expression_metric)

        k = min(self.k_neighbors, len(self.adata) - 1)
        nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine", algorithm="brute")
        nn.fit(X)
        distances, indices = nn.kneighbors(X)

        G = nx.Graph()
        for i in range(len(self.adata)):
            G.add_node(
                i,
                cell_id=self.adata.obs_names[i],
                cell_type=int(cell_types[i]),
                well_idx=int(self.adata.obs["well_idx"].iloc[i]),
                domain_id=int(self.adata.obs["domain_id"].iloc[i]),
            )

        for i in range(len(self.adata)):
            for j in indices[i, 1:]:
                j = int(j)
                if G.has_edge(i, j):
                    continue
                sim = float(sim_matrix[i, j])
                w = compute_edge_weight(
                    sim,
                    int(cell_types[i]),
                    int(cell_types[j]),
                    self.same_type_weight,
                    self.diff_type_penalty,
                    self.expression_weight_scale,
                )
                same = bool(cell_types[i] == cell_types[j])
                G.add_edge(i, j, weight=w, expression_sim=sim, same_type=same)

        self._graph = G
        return G

    @property
    def graph(self) -> nx.Graph:
        if self._graph is None:
            self.build()
        return self._graph

    def get_same_type_edges(self) -> list[tuple[int, int, float]]:
        return [
            (u, v, d["weight"])
            for u, v, d in self.graph.edges(data=True)
            if d["same_type"]
        ]

    def get_diff_type_edges(self) -> list[tuple[int, int, float]]:
        return [
            (u, v, d["weight"])
            for u, v, d in self.graph.edges(data=True)
            if not d["same_type"]
        ]

    def get_adjacency_matrix(self):
        import scipy.sparse
        return nx.to_scipy_sparse_array(self.graph, weight="weight", format="csr")

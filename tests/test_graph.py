import numpy as np
import pytest

from spomics_voronoi.graph import SpatialMolecularGraph


def test_graph_node_count(small_adata, small_graph):
    assert len(small_graph.graph.nodes) == small_adata.n_obs


def test_same_type_edges_positive(small_graph):
    for u, v, w in small_graph.get_same_type_edges():
        assert w > 0, f"Same-type edge ({u},{v}) has non-positive weight {w}"


def test_diff_type_edges_negative(small_graph):
    for u, v, w in small_graph.get_diff_type_edges():
        assert w < 0, f"Diff-type edge ({u},{v}) has non-negative weight {w}"


def test_graph_has_edges(small_graph):
    assert len(small_graph.graph.edges) > 0


def test_adjacency_matrix_shape(small_adata, small_graph):
    A = small_graph.get_adjacency_matrix()
    n = small_adata.n_obs
    assert A.shape == (n, n)


def test_expression_similarity_cosine():
    from spomics_voronoi.graph.edge_weights import expression_similarity_matrix
    import numpy as np
    X = np.eye(5, dtype=np.float32)
    S = expression_similarity_matrix(X, "cosine")
    np.testing.assert_allclose(np.diag(S), 1.0, atol=1e-5)
    assert S[0, 1] == pytest.approx(0.0, abs=1e-5)

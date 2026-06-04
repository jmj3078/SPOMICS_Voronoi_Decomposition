from __future__ import annotations

import numpy as np
from sklearn.preprocessing import normalize


def expression_similarity_matrix(X: np.ndarray, metric: str = "cosine") -> np.ndarray:
    """Return (n_cells, n_cells) pairwise similarity matrix."""
    if metric == "cosine":
        X_norm = normalize(X, norm="l2")
        return X_norm @ X_norm.T
    elif metric == "pearson":
        X_c = X - X.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(X_c, axis=1, keepdims=True) + 1e-12
        X_cn = X_c / norms
        return X_cn @ X_cn.T
    elif metric == "euclidean_neg":
        from sklearn.metrics import pairwise_distances
        D = pairwise_distances(X, metric="euclidean")
        return -D / (D.max() + 1e-12)
    else:
        raise ValueError(f"Unknown metric: {metric}")


def compute_edge_weight(
    sim_ij: float,
    type_i: int,
    type_j: int,
    same_type_weight: float = 1.0,
    diff_type_penalty: float = -0.5,
    expression_weight_scale: float = 1.0,
) -> float:
    """Signed edge weight: positive for same-type, negative for different-type."""
    sign = same_type_weight if type_i == type_j else diff_type_penalty
    return float(expression_weight_scale * abs(sim_ij) * sign)

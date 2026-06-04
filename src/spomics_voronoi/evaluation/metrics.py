from __future__ import annotations

import numpy as np
import pandas as pd
import anndata
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def position_rmse(
    true_positions: np.ndarray,
    predicted_positions: np.ndarray,
) -> float:
    """Root mean squared Euclidean distance between true and predicted positions."""
    diffs = true_positions - predicted_positions
    return float(np.sqrt((diffs ** 2).sum(axis=1).mean()))


def per_well_rmse(
    true_positions: np.ndarray,
    predicted_positions: np.ndarray,
    well_labels: np.ndarray,
) -> pd.Series:
    """RMSE broken down by well index."""
    records = {}
    for w in np.unique(well_labels):
        mask = well_labels == w
        records[int(w)] = position_rmse(true_positions[mask], predicted_positions[mask])
    return pd.Series(records, name="rmse_per_well")


def cell_type_cluster_purity(
    positions: np.ndarray,
    cell_types: np.ndarray,
    k: int = 5,
) -> float:
    """Mean fraction of k spatial nearest neighbours sharing the same cell type."""
    k = min(k, len(positions) - 1)
    nn = NearestNeighbors(n_neighbors=k + 1, algorithm="ball_tree")
    nn.fit(positions)
    _, indices = nn.kneighbors(positions)

    purities = []
    for i, nbrs in enumerate(indices):
        nbrs = nbrs[1:]  # exclude self
        same = np.sum(cell_types[nbrs] == cell_types[i])
        purities.append(same / k)
    return float(np.mean(purities))


def spatial_ari(
    positions: np.ndarray,
    cell_types: np.ndarray,
    n_clusters: int | None = None,
    random_state: int = 42,
) -> float:
    """ARI between spatial k-means clusters and true cell type labels."""
    k = n_clusters if n_clusters is not None else len(np.unique(cell_types))
    km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    spatial_labels = km.fit_predict(positions)
    return float(adjusted_rand_score(cell_types, spatial_labels))


def spatial_nmi(
    positions: np.ndarray,
    cell_types: np.ndarray,
    n_clusters: int | None = None,
    random_state: int = 42,
) -> float:
    """NMI between spatial k-means clusters and true cell type labels."""
    k = n_clusters if n_clusters is not None else len(np.unique(cell_types))
    km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    spatial_labels = km.fit_predict(positions)
    return float(normalized_mutual_info_score(cell_types, spatial_labels))


def summary_metrics(
    adata: anndata.AnnData,
    position_key_pred: str = "X_optimized",
    position_key_true: str = "X_true",
    position_key_baseline: str = "X_initial",
    k_purity: int = 5,
) -> dict:
    """Compute all scalar metrics comparing predicted vs ground truth positions."""
    true_pos = adata.obsm[position_key_true]
    pred_pos = adata.obsm[position_key_pred]
    cell_types = adata.obs["cell_type"].cat.codes.values
    well_labels = adata.obs["well_idx"].values

    result = {
        "rmse_optimized": position_rmse(true_pos, pred_pos),
        "rmse_well_center": position_rmse(true_pos, adata.obsm["X_well_center"]),
        "purity_optimized": cell_type_cluster_purity(pred_pos, cell_types, k=k_purity),
        "purity_true": cell_type_cluster_purity(true_pos, cell_types, k=k_purity),
        "ari_optimized": spatial_ari(pred_pos, cell_types),
        "ari_true": spatial_ari(true_pos, cell_types),
        "nmi_optimized": spatial_nmi(pred_pos, cell_types),
        "nmi_true": spatial_nmi(true_pos, cell_types),
    }

    if position_key_baseline in adata.obsm:
        baseline_pos = adata.obsm[position_key_baseline]
        result["rmse_initial"] = position_rmse(true_pos, baseline_pos)
        result["purity_initial"] = cell_type_cluster_purity(baseline_pos, cell_types, k=k_purity)
        result["ari_initial"] = spatial_ari(baseline_pos, cell_types)

    return result

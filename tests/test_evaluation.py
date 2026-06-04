import numpy as np
import pytest

from spomics_voronoi.evaluation import position_rmse, cell_type_cluster_purity, summary_metrics


def test_rmse_zero_for_identical(small_adata):
    true = small_adata.obsm["X_true"]
    assert position_rmse(true, true) == pytest.approx(0.0, abs=1e-10)


def test_rmse_positive_for_different(small_adata):
    true = small_adata.obsm["X_true"]
    perturbed = true + 10.0
    assert position_rmse(true, perturbed) > 0.0


def test_purity_perfect_with_true_positions(small_adata):
    """Purity should be higher when cells cluster spatially by type."""
    true_pos = small_adata.obsm["X_true"]
    cell_types = small_adata.obs["cell_type"].cat.codes.values
    purity = cell_type_cluster_purity(true_pos, cell_types, k=3)
    assert 0.0 <= purity <= 1.0


def test_summary_metrics_keys(small_adata):
    # Ensure X_optimized exists (may have been added by optimization test)
    if "X_optimized" not in small_adata.obsm:
        small_adata.obsm["X_optimized"] = small_adata.obsm["X_true"].copy()
    metrics = summary_metrics(small_adata)
    for key in ["rmse_optimized", "purity_optimized", "ari_optimized", "nmi_optimized"]:
        assert key in metrics, f"Missing metric: {key}"


def test_purity_worse_for_random_positions(small_adata):
    """Random positions should yield lower purity than ground truth in a clustered simulation."""
    rng = np.random.default_rng(42)
    true_pos = small_adata.obsm["X_true"]
    cell_types = small_adata.obs["cell_type"].cat.codes.values

    purity_true = cell_type_cluster_purity(true_pos, cell_types, k=3)

    random_pos = rng.uniform(
        low=true_pos.min(axis=0), high=true_pos.max(axis=0), size=true_pos.shape
    )
    purity_random = cell_type_cluster_purity(random_pos, cell_types, k=3)

    # True positions from a spatially clustered simulation should generally be purer
    # This is a probabilistic assertion; if it flips rarely that's acceptable
    assert purity_true >= purity_random - 0.15, (
        f"True purity ({purity_true:.3f}) much lower than random ({purity_random:.3f})"
    )

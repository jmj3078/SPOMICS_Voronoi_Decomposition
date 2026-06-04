from pathlib import Path

ROOT = Path(__file__).parent.parent.parent

SIMULATION = {
    "grid_shape": (10, 10),
    "well_size_um": 100.0,
    "n_cell_types": 4,
    "n_genes": 50,
    "cells_per_well_range": (1, 5),
    "n_spatial_domains": 4,
    "random_state": 42,
}

OPTIMIZATION = {
    "method": "L-BFGS-B",
    "max_iter": 500,
    "alpha_clustering": 1.0,
    "beta_boundary": 0.5,
    "gamma_separation": 0.5,
    "neighbor_radius_um": 150.0,
    "expression_similarity": "cosine",
}

GRAPH = {
    "k_neighbors": 10,
    "same_type_weight": 1.0,
    "diff_type_penalty": -0.5,
    "expression_weight_scale": 1.0,
}

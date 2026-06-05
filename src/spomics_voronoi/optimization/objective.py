"""Three-term differentiable objective for Voronoi seed optimization.

All functions accept positions as (n_cells, 2) arrays and return (loss, gradient)
tuples where gradient has the same shape as positions.

total_objective is the scipy.optimize.minimize compatible entry point: it accepts
a flat vector [x0, y0, x1, y1, ...] and returns (scalar_loss, flat_gradient).
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Term 1: Spatial Clustering Coherence
# ---------------------------------------------------------------------------

def clustering_loss(
    positions: np.ndarray,
    edge_list: list[tuple[int, int, float]],
) -> tuple[float, np.ndarray]:
    """Penalize squared distance between same-type kNN neighbours.

    L_cluster = Σ_{(i,j,w) in E_same} w * ||p_i - p_j||²
    """
    n = len(positions)
    grad = np.zeros_like(positions)
    loss = 0.0

    for i, j, w in edge_list:
        diff = positions[i] - positions[j]
        d2 = float(np.dot(diff, diff))
        loss += w * d2
        g = 2.0 * w * diff
        grad[i] += g
        grad[j] -= g

    return loss, grad


# ---------------------------------------------------------------------------
# Term 2: Cross-well Boundary Continuity
# ---------------------------------------------------------------------------

def boundary_loss(
    positions: np.ndarray,
    neighboring_well_pairs: list[tuple[int, int, float, int]],
    well_to_cells: dict[int, list[int]],
    cell_types: np.ndarray,
    eps: float = 1e-6,
) -> tuple[float, np.ndarray]:
    """Penalize same-type cells in adjacent wells that are far apart at the boundary.

    For each adjacent well pair (u, v) sharing an edge at coordinate `edge_coord`
    along `axis` (0=x, 1=y), for each same-type cell pair (i∈u, j∈v):

        contribution = ||p_i - p_j||² / (dist_i_to_edge + dist_j_to_edge + eps)

    The denominator up-weights pairs closest to the shared boundary.
    """
    grad = np.zeros_like(positions)
    loss = 0.0

    for well_u, well_v, edge_coord, axis in neighboring_well_pairs:
        cells_u = well_to_cells.get(well_u, [])
        cells_v = well_to_cells.get(well_v, [])
        if not cells_u or not cells_v:
            continue

        for i in cells_u:
            for j in cells_v:
                if cell_types[i] != cell_types[j]:
                    continue
                diff = positions[i] - positions[j]
                d2 = float(np.dot(diff, diff))

                dist_i = abs(positions[i, axis] - edge_coord)
                dist_j = abs(positions[j, axis] - edge_coord)
                denom = dist_i + dist_j + eps

                contrib = d2 / denom
                loss += contrib

                # Gradient w.r.t. d2 term
                g_d2 = 2.0 * diff / denom
                grad[i] += g_d2
                grad[j] -= g_d2

                # Gradient w.r.t. denom (via quotient rule)
                g_denom = -d2 / (denom ** 2)
                sign_i = 1.0 if positions[i, axis] >= edge_coord else -1.0
                sign_j = 1.0 if positions[j, axis] >= edge_coord else -1.0
                grad[i, axis] += g_denom * sign_i
                grad[j, axis] += g_denom * sign_j

    return loss, grad


# ---------------------------------------------------------------------------
# Term 3: Within-well Separation
# ---------------------------------------------------------------------------

def separation_loss(
    positions: np.ndarray,
    well_to_cells: dict[int, list[int]],
    cell_types: np.ndarray,
    sigma: float = 25.0,
) -> tuple[float, np.ndarray]:
    """Push different-type cells within the same well apart.

    L_sep = -Σ_{well w} Σ_{i,j∈w, type_i≠type_j} exp(-||p_i-p_j||² / σ²)

    Minimizing this pushes different-type pairs away from each other.
    """
    grad = np.zeros_like(positions)
    loss = 0.0
    sigma2 = sigma ** 2

    for cells in well_to_cells.values():
        n_w = len(cells)
        if n_w < 2:
            continue
        for a in range(n_w):
            for b in range(a + 1, n_w):
                i, j = cells[a], cells[b]
                if cell_types[i] == cell_types[j]:
                    continue
                diff = positions[i] - positions[j]
                d2 = float(np.dot(diff, diff))
                exp_val = np.exp(-d2 / sigma2)
                loss -= exp_val  # negative: minimizing pushes cells apart

                g = (2.0 / sigma2) * exp_val * diff
                grad[i] -= g
                grad[j] += g

    return loss, grad


# ---------------------------------------------------------------------------
# Term 4: Within-well hinge repulsion (directly parameterized by r_min)
# ---------------------------------------------------------------------------

def well_repulsion_loss(
    positions: np.ndarray,
    well_to_cells: dict[int, list[int]],
    r_min: float,
    coeff: float,
) -> tuple[float, np.ndarray]:
    """Hinge-based repulsion enforcing a minimum separation between same-well cells.

    L_repul = coeff · Σ_{well w} Σ_{i<j ∈ w} max(0, r_min − d_ij)²

    Only pairs closer than r_min incur a penalty.  The gradient is:
        ∂L/∂p_i = −2·coeff·(r_min − d) · (p_i − p_j) / d   when d < r_min

    coeff should be set relative to the clustering force so that equilibrium
    sits near r_min (see VoronoiSeedOptimizer._repulsion_coeff).
    """
    grad = np.zeros_like(positions)
    loss = 0.0

    for cells in well_to_cells.values():
        n_w = len(cells)
        if n_w < 2:
            continue
        for a in range(n_w):
            for b in range(a + 1, n_w):
                i, j = cells[a], cells[b]
                diff = positions[i] - positions[j]
                d = float(np.sqrt(np.dot(diff, diff)))
                if d >= r_min:
                    continue
                violation = r_min - d
                loss += coeff * violation ** 2
                # gradient: chain rule through max(0,·)²
                d_safe = max(d, 1e-8)
                g = -2.0 * coeff * violation * diff / d_safe
                grad[i] += g
                grad[j] -= g

    return loss, grad


# ---------------------------------------------------------------------------
# Total objective (scipy-compatible)
# ---------------------------------------------------------------------------

def total_objective(
    flat_positions: np.ndarray,
    n_cells: int,
    same_type_edges: list[tuple[int, int, float]],
    neighboring_well_pairs: list[tuple[int, int, float, int]],
    well_to_cells: dict[int, list[int]],
    cell_types: np.ndarray,
    alpha: float,
    beta: float,
    gamma: float,
    sigma: float,
    r_min: float = 0.0,
    repulsion_coeff: float = 0.0,
) -> tuple[float, np.ndarray]:
    """Combined loss + gradient, compatible with scipy.optimize.minimize(jac=True).

    Args:
        flat_positions:   1-D array [x0, y0, x1, y1, ...] length 2*n_cells.
        r_min:            Minimum desired separation between cells in the same
                          well (μm).  0 disables the repulsion term.
        repulsion_coeff:  Auto-computed coefficient (see VoronoiSeedOptimizer).

    Returns:
        (scalar_loss, flat_gradient)
    """
    positions = flat_positions.reshape(n_cells, 2)

    total_loss = 0.0
    total_grad = np.zeros_like(positions)

    if alpha != 0.0 and same_type_edges:
        l, g = clustering_loss(positions, same_type_edges)
        total_loss += alpha * l
        total_grad += alpha * g

    if beta != 0.0 and neighboring_well_pairs:
        l, g = boundary_loss(positions, neighboring_well_pairs, well_to_cells, cell_types)
        total_loss += beta * l
        total_grad += beta * g

    if gamma != 0.0:
        l, g = separation_loss(positions, well_to_cells, cell_types, sigma)
        total_loss += gamma * l
        total_grad += gamma * g

    if r_min > 0.0 and repulsion_coeff > 0.0:
        l, g = well_repulsion_loss(positions, well_to_cells, r_min, repulsion_coeff)
        total_loss += l
        total_grad += g

    return float(total_loss), total_grad.ravel()

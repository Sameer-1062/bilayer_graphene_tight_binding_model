from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import cupy as cp
from blg.physics import H_batch
from dataclasses import dataclass

@dataclass
class GridState:
    conv_flag: cp.ndarray  # shape (n,), dtype=cp.bool_ (True = needs processing)
    area: cp.ndarray       # shape (n,), dtype=cp.float64
    coords: cp.ndarray     # shape (n, 2), dtype=cp.float64 
    eigvals: cp.ndarray    # shape (n, 4), dtype=cp.float64
    eigvecs: cp.ndarray    # shape (n, 4, 4), dtype=cp.complex128


def single_point_grid(x: float = 0.0, y: float = 0.0, needs_processing: bool = True) -> GridState:
    """Build a valid one-point grid for exercising angular_refine edge cases."""
    return GridState(
        conv_flag=cp.array([needs_processing], dtype=cp.bool_),
        area=cp.array([1.0], dtype=cp.float64),
        coords=cp.array([[x, y]], dtype=cp.float64),
        eigvals=cp.full((1, 4), cp.nan, dtype=cp.float64),
        eigvecs=cp.full((1, 4, 4), cp.nan, dtype=cp.complex128),
    )

## Hexagonal ring
def hex(N : np.int64, spacing : np.float64) -> GridState:
    """
    Constructs a hexagonal lattice with N dimer sites and spacing between sites in an ordered manner. 
    The lattice is constructed in an anti-clockwise manner starting from the bottom right corner.
    """
    N_plus_1 = N + 1
    N_minus_1 = N - 1
    X_term = np.sqrt(3) * N_plus_1 * spacing / 2
    Y_term = N_plus_1 * spacing / 2
    Y_term_2 = N_minus_1 * spacing / 2
    
    hexagon = cp.array([[X_term, -Y_term]], dtype=cp.float64)

    # ------------------------------------------------------------
    # Define Coordinate Vectors
    x_coords_1 = cp.empty(N, dtype=cp.float64)
    x_coords_1[:] =  cp.sqrt(3) * N_plus_1 * spacing / 2

    x_coords_2 = cp.linspace(spacing * cp.sqrt(3)/2, cp.sqrt(3) * N_plus_1 * spacing / 2 - spacing * cp.sqrt(3)/2, N )
    y_coords_1 = cp.linspace(-Y_term_2, Y_term_2, N)
    y_coords_2 = - x_coords_2/cp.sqrt(3) + N_plus_1 * spacing

    # ------------------------------------------------------------
    # Define points (stacking into (n, 2) shape)
    hexagon = cp.vstack([hexagon, cp.column_stack([x_coords_1, y_coords_1])])
    hexagon = cp.vstack([hexagon, cp.array([[X_term, Y_term]] )])
    hexagon = cp.vstack([hexagon, cp.column_stack([x_coords_2, y_coords_2])[::-1]])
    hexagon = cp.vstack([hexagon, cp.array([[0, N_plus_1 * spacing]] )]) 
    hexagon = cp.vstack([hexagon, cp.column_stack([-x_coords_2, y_coords_2])])
    hexagon = cp.vstack([hexagon, cp.array([[-X_term, Y_term]], dtype=cp.float32)])
    hexagon = cp.vstack([hexagon, cp.column_stack([-x_coords_1, y_coords_1])[::-1]])
    hexagon = cp.vstack([hexagon, cp.array([[-X_term, -Y_term]], dtype=cp.float32)]) 
    hexagon = cp.vstack([hexagon, cp.column_stack([-x_coords_2, -y_coords_2])[::-1]])
    hexagon = cp.vstack([hexagon, cp.array([[0, -N_plus_1 * spacing]], dtype=cp.float32)]) 
    hexagon = cp.vstack([hexagon, cp.column_stack([x_coords_2, -y_coords_2])])

    n_points = len(hexagon)

    # ------------------------------------------------------------
    # NEW CODE: Pack directly into the memory-efficient GridState
    
    # 1. Convergence flag (Old: grid[:, 0, 0]) -> True means "needs processing" (binary 1)
    conv_flag = cp.ones(n_points, dtype=cp.bool_)
    
    # 2. Depth/Area tracking (Old: grid[:, 1, 0])
    area = cp.ones(n_points, dtype=cp.float64)
    
    # 3. Initialize Eigen-arrays with NaNs (since this function doesn't compute them yet)
    eigvals = cp.full((n_points, 4), cp.nan, dtype=cp.float64)
    eigvecs = cp.full((n_points, 4, 4), cp.nan, dtype=cp.complex128)

    return GridState(
        conv_flag=conv_flag,
        area=area,
        coords=hexagon,  # Directly pass the (N, 2) float64 array
        eigvals=eigvals,
        eigvecs=eigvecs
    )



    # Angular refinement


import cupy as cp

def angular_refine(grid: GridState, V, threshold):
    n = grid.conv_flag.shape[0]
    if n == 1:
        return grid, cp.zeros(1, dtype=cp.bool_)

    eps = 1e-12
     
    # 1. IDENTIFY EDGES (True = not converged, False = converged)
    conv_flag = grid.conv_flag
    rolled_conv_flag = cp.roll(conv_flag, shift=1, axis=0)
 
    both_converged = (~conv_flag) & (~rolled_conv_flag)
    needs_processing = ~both_converged
    idx_process = cp.nonzero(needs_processing)[0]
 
# --- 2. INTERPOLATE ---
    rolled_coords = cp.roll(grid.coords, shift=1, axis=0)
    midpoint_coords_all = 0.5 * (grid.coords + rolled_coords)
 
    rolled_eigvals = cp.roll(grid.eigvals, shift=1, axis=0)
    average_eigvals_all = 0.5 * (grid.eigvals + rolled_eigvals)
    
    # NEW: Interpolate the projector matrices instead of absolute eigenvectors
    P_all = calc_projector(grid.eigvecs)
    rolled_P = cp.roll(P_all, shift=1, axis=0)
    average_P_all = 0.5 * (P_all + rolled_P)
 
    # --- 3. DIAGONALIZE ---
    midpoint_coords_proc = midpoint_coords_all[idx_process]
    eigvals_2_proc, eigvecs_2_proc = cp.linalg.eigh(H_batch(midpoint_coords_proc, V))
 
    # --- 4. CALCULATE ERROR ---
    avg_eigval_proc = average_eigvals_all[idx_process]
    
    # Eigenvalue relative error remains the same
    diff_e = cp.abs(
        2 * (avg_eigval_proc - eigvals_2_proc)
        / (cp.abs(avg_eigval_proc) + cp.abs(eigvals_2_proc) + eps)
    )
    tot_diff_e = cp.max(diff_e, axis=1)
 
    # NEW: Projector absolute error
    P_2_proc = calc_projector(eigvecs_2_proc)
    avg_P_proc = average_P_all[idx_process]
    
    # Because projector elements are bounded [0, 1], absolute difference is perfect
    diff_P = cp.abs(avg_P_proc - P_2_proc)
    tot_diff_vec = cp.max(diff_P, axis=(1, 2))
 
    err_proc = cp.maximum(tot_diff_e, tot_diff_vec)
 
    # 5. UPDATE CONVERGENCE FLAGS
    insert_mask = needs_processing.copy()
 
    edge_converged_full = cp.ones(n, dtype=cp.bool_)
    edge_converged_full[idx_process] = (err_proc <= threshold)
 
    edge_left = edge_converged_full
    edge_right = cp.roll(edge_converged_full, -1)
    
    # Old points need refinement if either adjacent edge failed
    new_conv_flag = ~(edge_left & edge_right)
 
    # 6. PREPARE INTERMEDIATE BUFFERS
    num_proc = len(idx_process)
    eigvals_new_full = cp.zeros((n, 4), dtype=cp.float64)
    eigvecs_new_full = cp.zeros((n, 4, 4), dtype=cp.complex128)
    if num_proc > 0:
        eigvals_new_full[idx_process] = eigvals_2_proc
        eigvecs_new_full[idx_process] = eigvecs_2_proc
 
    num_inserted = int(insert_mask.sum())
    new_n = n + num_inserted
 
    insert_mask_body = insert_mask.copy()
    insert_mask_body[0] = False
 
    prefix_inclusive = cp.cumsum(insert_mask_body.astype(cp.int64))
    old_point_new_index = cp.arange(n, dtype=cp.int64) + prefix_inclusive
 
    # 7. ALLOCATE NEW GRID (Fragmented chunks avoid OOM limits)
    new_grid = GridState(
        conv_flag = cp.zeros(new_n, dtype=cp.bool_),
        area      = cp.zeros(new_n, dtype=cp.float64), 
        coords    = cp.zeros((new_n, 2), dtype=cp.float64),
        eigvals   = cp.zeros((new_n, 4), dtype=cp.float64),
        eigvecs   = cp.zeros((new_n, 4, 4), dtype=cp.complex128)
    )
    
    # 8. SCATTER OLD POINTS
    new_grid.conv_flag[old_point_new_index] = new_conv_flag
    new_grid.area[old_point_new_index] = grid.area
    new_grid.coords[old_point_new_index] = grid.coords
    new_grid.eigvals[old_point_new_index] = grid.eigvals
    new_grid.eigvecs[old_point_new_index] = grid.eigvecs
 
    # 9. SCATTER BODY INSERTIONS
    body_idx = cp.nonzero(insert_mask_body)[0]
    if body_idx.size > 0:
        positions = old_point_new_index[body_idx] - 1
        new_grid.conv_flag[positions] = ~edge_converged_full[body_idx]
        new_grid.coords[positions] = midpoint_coords_all[body_idx]
        new_grid.eigvals[positions] = eigvals_new_full[body_idx]
        new_grid.eigvecs[positions] = eigvecs_new_full[body_idx]
 
    # 10. SCATTER WRAP INSERTION (Edge 0)
    if bool(insert_mask[0]):
        new_grid.conv_flag[new_n - 1] = ~edge_converged_full[0]
        new_grid.coords[new_n - 1] = midpoint_coords_all[0]
        new_grid.eigvals[new_n - 1] = eigvals_new_full[0]
        new_grid.eigvecs[new_n - 1] = eigvecs_new_full[0]
 
    return new_grid, insert_mask


def interp_error(avg_eigval, P_avg, true_eigval, P_true, eps=1e-12):
    # Eigenvalue error
    diff_e = cp.abs(
        2 * (avg_eigval - true_eigval)
        / (cp.abs(avg_eigval) + cp.abs(true_eigval) + eps)
    )
    tot_diff_e = cp.max(diff_e, axis=-1)

    # Projector error
    diff_P = cp.abs(P_avg - P_true)
    tot_diff_vec = cp.max(diff_P, axis=(-2, -1))

    return cp.maximum(tot_diff_e, tot_diff_vec)


def nearest_angle_indices(query_coords, ref_coords):
    q_ang = cp.arctan2(query_coords[:, 1], query_coords[:, 0])
    r_ang = cp.arctan2(ref_coords[:, 1], ref_coords[:, 0])

    order = cp.argsort(r_ang)
    r_sorted = r_ang[order]
    m = r_sorted.shape[0]

    pos = cp.searchsorted(r_sorted, q_ang)
    candidates = cp.stack([(pos - 1) % m, pos % m, (pos + 1) % m], axis=1)
    cand_angles = r_sorted[candidates]

    diff = cp.abs((cand_angles - q_ang[:, None] + cp.pi) % (2 * cp.pi) - cp.pi)
    best = cp.argmin(diff, axis=1)
    chosen_sorted_idx = candidates[cp.arange(len(q_ang)), best]

    return order[chosen_sorted_idx]


def ring_corner_distance(ring):
    if ring.coords.shape[0] == 1:
        return 0.0
    return float(cp.linalg.norm(ring.coords[0]).get())


def check_gap(ring_a, ring_b, ring_mid, ring_threshold):
    idx_b_from_a = nearest_angle_indices(ring_a.coords, ring_b.coords)
    idx_mid_from_a = nearest_angle_indices(ring_a.coords, ring_mid.coords)

    # NEW: Pre-calculate projectors for all three rings
    P_a = calc_projector(ring_a.eigvecs)
    P_b = calc_projector(ring_b.eigvecs)
    P_mid = calc_projector(ring_mid.eigvecs)

    # Check A -> B
    avg_eigval_a = 0.5 * (ring_a.eigvals + ring_b.eigvals[idx_b_from_a])
    P_avg_a = 0.5 * (P_a + P_b[idx_b_from_a])
    err_a = interp_error(
        avg_eigval_a, P_avg_a,
        ring_mid.eigvals[idx_mid_from_a], P_mid[idx_mid_from_a]
    )

    # Check B -> A
    idx_a_from_b = nearest_angle_indices(ring_b.coords, ring_a.coords)
    idx_mid_from_b = nearest_angle_indices(ring_b.coords, ring_mid.coords)

    avg_eigval_b = 0.5 * (ring_b.eigvals + ring_a.eigvals[idx_a_from_b])
    P_avg_b = 0.5 * (P_b + P_a[idx_a_from_b])
    err_b = interp_error(
        avg_eigval_b, P_avg_b,
        ring_mid.eigvals[idx_mid_from_b], P_mid[idx_mid_from_b]
    )

    max_err = float(cp.maximum(cp.max(err_a), cp.max(err_b)).get())
    return (max_err > ring_threshold), max_err


def calc_projector(eigvecs):
    """
    Calculates the projection matrix P = |psi><psi| for the 2 occupied bands.
    eigvecs shape: (n_points, 4, 4)
    """
    # Slice the lowest 2 energy bands (valance bands)
    occ = eigvecs[:, :, 0:2] 
    
    # Batch matrix multiplication to create the 4x4 projector for each point
    P = cp.einsum('nij,nkj->nik', occ, occ.conj())
    return P

def radial_refine(rings, V, angular_refine_func, angular_threshold, ring_threshold, gap_flags=None, min_dr=1e-5):
    def ensure_refined(ring):
        if cp.any(cp.isnan(ring.eigvals)):
            ring = angular_refine_func(ring, V, angular_threshold)
        return ring

    rings = [ensure_refined(r) for r in rings]

    if gap_flags is None:
        gap_flags = [True] * (len(rings) - 1)

    updated_rings = [rings[0]]
    updated_flags = []

    for gap_i in range(len(gap_flags)):
        ring_a = rings[gap_i]
        ring_b = rings[gap_i + 1]

        if not gap_flags[gap_i]:
            updated_rings.append(ring_b)
            updated_flags.append(False)
            continue

        spacing_a = ring_corner_distance(ring_a)
        spacing_b = ring_corner_distance(ring_b)
        
        # The new floor condition
        if (spacing_b - spacing_a) < min_dr:
            updated_rings.append(ring_b)
            updated_flags.append(False) # Force convergence
            continue

        mid_spacing = 0.5 * (spacing_a + spacing_b)

        mid_ring = ensure_refined(hex(0, mid_spacing))
        needs_more, max_err = check_gap(ring_a, ring_b, mid_ring, ring_threshold)

        updated_rings.append(mid_ring)
        updated_rings.append(ring_b)
        updated_flags.append(needs_more)
        updated_flags.append(needs_more)

    return updated_rings, updated_flags




def assign_integration_areas(rings):
    """
    Takes a list of GridState rings and fills the .area attribute of each point 
    with its correct Brillouin zone integration weight.
    """
    # 1. Ensure rings are sorted by their distance from the Gamma point
    # (radial_refine usually keeps them mostly in order, but sorting guarantees it)
    rings = sorted(rings, key=lambda r: ring_corner_distance(r))
    n_rings = len(rings)
    
    # Helper to compute the area of a hexagon given its corner distance (side length)
    def hex_area(L):
        return 1.5 * cp.sqrt(3) * (L ** 2)

    for i, ring in enumerate(rings):
        c = ring_corner_distance(ring)
        
        # 2. Determine inner and outer boundary distances for the ring
        if i == 0:
            # Gamma point (center)
            r_in = 0.0
            c_next = ring_corner_distance(rings[1]) if n_rings > 1 else 0.0
            r_out = c_next / 2.0
            
        elif i == n_rings - 1:
            # Outermost ring
            c_prev = ring_corner_distance(rings[i - 1])
            r_in = (c + c_prev) / 2.0
            r_out = c 
            
        else:
            # Intermediate rings
            c_prev = ring_corner_distance(rings[i - 1])
            c_next = ring_corner_distance(rings[i + 1])
            r_in = (c + c_prev) / 2.0
            r_out = (c + c_next) / 2.0
            
        # 3. Calculate total area occupied by this hexagonal ring
        A_ring = hex_area(r_out) - hex_area(r_in)
        
        # 4. Distribute area to individual points
        n_points = ring.coords.shape[0]
        
        if n_points == 1:
            # Gamma point: 1 point gets all the area
            ring.area[:] = A_ring
        else:
            # Calculate distance from each point (j-1) to point (j) using cp.roll
            # coords is shape (N, 2). roll(..., 1) shifts the last point to index 0.
            segments = cp.linalg.norm(ring.coords - cp.roll(ring.coords, 1, axis=0), axis=1)
            
            # Each point j owns half the segment behind it and half the segment ahead of it.
            # segments[j] is the distance from j-1 to j
            # roll(segments, -1)[j] is the distance from j to j+1
            point_weights = 0.5 * (segments + cp.roll(segments, -1))
            
            total_perimeter = cp.sum(segments)
            
            # Distribute A_ring proportionally to the point weights
            ring.area[:] = cp.array(A_ring * (point_weights / total_perimeter), dtype=cp.float64)
            
    return rings
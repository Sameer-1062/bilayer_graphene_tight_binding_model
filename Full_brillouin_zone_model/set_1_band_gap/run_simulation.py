from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cupy as cp
import numpy as np
from blg.physics import H_batch, k_max, chemical_potential, U, area_Bz
from blg.mesh import hex, angular_refine, single_point_grid, radial_refine, assign_integration_areas
import matplotlib.pyplot as plt
from blg.io_utils import check_path



def angular_resolution(grid, V, threshold, iter_limit = 100):
    """
    Takes in a grid containing coordinates and ouputs the angularly refined grid with eigenvalues and eigenvectors at each point.
    """
    grid.conv_flag[:] = True
    grid.eigvals, grid.eigvecs = cp.linalg.eigh(H_batch(grid.coords, V))

    grid, insert_mask = angular_refine(grid, V, threshold)
    iteration = 0 

    while insert_mask.any() == True and iteration < iter_limit:
        iteration += 1
        grid, insert_mask= angular_refine(grid, V, threshold)
        if iteration >= iter_limit:
            print(f"Warning: Maximum iteration limit of {iter_limit} reached. Some points may not have converged.")
            break
    return grid


def psi_and_energy(V ,thr1=5e-4, thr2=2.1e-2, min_dr=5e5):
    """
    Computes the wavefunctions and energies for a given potential V.
    """

    gamma_ring = single_point_grid(0.0, 0.0, needs_processing=False)
    outer_ring = hex(0, k_max)

    rings = [gamma_ring, outer_ring]  # unrefined, coords only
    rings, gap_flags = radial_refine(rings, V, angular_resolution, thr1, thr2)

    iteration = 0
    while any(gap_flags):
        iteration += 1
        rings, gap_flags = radial_refine(rings, V, angular_resolution, thr1, thr2, gap_flags, min_dr)
        if iteration >= 50:
            print(f"Warning: Maximum iteration limit of 100 reached for V={V}. Some points may not have converged.")
            break

    rings = assign_integration_areas(rings)
    return rings


def carrier_density(V, T, n_tot):
    """
    Computes the carrier density on each layer and fermi level for a given potential V, temperature T, displacement field D, and total carrier density n_tot.
    """

    # 1. Fetch raw device arrays from the GPU solver
    rings = psi_and_energy(V)

    E2_max = cp.max(cp.hstack([ring.eigvals[:, 1] for ring in rings]))
    E3_min = cp.min(cp.hstack([ring.eigvals[:, 2] for ring in rings]))


    # Find the fermi level
    E_F = chemical_potential(rings,T, n_tot)

    # 3. Compute Fermi-Dirac distributions directly on the GPU
    k_B = 8.617333262145e-5  # Boltzmann constant in eV/K


    #Initialize running totals
    density_electron1 = 0.0
    density_hole1 = 0.0
    density_total1 = 0.0
    density_electron2 = 0.0
    density_hole2 = 0.0
    density_total2 = 0.0

    k_B = 8.617333262145e-5  # Boltzmann constant in eV/K

    # Process everything ring by ring
    for ring in rings:
        # 1. Compute Fermi-Dirac for THIS ring
        if T == 0:
            f_E0 = cp.where(ring.eigvals[:, 0] < E_F, 1.0, 0.0)
            f_E1 = cp.where(ring.eigvals[:, 1] < E_F, 1.0, 0.0)
            f_E2 = cp.where(ring.eigvals[:, 2] < E_F, 1.0, 0.0)
            f_E3 = cp.where(ring.eigvals[:, 3] < E_F, 1.0, 0.0)
        else:
            f_E0 = 1.0 / (cp.exp(cp.clip((ring.eigvals[:, 0] - E_F) / (k_B * T), -80, 80)) + 1)
            f_E1 = 1.0 / (cp.exp(cp.clip((ring.eigvals[:, 1] - E_F) / (k_B * T), -80, 80)) + 1)
            f_E2 = 1.0 / (cp.exp(cp.clip((ring.eigvals[:, 2] - E_F) / (k_B * T), -80, 80)) + 1)
            f_E3 = 1.0 / (cp.exp(cp.clip((ring.eigvals[:, 3] - E_F) / (k_B * T), -80, 80)) + 1)

        # 2. Extract eigenvectors for THIS ring
        psi_A1 = ring.eigvecs[:, 0, :]
        psi_B1 = ring.eigvecs[:, 1, :]
        psi_A2 = ring.eigvecs[:, 2, :]
        psi_B2 = ring.eigvecs[:, 3, :]

        # 3. Compute probabilities (Notice the fixed slicing: [:, band_index])
        prob_electron1 = (cp.abs(psi_A1[:, 2])**2 + cp.abs(psi_B1[:, 2])**2) * f_E2 + \
                         (cp.abs(psi_A1[:, 3])**2 + cp.abs(psi_B1[:, 3])**2) * f_E3

        prob_hole1 = (cp.abs(psi_A1[:, 0])**2 + cp.abs(psi_B1[:, 0])**2) * (1.0 - f_E0) + \
                     (cp.abs(psi_A1[:, 1])**2 + cp.abs(psi_B1[:, 1])**2) * (1.0 - f_E1)
                     
        prob_total1 = prob_electron1 + \
                      (cp.abs(psi_A1[:, 1])**2 + cp.abs(psi_B1[:, 1])**2) * f_E1 + \
                      (cp.abs(psi_A1[:, 0])**2 + cp.abs(psi_B1[:, 0])**2) * f_E0

        prob_electron2 = (cp.abs(psi_A2[:, 2])**2 + cp.abs(psi_B2[:, 2])**2) * f_E2 + \
                         (cp.abs(psi_A2[:, 3])**2 + cp.abs(psi_B2[:, 3])**2) * f_E3

        prob_hole2 = (cp.abs(psi_A2[:, 0])**2 + cp.abs(psi_B2[:, 0])**2) * (1.0 - f_E0) + \
                     (cp.abs(psi_A2[:, 1])**2 + cp.abs(psi_B2[:, 1])**2) * (1.0 - f_E1)
                     
        prob_total2 = prob_electron2 + \
                      (cp.abs(psi_A2[:, 1])**2 + cp.abs(psi_B2[:, 1])**2) * f_E1 + \
                      (cp.abs(psi_A2[:, 0])**2 + cp.abs(psi_B2[:, 0])**2) * f_E0

        # 4. Integrate THIS ring and add to the running total
        # Note: Replace `ring.areas` with whatever your assign_integration_areas function generates
        integration_factor = ring.area * 2 / (2 * np.pi)**2  # Factor of 2 for spin degeneracy
        
        density_electron1 += float(cp.sum(prob_electron1 * integration_factor))
        density_hole1 += float(cp.sum(prob_hole1 * integration_factor))
        density_total1 += float(cp.sum(prob_total1 * integration_factor))
        density_electron2 += float(cp.sum(prob_electron2 * integration_factor))
        density_hole2 += float(cp.sum(prob_hole2 * integration_factor))
        density_total2 += float(cp.sum(prob_total2 * integration_factor))



    # Return standard Python float scalars back to the CPU worker thread
    return density_electron1, density_hole1, density_total1, density_electron2, density_hole2, density_total2, E2_max, E3_min


def fermi_level(D, n_tot, T):
    # 1. Initial unscreened potential difference
    U_1 = U(0, 0, D, n_tot)

    alpha = 0.5
    alpha_max = 1.0
    err = 1.0

    # Initial evaluation from solver
    d_e1, d_h1, dt1, d_e2, d_h2, dt2, E2_max, E3_min = carrier_density(U_1, T, n_tot)

    for iteration in range(100):
        # Compute potential from current layer total densities
        U_1 = U(dt1, dt2, D, n_tot)
        
        # Get NEW densities and Fermi level from the solver
        d_e1_new, d_h1_new, dt1_new, d_e2_new, d_h2_new, dt2_new, E2_max_new, E3_min_new = carrier_density(U_1, T, n_tot)

        # Calculate true error between OLD densities (dt1, dt2) and NEW densities (dt1_new, dt2_new)
        new_err = max(
            abs((dt1_new - dt1) / (abs(dt1_new) + 1e-20)),
            abs((dt2_new - dt2) / (abs(dt2_new) + 1e-20))
        )

        # Adaptive mixing controller
        if iteration > 0:
            if new_err < err:
                alpha = min(alpha * 1.05, alpha_max)
            else:
                alpha = alpha * 0.5
                if alpha < 1e-6:
                    print(f"WARNING: alpha too small, stalled at iteration: {iteration} with error: {new_err:.2e} and U = {U_1:.2e} V")
                    break

        # Apply linear mixing between old and new densities
        dt1 = alpha * dt1_new + (1 - alpha) * dt1
        dt2 = alpha * dt2_new + (1 - alpha) * dt2
        
        err = new_err
        E2_max = E2_max_new
        E3_min = E3_min_new


        # Check convergence
        if err < 1e-6:
            break

        if iteration == 99: 
            print(f"Not converged for D: {D}, n_tot: {n_tot}, error:{err}, last U: {U_1}")

    return E2_max, E3_min



check_path("data/results")  # Ensure the directory exists and is writable

D_vals = np.arange(0.0, 3.1e9, 0.1e9)

E2_max_vals = []
E3_min_vals = []


for D in D_vals:
    E2_max, E3_min = fermi_level(D, 0.0, 293)
    print(f"Calculating for D: {D:.2e}, E2_max: {E2_max:.2e}, E3_min: {E3_min:.2e}")

    # Safely convert CuPy/scalar results to standard python floats
    E2_max_vals.append(E2_max.item() if hasattr(E2_max, 'item') else float(E2_max))
    E3_min_vals.append(E3_min.item() if hasattr(E3_min, 'item') else float(E3_min))


# Save everything into a single compressed archive file
np.savez_compressed(
    "data/generated/Full_brillouin_zone_model/band_gap_vs_D.npz",
    D_vals=D_vals,
    E2_max_vals=E2_max_vals,
    E3_min_vals=E3_min_vals
)


print("Results successfully saved to data/generated/Full_brillouin_zone_model/band_gap_vs_D.npz")
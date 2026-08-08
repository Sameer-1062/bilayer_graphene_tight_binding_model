import numpy as np
import cupy as cp
from scipy.optimize import root_scalar

# Constants
e = 1.6e-19  # Charge of an electron in Coulombs
epsilon_0 = 8.85e-12  # Permittivity of free space in F/m
a = 0.246e-9  # Lattice constant of graphene in m
gamma_0 = 3.16  # In-plane hopping parameter in eV
gamma_1 = 0.381  # direct hopping paramter between dimer sites in eV
gamma_3 = 0.38  # direct hopping parameter between non-dimer sites in eV (0.38)
gamma_4 = 0.14  # direct hopping parameter between dimer and non-dimer sites in eV (0.14)
delta = 0.022 # On-site energy difference between dimer and non-dimer sites in eV (0.022)
h_bar = 6.582119569e-16  # Reduced Planck's constant in eV*s
c_0 = 0.335e-9  # Interlayer distance between graphene layers in m
epsilon_r = 1.0  # Relative permittivity (assuming vacuum)
epsilon_b = 3.9  # Relative permittivity of the substrate (SiO2)
epsilon_t = 3.3  # Relative permittivity of the top layer (air)
L_b = 310e-9  # Thickness of the bottom dielectric layer in m
L_t = 27.5e-9  # Thickness of the top dielectric layer in m

# Derived parameters
v = np.sqrt(3) * a * gamma_0 / (2 * h_bar)  # Fermi velocity in m/s
v_3 = np.sqrt(3) * a * gamma_3 / (2 * h_bar)  # Velocity associated with gamma_3 in m/s

v_4 = np.sqrt(3) * a * gamma_4 / (2 * h_bar)  # Velocity associated with gamma_4 in m/s
n = gamma_1**2 / (np.pi * h_bar**2 * v**2)  # Characteristic density scale in m^-2
lambda_s = c_0 * e**2 * n / (2 * gamma_1 * e * epsilon_0 * epsilon_r)  # Screening length in meters

# simulation parameters
k_max = 1.7027602458e10  # Distance between gamma point and Dirac point
V_b0 = -0.5
V_t0 = 1.9
area_Bz = 1.5 * cp.sqrt(3) * (k_max ** 2)



## Hamiltonian
def H_batch(k_grid, V):
    f_k_grid = cp.exp(1j * k_grid[:,0] * a / cp.sqrt(3)) + 2 * cp.exp(-1j * k_grid[:,0] * a / (2 * cp.sqrt(3))) * cp.cos(k_grid[:,1] * a / 2)
    H=cp.empty((len(k_grid),4,4), dtype=cp.complex128)

    H[:,0,0] = -0.5 * V
    H[:,0,1] = -gamma_0 * f_k_grid
    H[:,0,2] = gamma_4 * f_k_grid
    H[:,0,3] = -gamma_3 * f_k_grid.conj()
    H[:,1,0] = -gamma_0 * f_k_grid.conj()
    H[:,1,1] = 0.5 * (-V + 2 * delta)
    H[:,1,2] = gamma_1
    H[:,1,3] = gamma_4 * f_k_grid
    H[:,2,0] = gamma_4 * f_k_grid.conj()
    H[:,2,1] = gamma_1
    H[:,2,2] = 0.5 * (V + 2 * delta)
    H[:,2,3] = -gamma_0 * f_k_grid
    H[:,3,0] = -gamma_3 * f_k_grid
    H[:,3,1] = gamma_4 * f_k_grid.conj()
    H[:,3,2] = -gamma_0 * f_k_grid.conj()
    H[:,3,3] = 0.5 * V

    return H


def U(n1, n2, D, n_tot):  
    # 1. Calculate the true gate electric fields from first-principles electrostatics
    # D is treated here as the standard external displacement field parameter (V/m)
    E_b = (e * n_tot) / (2 * epsilon_0) + D
    E_t = (e * n_tot) / (2 * epsilon_0) - D

    # 2. Map fields to gate voltages, safely preserving full geometric asymmetry
    V_b = (E_b * L_b) / epsilon_b
    V_t = (E_t * L_t) / epsilon_t

    # 3. Your original, immaculate asymmetric return statement
    U_ext = (c_0 / (2 * epsilon_r)) * (epsilon_b * V_b / L_b - epsilon_t * V_t / L_t)
    U_int = lambda_s * gamma_1 * (n2 - n1) / n
    
    return U_ext + U_int


def chemical_potential(rings,T , n_tot):
    
    # 1. Stack all areas and energies from the rings for fast GPU operations
    all_areas = cp.hstack([ring.area for ring in rings])
    all_energies = cp.vstack([ring.eigvals for ring in rings])  # Shape: (N_total, 4)
    
    # 2. Calculate the target physical density (Intrinsic + Gate-induced)
    # Factor of 2 is strictly for SPIN degeneracy. The full BZ natively covers both valleys.
    prefactor = 2.0 / (2 * np.pi)**2
    n_intrinsic = cp.sum(all_areas * 2) * prefactor  # 2 bands fully occupied at neutrality
    target_density = n_intrinsic + n_tot
    
    # 3. Define the continuous density integration function for the root solver
    def electron_density_difference(E_F):
        k_B = 8.617333262145e-5
        
        if T == 0:
            f_E = cp.where(all_energies < E_F, 1.0, 0.0)
        else:
            x = cp.clip((all_energies - E_F) / (k_B * T), -80.0, 80.0)
            f_E = 1.0 / (cp.exp(x) + 1.0)
            
        # Sum Fermi weights across all 4 bands, multiply by local area, apply spin prefactor
        n_calculated = cp.sum(cp.sum(f_E, axis=1) * all_areas) * prefactor
        
        # Return a standard Python float to SciPy's CPU root solver
        return float((n_calculated - target_density).get())
        
    # 4. Extract min and max bounds for the bisection bracket
    E_min = float(cp.min(all_energies).get())
    E_max = float(cp.max(all_energies).get())
    
    # 5. Solve for E_F
    result = root_scalar(
        electron_density_difference,
        bracket=[E_min, E_max],
        method='bisect'
    )
    
    return result.root if result.converged else None
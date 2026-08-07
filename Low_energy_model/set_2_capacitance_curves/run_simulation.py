import numpy as np
from scipy.integrate import simpson, trapezoid
from scipy.optimize import root_scalar
from numba import njit
import cupy as cp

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
epsilon_r = 1.8  # Relative permittivity (assuming vacuum)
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
k_max = 5e8  # Maximum wavevector magnitude in m^-1
k_delta = 2e6  # Wavevector step size in m^-1
k_x_vals = np.arange(-k_max, k_max + k_delta, k_delta)
k_y_vals = np.arange(-k_max, k_max + k_delta, k_delta)
N=len(k_x_vals)

# Defining functions

@njit
def H(kx, ky, V):   # Hamiltonian for bilayer graphene with potential difference V
    K = 1  # Wavevector magnitude at the K point in the Brillouin zone, K=1 for one K-point and K=-1 for the other K-point
    energy_A1 = -0.5 * V
    energy_B1 = 0.5 * (-V + 2 * delta)
    energy_A2 = 0.5 * (V + 2 * delta)
    energy_B2 = 0.5 * V
    pi = h_bar * (K * kx + 1j * ky)
    pi_dagger = h_bar * (K * kx - 1j * ky)
    
    H_matrix = np.zeros((4, 4), dtype=np.complex128)
    H_matrix[0, 0] = energy_A1
    H_matrix[0, 1] = v * pi_dagger
    H_matrix[0, 2] = -v_4 * pi_dagger
    H_matrix[0, 3] = v_3 * pi
    H_matrix[1, 0] = v * pi
    H_matrix[1, 1] = energy_B1
    H_matrix[1, 2] = gamma_1
    H_matrix[1, 3] = -v_4 * pi_dagger
    H_matrix[2, 0] = -v_4 * pi
    H_matrix[2, 1] = gamma_1
    H_matrix[2, 2] = energy_A2
    H_matrix[2, 3] = v * pi_dagger
    H_matrix[3, 0] = v_3 * pi_dagger
    H_matrix[3, 1] = -v_4 * pi
    H_matrix[3, 2] = v * pi
    H_matrix[3, 3] = energy_B2
    
    return H_matrix

def U(n1, n2, D, n_tot):   # Interlayer potential difference as a function of layer densities and external displacement field

    E_b = (e * n_tot) / (2 * epsilon_0) + D
    E_t = (e * n_tot) / (2 * epsilon_0) - D

    # 2. Map fields to gate voltages, safely preserving full geometric asymmetry
    V_b = (E_b * L_b) / epsilon_b
    V_t = (E_t * L_t) / epsilon_t

    # 3. Your original, immaculate asymmetric return statement
    U_ext = (c_0 / (2 * epsilon_r)) * (epsilon_b * V_b / L_b - epsilon_t * V_t / L_t)
    
    # MULTIPLIED BY 2.0 TO MATCH ZHANG 2008 EQ. 8 (The Paper's Factor of 2 Error)
    U_int = lambda_s * gamma_1 * (n2 - n1) / n
    
    return U_ext + U_int


    
def fermi_statistics(E, E_F, T):
    k_B = 8.617333262145e-5  # Boltzmann constant in eV/K
    if T == 0:
        return np.where(E < E_F, 1.0, 0.0)
    # Clip to 80 to stay safely below the float32 overflow limit (~88.7)
    x = np.clip((E - E_F) / (k_B * T), -80, 80)
    return 1 / (np.exp(x) + 1)

@njit
def sum_fermi_weights(valid_energies, E_f, T): # Helper function to sum Fermi-Dirac weights for root-finding
    k_B = 8.617333262145e-5  # Boltzmann constant in eV/K
    total = 0.0

    if T == 0:
        for i in range(len(valid_energies)):
            if valid_energies[i] < E_f:
                total += 1.0
        return total

    for i in range(len(valid_energies)):
        x = (valid_energies[i] - E_f) / (k_B * T)
        if x > 80.0:
            f = 0.0
        elif x < -80.0:
            f = 1.0
        else:
            f = 1.0 / (np.exp(x) + 1.0)
        total += f
    return total

def chemical_potential(E_vals, T, n_tot): # Compute the chemical potential (Fermi level) for a given total carrier density and temperature
    delta_n = n_tot * (np.pi / k_delta)**2  
    valid_energies = E_vals[~np.isnan(E_vals)]  

    num_physical_k_points = len(valid_energies) // 4
    target_states = 2 * num_physical_k_points + delta_n  

    E_min = np.min(valid_energies)
    E_max = np.max(valid_energies)

    # Root-finding target using the ultra-fast Numba summation helper
    def number_of_occupied_states(E_f):
        return sum_fermi_weights(valid_energies, E_f, T)
    
    

    result = root_scalar(
        lambda E_f: number_of_occupied_states(E_f) - target_states,
        bracket=[E_min, E_max],
        method='bisect'
    )

    return result.root if result.converged else None

def psi_and_energy(V): # Compute eigenvalues and eigenvectors of the Hamiltonian for a given potential difference V
    N_x, N_y = len(k_x_vals), len(k_y_vals)
    
    kx_grid, ky_grid = cp.meshgrid(cp.array(k_x_vals), cp.array(k_y_vals), indexing='ij')
    mask = kx_grid**2 + ky_grid**2 <= k_max**2
    
    kx_flat = kx_grid.ravel()
    ky_flat = ky_grid.ravel()
    
    K = 1
    pi = (h_bar * (K * kx_flat + 1j * ky_flat)).astype(cp.complex64)
    pi_d = (h_bar * (K * kx_flat - 1j * ky_flat)).astype(cp.complex64)
    
    N = N_x * N_y
    H_batch = cp.zeros((N, 4, 4), dtype=cp.complex64)
    
    v_3 = np.sqrt(3) * a * gamma_3 / (2 * h_bar)
    v_4 = np.sqrt(3) * a * gamma_4 / (2 * h_bar)

    H_batch[:, 0, 0] = -0.5 * V
    H_batch[:, 1, 1] = 0.5 * (-V + 2 * delta)
    H_batch[:, 2, 2] = 0.5 * (V + 2 * delta)
    H_batch[:, 3, 3] = 0.5 * V
    
    H_batch[:, 0, 1] = v * pi_d
    H_batch[:, 1, 0] = v * pi
    H_batch[:, 1, 2] = gamma_1
    H_batch[:, 2, 1] = gamma_1
    H_batch[:, 2, 3] = v * pi_d
    H_batch[:, 3, 2] = v * pi

    # Add the missing gamma_3 and gamma_4 terms to the batch matrix
    H_batch[:, 0, 2] = -v_4 * pi_d
    H_batch[:, 2, 0] = -v_4 * pi
    H_batch[:, 0, 3] = v_3 * pi
    H_batch[:, 3, 0] = v_3 * pi_d
    H_batch[:, 1, 3] = -v_4 * pi_d
    H_batch[:, 3, 1] = -v_4 * pi
    
    eigenvalues, eigenvectors = cp.linalg.eigh(H_batch)
    
    eigenvalues = eigenvalues.reshape(N_x, N_y, 4)
    eigenvectors = eigenvectors.reshape(N_x, N_y, 4, 4)
    
    mask_3d = mask[:, :, cp.newaxis]
    eigenvalues = cp.where(mask_3d, eigenvalues, cp.nan)
    
    psi_A1 = eigenvectors[:, :, 0, :]
    psi_B1 = eigenvectors[:, :, 1, :]
    psi_A2 = eigenvectors[:, :, 2, :]
    psi_B2 = eigenvectors[:, :, 3, :]
    
    return psi_A1, psi_B1, psi_A2, psi_B2, eigenvalues


def carrier_density(V, T, n_tot): # Compute relavant quantities for a given potential difference V, temperature T, and total carrier density n_tot
    mask_gpu = (cp.array(k_x_vals)[:, None]**2 + cp.array(k_y_vals)[None, :]**2) <= k_max**2

    psi_A1, psi_B1, psi_A2, psi_B2, E_vals = psi_and_energy(V)

    E_vals_cpu = cp.asnumpy(E_vals)
    E_F = chemical_potential(E_vals_cpu, T, n_tot)

    # Fermi-Dirac distributions
    k_B = 8.617333262145e-5  # Boltzmann constant in eV/K
    if T == 0:
        f_E0 = cp.where(E_vals[:, :, 0] < E_F, 1.0, 0.0)
        f_E1 = cp.where(E_vals[:, :, 1] < E_F, 1.0, 0.0)
        f_E2 = cp.where(E_vals[:, :, 2] < E_F, 1.0, 0.0)
        f_E3 = cp.where(E_vals[:, :, 3] < E_F, 1.0, 0.0)
    else:
        f_E0 = 1.0 / (cp.exp(cp.clip((E_vals[:, :, 0] - E_F) / (k_B * T), -80, 80)) + 1)
        f_E1 = 1.0 / (cp.exp(cp.clip((E_vals[:, :, 1] - E_F) / (k_B * T), -80, 80)) + 1)
        f_E2 = 1.0 / (cp.exp(cp.clip((E_vals[:, :, 2] - E_F) / (k_B * T), -80, 80)) + 1)
        f_E3 = 1.0 / (cp.exp(cp.clip((E_vals[:, :, 3] - E_F) / (k_B * T), -80, 80)) + 1)

    E2_max = float(cp.nanmax(E_vals[:, :, 1]))
    E3_min = float(cp.nanmin(E_vals[:, :, 2]))

    f_E0 = cp.where(cp.isnan(f_E0), 1.0, f_E0)
    f_E1 = cp.where(cp.isnan(f_E1), 1.0, f_E1)
    f_E2 = cp.where(cp.isnan(f_E2), 0.0, f_E2)
    f_E3 = cp.where(cp.isnan(f_E3), 0.0, f_E3)


    prob_nn1 = (cp.abs(psi_A1[:, :, 2])**2 + cp.abs(psi_B1[:, :, 2])**2) * f_E2 + \
               (cp.abs(psi_A1[:, :, 3])**2 + cp.abs(psi_B1[:, :, 3])**2) * f_E3

    prob_p1  = (cp.abs(psi_A1[:, :, 0])**2 + cp.abs(psi_B1[:, :, 0])**2) * (1.0 - f_E0) + \
               (cp.abs(psi_A1[:, :, 1])**2 + cp.abs(psi_B1[:, :, 1])**2) * (1.0 - f_E1)

    prob_n1 =  (cp.abs(psi_A1[:, :, 3])**2 + cp.abs(psi_B1[:, :, 3])**2) * f_E3 + \
                (cp.abs(psi_A1[:, :, 2])**2 + cp.abs(psi_B1[:, :, 2])**2) * f_E2 + \
                (cp.abs(psi_A1[:, :, 1])**2 + cp.abs(psi_B1[:, :, 1])**2) * f_E1 + \
                (cp.abs(psi_A1[:, :, 0])**2 + cp.abs(psi_B1[:, :, 0])**2) * f_E0
               

    # 6. Compute Layer 2 independent electron and hole probability layouts
    prob_nn2 = (cp.abs(psi_A2[:, :, 2])**2 + cp.abs(psi_B2[:, :, 2])**2) * f_E2 + \
               (cp.abs(psi_A2[:, :, 3])**2 + cp.abs(psi_B2[:, :, 3])**2) * f_E3

    prob_p2  = (cp.abs(psi_A2[:, :, 0])**2 + cp.abs(psi_B2[:, :, 0])**2) * (1.0 - f_E0) + \
               (cp.abs(psi_A2[:, :, 1])**2 + cp.abs(psi_B2[:, :, 1])**2) * (1.0 - f_E1)

    prob_n2 =  (cp.abs(psi_A2[:, :, 3])**2 + cp.abs(psi_B2[:, :, 3])**2) * f_E3 + \
                (cp.abs(psi_A2[:, :, 2])**2 + cp.abs(psi_B2[:, :, 2])**2) * f_E2 + \
                (cp.abs(psi_A2[:, :, 1])**2 + cp.abs(psi_B2[:, :, 1])**2) * f_E1 + \
                (cp.abs(psi_A2[:, :, 0])**2 + cp.abs(psi_B2[:, :, 0])**2) * f_E0

    prob_nn1 = cp.where(mask_gpu, prob_nn1, 0.0)
    prob_p1  = cp.where(mask_gpu, prob_p1, 0.0)
    prob_n1 = cp.where(mask_gpu, prob_n1, 0.0)
    prob_nn2 = cp.where(mask_gpu, prob_nn2, 0.0)
    prob_p2  = cp.where(mask_gpu, prob_p2, 0.0)
    prob_n2 = cp.where(mask_gpu, prob_n2, 0.0)

    # Integrate 
    integration_factor = (k_delta**2) * 4 / (2 * np.pi)**2
    
    n1_scalar = float(cp.sum(prob_nn1) * integration_factor)
    p1_scalar = float(cp.sum(prob_p1) * integration_factor)
    nt1_scalar = float(cp.sum(prob_n1) * integration_factor)
    n2_scalar = float(cp.sum(prob_nn2) * integration_factor)
    p2_scalar = float(cp.sum(prob_p2) * integration_factor)
    nt2_scalar = float(cp.sum(prob_n2) * integration_factor)



    return n1_scalar, p1_scalar, nt1_scalar, n2_scalar, p2_scalar, nt2_scalar, E_F

def fermi_level(D, n_tot, T): # Fermi level for a given interlayer potential difference D, total carrier density n_tot, and temperature T

    # Compute the initial values to start the self-consistent loop
    U_1 = U(0, 0, D, n_tot)

    alpha = 0.5
    alpha_max = 1.0
    err = 1.0
    E_F = 0

    n1, p1, nt1, n2, p2, nt2, E_F = carrier_density(U_1, T, n_tot)


    for iteration in range(100):
        
        U_1 = U(nt1, nt2, D, n_tot)
        
        n1, p1, nt1_new, n2, p2, nt2_new, E_F_new = carrier_density(U_1, T, n_tot)

        new_err = max(
            abs((nt1_new - nt1) / (nt1 + 1e-20)),
            abs((nt2_new - nt2) / (nt2 + 1e-20))
        )

        if new_err < err:
            alpha = min(alpha * 1.05, alpha_max)
        else:
            alpha = alpha * 0.5
            if alpha < 1e-6:
                print(f"WARNING: alpha too small, stalled at iteration: {iteration} for D={D:.2e} and n_tot={n_tot} err = {new_err:.2e}, err_fermi_level = {err_E_F:.2e}, and U = {U_1:.2e} V")
                break

        nt1 = alpha * nt1_new + (1 - alpha) * nt1
        nt2 = alpha * nt2_new + (1 - alpha) * nt2
        err = new_err
        err_E_F = abs(E_F - E_F_new)/(abs(E_F_new) + 1e-20)
        E_F = E_F_new

        if err < 1e-6:
            break

        if iteration == 99 : 
            print(f"Not converged for D: {D}, n_tot: {n_tot}, error:{err}, error_fermi_level: {err_E_F}, last U: {U_1}")

    return E_F


def compute_for_V(args):
    D, n_tot, T = args
    E_F = fermi_level(D, n_tot, T)
    return D, n_tot, E_F



n_vals = np.arange(-4e16, 3.1e16, 0.1e16) 

filename = f"data/generated/low_energy_model/capacitance_vs_n(D=0.0V).txt"
with open(filename, 'w') as _f:
    _f.write("n_tot\tfermi_level\n")

print(f"Saving data to: {filename}\n")

for n_tot in n_vals:
    args = 0.0, n_tot, 1.5
    print(f"Computing for n_tot={n_tot:.2e} ... ")
    D, n_tot, E_F = compute_for_V(args)
    
    # Append results for this n_tot
    with open(filename, 'a') as f:
        f.write(f"{n_tot:.6e}\t{E_F:.6e}\n")
    
print("Computation completed.")

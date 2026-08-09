# Self-Consistent Tight-Binding Model of Bilayer Graphene

## Overview
This repository implements a numerical tight-binding model to simulate and analyze the electronic properties of bilayer graphene (BLG) under an applied interlayer displacement field. 

The project evaluates the electronic band gap and simulates quantum capacitance across varying carrier densities and gate voltages using two distinct theoretical approaches:
1. **Low-Energy Effective Model:** A continuum approximation focusing on electron behavior near the Dirac points ($K/K'$).
2. **Full Brillouin Zone (FBZ) Model:** A comprehensive tight-binding approach that integrates across the entire Brillouin zone.

## Key Computational Features
* **Self-Consistent Field (SCF) Solver:** Implements an iterative algorithm to solve for the interlayer asymmetry potential $U$ self-consistently until convergence. The potential depends on the charge density imbalance, which in turn depends on the Hamiltonian's eigenstates.
* **Adaptive Mesh Refinement (AMR):** The FBZ model utilizes an adaptive $k$-point grid to dynamically increase resolution in regions of the Brillouin zone where eigenvalues and eigenvectors exhibit rapid changes.
* **Charge Inhomogeneity Modeling:** Applies Gaussian filtering to simulate charge puddles ($\Delta n = 3 \times 10^{11}\text{ cm}^{-2}$) in the low-energy capacitance evaluations.

## Physics Methodology

### Low Energy Approximation
The Hamiltonian focuses on a small region around the Dirac points, incorporating on-site energies ($\epsilon$) and hopping parameters ($\gamma_0, \gamma_1, \gamma_3, \gamma_4$). For the intrinsic case, the Hamiltonian relies on the interlayer asymmetry $U$. 

### Interlayer Potential & Screening
The interlayer potential $U$ is updated iteratively based on the charge densities ($n_1, n_2$) on the two layers:
$$U = U_{\rm ext} + \Lambda\,\gamma_1\frac{(n_2-n_1)}{n_{\perp}}$$
Where the externally-induced part $U_{\rm ext}$ and screening parameters are defined by the applied top/bottom gate voltages ($V_t, V_b$) and the relative permittivity of the bilayer region.

### Full Brillouin Tight-Binding Model
The full-zone approach utilizes the exact band structure function across the lattice:
$$f(\mathbf{k}) = e^{ik_x a/\sqrt{3}} + 2e^{-ik_x a/(2\sqrt{3})} \cos(k_y a/2)$$
where $\mathbf{k} = (k_x, k_y)$ is the crystal momentum.


# Algorithm 

## Low energy model 
We start by defining the constants as: 
```
e = 1.6e-19 # Charge of an electron in Coulombs

epsilon_0 = 8.85e-12 # Permittivity of free space in F/m

a = 0.246e-9 # Lattice constant of graphene in m

h_bar = 6.582119569e-16 # Reduced Planck's constant in eV*s

c_0 = 0.335e-9 # Interlayer distance between graphene layers in m

epsilon_r = 1.8 # Relative permittivity of space between graphene layers

epsilon_b = 3.9 # Relative permittivity of the substrate (SiO2)

epsilon_t = 3.3 # Relative permittivity of the top layer (air)

L_b = 310e-9 # Thickness of the bottom dielectric layer in m

L_t = 27.5e-9 # Thickness of the top dielectric layer in m

  

# Derived parameters

v = np.sqrt(3) * a * gamma_0 / (2 * h_bar) # Fermi velocity in m/s

v_3 = np.sqrt(3) * a * gamma_3 / (2 * h_bar) # Velocity associated with gamma_3 in m/s

v_4 = np.sqrt(3) * a * gamma_4 / (2 * h_bar) # Velocity associated with gamma_4 in m/s

n = gamma_1**2 / (np.pi * h_bar**2 * v**2) # Characteristic density scale in m^-2

lambda_s = c_0 * e**2 * n / (2 * gamma_1 * e * epsilon_0 * epsilon_r) # Screening length in meters

  

# simulation parameters

k_max = 5e8 # Maximum wavevector magnitude in m^-1

k_delta = 2e6 # Wavevector step size in m^-1

```
`More on that epsilon_r=1.8 is given below, rest all are general constants, I haven't mentioned the values of the hopping parameters since they vary across the papers so they have been mentioned wherever they turn up`

We can now given either displacement field (D) and Induced charge density (n_tot) or potentials of bottom (V_b) and top gate (V_t) find the interlayer potential and using which we can construct the Hamiltonian and then diagonalize that to find the eigenstates and thus charge densities and other necessary variables are updated via some mixing (to ensure convergence, I used adaptive mixing based on the error and adjusted the mixing algorithm based on the convergence behavior) which we then iteratively feed into the screening part of interlayer potential and this is how we solve self consistently.

Once the values converges (the relative error between charge densities across two consecutive iterations drops below 1e-6) we get fairly accurate values of the required parameters. Now so as to assess the accuracy and validate the model, I used it to calculate the band gap and quantum capacitance and then compared the two values using the following papers:
* **Band Gap:** Compared against experimental and *ab initio* density functional data from *Zhang et al., Nature 459, 820–823 (2009)*.
* **Quantum Capacitance:** Compared against compressibility measurements from *Henriksen and Eisenstein, Phys. Rev. B 82, 155450 (2010)*. 
### Band gap
Band gap was calculated simply by taking the difference of the second and the third band
## Repository Structure
* `/Low_energy_model/` - Simulation and plotting scripts for the low energy model.
  * `/set_1_band_gap/` - Gap vs. displacement field calculations.
  * `/set_2_capacitance_curves/` - 1D profile cuts of quantum capacitance $C_{bt}(n)$.
  * `/set_3_capacitance_contour_plot/` - 2D capacitance maps across $V_t$ and $V_b$.
* `/Full_brillouin_zone_model/` - The full-zone matrix implementation, featuring the modular `blg/` subpackage (`physics.py`, `mesh.py`, `io_utils.py`).
* `/data/` - Contains data generated by running run_simulation.py
* `/figures/` - Generated plots comparing model outputs against experimental data.

## Validation & Benchmarks
To verify the accuracy of the models, the computational outputs were benchmarked against established literature:
* **Band Gap:** Compared against experimental and *ab initio* density functional data from *Zhang et al., Nature 459, 820–823 (2009)*.

![Validation Figure Template](figures/low_energy_model/band_gap_vs_D.png)
Image is for the low energy model

* **Quantum Capacitance:** Compared against compressibility measurements from *Henriksen and Eisenstein, Phys. Rev. B 82, 155450 (2010)*. 

### Known Limitations
* **Capacitance Scaling:** The literature reference omitted the specific device area, so it is treated as a free parameter and adjusted to match the experimental data magnitude.
* **Low-Field Deviation:** While the overall shape of the capacitance curve is accurate, there is an unresolved discrepancy in the absolute values of the capacitance near zero displacement field (roughly $-0.9\text{ V/nm}$ to $0.9\text{ V/nm}$).

## Getting Started
*(Provide brief instructions here on how to clone the repo, install requirements like `numpy`/`scipy`/`matplotlib`, and run a sample script).*


## Author
**Sameer Rajput**  
Undergraduate Physics Student, Indian Institute of Science (IISc)  
Developed as a summer research project exploring computational condensed matter physics.
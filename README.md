# Self-Consistent Tight-Binding Model of Bilayer Graphene

## Overview
This repository implements a numerical tight-binding model to simulate and analyze the electronic properties of bilayer graphene (BLG) under an applied interlayer displacement field. 

The project evaluates the electronic band gap and simulates quantum capacitance across varying carrier densities and gate voltages using two distinct theoretical approaches:
1. **Low-Energy Effective Model:** A continuum approximation focusing on electron behavior near the Dirac points ($K/K'$).
2. **Full Brillouin Zone (FBZ) Model:** A comprehensive tight-binding approach that integrates across the entire Brillouin zone.

## Key Computational Features
* **Self-Consistent Field (SCF) Solver:** Implements an iterative algorithm to solve for the interlayer asymmetry potential $U$ self-consistently until convergence. The potential depends on the charge density imbalance, which in turn depends on the Hamiltonian's eigenstates.
* **Adaptive Mesh Refinement (AMR):** The FBZ model utilizes an adaptive $k$-point grid to dynamically increase resolution in regions of the Brillouin zone where eigenvalues and eigenvectors exhibit rapid changes. (accelerated using GPU)
* **Finite-Temperature & Charge Inhomogeneity Modeling:** Incorporates temperature-dependent electronic occupation via Fermi-Dirac statistics and applies Gaussian filtering to simulate charge puddles ($\Delta n = 3 \times 10^{11}\text{ cm}^{-2}$) in the capacitance evaluations.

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

## Low-Energy Model
The constants are defined as follows:
```python
e = 1.6e-19            # Charge of an electron in Coulombs
epsilon_0 = 8.85e-12   # Permittivity of free space in F/m
a = 0.246e-9           # Lattice constant of graphene in m
h_bar = 6.582119569e-16 # Reduced Planck's constant in eV*s
c_0 = 0.335e-9         # Interlayer distance between graphene layers in m
epsilon_r = 1.8        # Effective relative permittivity between graphene layers
epsilon_b = 3.9        # Relative permittivity of the substrate (SiO2)
epsilon_t = 3.3        # Relative permittivity of the top dielectric (overexposed PMMA)
L_b = 310e-9           # Thickness of the bottom dielectric layer in m
L_t = 27.5e-9          # Thickness of the top dielectric layer in m

# Derived parameters
v = np.sqrt(3) * a * gamma_0 / (2 * h_bar)   # Fermi velocity in m/s
v_3 = np.sqrt(3) * a * gamma_3 / (2 * h_bar) # Velocity associated with gamma_3 in m/s
v_4 = np.sqrt(3) * a * gamma_4 / (2 * h_bar) # Velocity associated with gamma_4 in m/s
n = gamma_1**2 / (np.pi * h_bar**2 * v**2)   # Characteristic density scale in m^-2
lambda_s = c_0 * e**2 * n / (2 * gamma_1 * e * epsilon_0 * epsilon_r) # Dimensionless interlayer screening parameter (Lambda)

# Simulation parameters
k_max = 5e8            # Maximum wavevector magnitude in m^-1
k_delta = 2e6          # Wavevector step size in m^-1
```
*More details on $\epsilon_r = 1.8$ are given below. Hopping parameters vary slightly across reference papers and are listed alongside each validation section.*

The Hamiltonian is constructed over a circular region around the Dirac point with radius $k_{\max} = 5 \times 10^{8}\text{ m}^{-1}$ (analytically, the upper validity limit of the low-energy expansion is $\approx 5.9 \times 10^{8}\text{ m}^{-1}$, so this choice stays safely within the model's accurate regime).

Given either the displacement field ($D$) and total induced carrier density ($n_{\text{tot}}$), or the bottom and top gate potentials ($V_b, V_t$), we initialize the interlayer potential $U$, construct and diagonalize the Hamiltonian, compute layer charge densities via Fermi-Dirac occupation, and update $U$ self-consistently using adaptive mixing based on convergence behavior.

Once converged (relative error between charge densities across consecutive iterations drops below $10^{-6}$), we evaluate the band gap and quantum capacitance and compare them against two reference papers:
* **Band Gap:** Compared against experimental and *ab initio* DFT data from *Zhang et al., Nature 459, 820–823 (2009)*.
* **Quantum Capacitance:** Compared against compressibility measurements from *Henriksen and Eisenstein, Phys. Rev. B 82, 041412(R) (2010)*.

### Band Gap
The band gap is computed as the energy difference between the second and third bands. Here $\epsilon_r = 1.8$ is used as an effective screening parameter to account for deep valence-band electrons outside the low-energy cutoff $k_{\max}$, which contribute substantially to interlayer screening. The value $1.8$ was selected by fitting against the reference data.

The hopping parameters (from the paper) used for the band-gap calculation are:
```python
gamma_0 = 3.0   # In-plane hopping parameter in eV
gamma_1 = 0.40  # Direct hopping parameter between dimer sites in eV
gamma_3 = 0.3   # Direct hopping parameter between non-dimer sites in eV
gamma_4 = 0.15  # Direct hopping parameter between dimer and non-dimer sites in eV
delta = 0.018   # On-site energy difference between dimer and non-dimer sites in eV
```

Experimental data, DFT results, and self-consistent tight-binding reference curves are taken from Figure 4 of *Zhang et al. (2009)*.

<img src="plots_for_read_me/band_gap_vs_D(compiled).png" alt="Band gap vs displacement field calibration" width="80%">

As shown in the plot, $\epsilon_r = 1.8$ gives the closest match, whereas $\epsilon_r = 1.0$ underestimates screening and overestimates the band gap. Because $\epsilon_r$ is tuned, this step acts as a calibration rather than an independent validation, though the model accurately reproduces the overall curve shape and high-$D$ saturation. The plot in `figures/low_energy_model/band_gap_vs_D.png` uses $\epsilon_r = 1.8$, which is carried into subsequent low-energy calculations.

**Note:** $\epsilon_r = 1.8$ depends on the integration cutoff $k_{\max}$; reducing $k_{\max}$ excludes more valence states and therefore requires a larger effective $\epsilon_r$.

### Capacitance
The quantum capacitance is computed from the Fermi level $\mu$ and induced carrier density $n$ using the relation from *Henriksen and Eisenstein (2010)*:

$$C_{bt} = \frac{A_t d_g \epsilon_b \epsilon_t} {d_g\left(\epsilon_t d_b + \epsilon_b d_t\right) + \epsilon_0 d_b d_t} + C_s $$

$$ \text{Here } A_t \text{ is the area of the top gate and } d_g=\left(\frac{\epsilon_0}{e^2}\right)\frac{\partial\mu}{\partial n}. $$

The hopping parameters used for the capacitance calculation (from *McCann and Koshino, Rep. Prog. Phys. 76, 056503 (2013)*) are:
```python
gamma_0 = 3.16  # In-plane hopping parameter in eV
gamma_1 = 0.381 # Direct hopping parameter between dimer sites in eV
gamma_3 = 0.38  # Direct hopping parameter between non-dimer sites in eV
gamma_4 = 0.14  # Direct hopping parameter between dimer and non-dimer sites in eV
delta = 0.022   # On-site energy difference between dimer and non-dimer sites in eV
```

Comparison plots are stored in `figures/low_energy_model/`.

**Note:** Because the paper does not report the exact top-gate area $A_t$, it is treated as a free scaling parameter ($A_t = 500\,\mu\text{m}^2$). In the gapped $D = 0.4\text{ V/nm}$ curve, the peak near charge neutrality is sharper than in the reference paper due to numerically differentiating $\mu(n)$ across the band-gap discontinuity at $n = 0$; after Gaussian charge-puddle smoothing, capacitance values roughly within $-0.9 \times 10^{12}\text{ cm}^{-2}$ to $+0.9 \times 10^{12}\text{ cm}^{-2}$ are affected (see *Known Limitations*).

## Full Brillouin Zone Model
The constants match the low-energy model, except that $k_{\max}$ is no longer needed and $\epsilon_r$ is no longer tuned. The same self-consistent loop is used with the full-zone Hamiltonian integrated over the entire Brillouin zone via adaptive mesh refinement.

### Adaptive Mesh Refinement
Because the eigenvalues and eigenstates vary rapidly near the Dirac points and slowly elsewhere, I divided the Brillouin zone into concentric hexagonal rings and implemented a two-stage adaptive refinement scheme (angular and radial refinement) to concentrate $k$-points only where needed.

#### Angular Refinement
Each hexagonal ring starts with 6 corner points. For every pair of consecutive points, we evaluate the Hamiltonian at both endpoints and their midpoint. If the difference between the linearly interpolated endpoint average and the actual midpoint value exceeds a chosen threshold, the midpoint is added and flagged for further refinement; otherwise it is still added and marked converged. The threshold was chosen by checking convergence of the quantity of interest (QoI)—integrals of eigenvalues and eigenstate components.

<img src="plots_for_read_me/angular_threshold_convergence.png" alt="Angular refinement threshold convergence" width="80%">

Testing across multiple QoIs and ring radii showed `5e-4` to be a reliable angular threshold.

#### Radial Refinement
Between any two adjacent rings (Ring 1 and Ring 2), an intermediate ring (Ring 3) is inserted and angularly refined. For each point on Ring 1, we locate its angularly closest neighbors on Ring 2 and Ring 3, compare the linearly interpolated value against Ring 3, and repeat symmetrically from Ring 2. If the maximum error exceeds the radial threshold, the new ring is flagged for further refinement; otherwise it is kept without further subdivision. Initialization begins with the $\Gamma$ point and the outer Brillouin zone boundary.

<img src="plots_for_read_me/radial_threshold_convergence.png" alt="Radial refinement threshold convergence" width="80%">

Below `2e-2`, computational cost grows steeply: the ring count stays at 35–45 around `2.1e-2`, jumps to ~500 at `1.9e-2`, and reaches ~2000 at `1.6e-2` with minimal gain in accuracy. Accordingly, `2.1e-2` provides a practical accuracy–cost balance.

Below is the resulting adaptive $k$-point grid for $V = 0$, showing the sharp increase in point density near the Dirac points:

<img src="plots_for_read_me/k_grid.png" alt="Adaptive hexagonal k-grid" width="80%">

### Band Gap
Because the Full Brillouin Zone model explicitly includes all $\pi$-band valence electrons, $\epsilon_r$ is **not** tuned—making this a genuine validation rather than a calibration:

<img src="figures/Full_brillouin_zone_model/band_gap_vs_D.png" alt="Full Brillouin Zone band gap vs displacement field" width="80%">

The FBZ curve agrees closely with both the reference tight-binding/DFT calculations and experimental data; the small residual offset is likely due to the finite radial refinement threshold (`2.1e-2`) or neglected $\sigma$-band screening.

### Capacitance
The capacitance calculation follows the same procedure and exhibits the same $n = 0$ numerical-derivative artifact at $D = 0.4\text{ V/nm}$. At $D = 0.0\text{ V/nm}$ (where the band gap is closed and $\mu(n)$ has no discontinuity), the simulated curve agrees well with experiment.

## Repository Structure
* `/Low_energy_model/` - Simulation and plotting scripts for the low-energy model.
  * `/set_1_band_gap/` - Band gap vs. displacement field calculations.
  * `/set_2_capacitance_curves/` - 1D profile cuts of quantum capacitance $C_{bt}(n)$.
  * `/set_3_capacitance_contour_plot/` - 2D capacitance maps across $V_t$ and $V_b$.
* `/Full_brillouin_zone_model/` - Full-zone implementation featuring the modular `blg/` package (`physics.py`, `mesh.py`, `io_utils.py`).
* `/data/` - Simulation outputs generated by `run_simulation.py`.
* `/figures/` - Generated validation plots comparing model outputs against experimental data.

### Known Limitations
* **Capacitance Scaling:** The reference paper does not specify the top-gate area $A_t$, so it is treated as a free scaling parameter matched to the experimental magnitude.
* **Near-Neutrality ($n \approx 0$) Deviation:** For gapped states ($D \neq 0$, e.g., $D = 0.4\text{ V/nm}$), capacitance values near zero carrier density (roughly $-0.9 \times 10^{12}\text{ cm}^{-2}$ to $+0.9 \times 10^{12}\text{ cm}^{-2}$) deviate from experiment. This arises from numerically differentiating $\mu(n)$ across the band-gap discontinuity at $n_{\text{tot}} = 0$: refining the $n_{\text{tot}}$ grid sharpens the derivative spike, which Gaussian charge-puddle smoothing ($\Delta n = 3 \times 10^{11}\text{ cm}^{-2}$) then smears across $\sim \pm 3\Delta n \approx \pm 0.9 \times 10^{12}\text{ cm}^{-2}$. Replacing numerical differentiation with an analytical compressibility calculation ($\partial n / \partial \mu$) at finite temperature would avoid this grid-dependent artifact.

## Getting Started

### Requirements
- Python 3.12
- cupy-cuda13x
- matplotlib
- numba
- numpy
- scipy

**Note:** Key kernels in the low-energy model and the adaptive $k$-mesh construction in the Full Brillouin Zone model use CuPy and require an NVIDIA CUDA-capable GPU (no CPU fallback branch is currently maintained).

Clone the repo and cd into it
``` bash
git clone https://github.com/Sameer-1062/bilayer_graphene_tight_binding_model
cd bilayer_graphene_tight_binding_model
```

Install dependencies:
```  bash
pip install -r requirements.txt
```


####  Running the Low-Energy Model
``` bash
python Low_energy_model/set_1_band_gap/run_simulation.py
```

#### Running the Full Brillouin Zone Model
``` bash
python Full_brillouin_zone_model/set_1_band_gap/run_simulation.py
```
replace the `set_1_band_gap` with `set_2_capacitance_curves` or `set_3_capacitance_contour_plot` to get the data for the others. 

#### Plotting for low energy model 
``` bash
python Low_energy_model/set_1_band_gap/plot.py
```
#### Plotting for the Full Brillouin Zone Model
``` bash
python Full_brillouin_zone_model/set_1_band_gap/plot.py
```

## Author
**Sameer Rajput**  
Email - sameerr@iisc.ac.in
Undergraduate Physics Student, Indian Institute of Science (IISc)  
Developed as a summer research project exploring computational condensed matter physics.
# Self-Consistent Tight-Binding Model of Bilayer Graphene

## Overview
This repository implements a numerical tight-binding model to simulate and analyze the electronic properties of bilayer graphene (BLG) under an applied interlayer displacement field. 

The project evaluates the electronic band gap and simulates quantum capacitance across varying carrier densities and gate voltages using two distinct theoretical approaches:
1. **Low-Energy Effective Model:** A continuum approximation focusing on electron behavior near the Dirac points ($K/K'$).
2. **Full Brillouin Zone (FBZ) Model:** A comprehensive tight-binding approach that integrates across the entire Brillouin zone.

## Key Computational Features
* **Self-Consistent Field (SCF) Solver:** Implements an iterative algorithm to solve for the interlayer asymmetry potential $U$ self-consistently until convergence. The potential depends on the charge density imbalance, which in turn depends on the Hamiltonian's eigenstates.
* **Adaptive Mesh Refinement (AMR):** The FBZ model utilizes an adaptive $k$-point grid to dynamically increase resolution in regions of the Brillouin zone where eigenvalues and eigenvectors exhibit rapid changes. (accelerated using GPU)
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
The constants are defines as follows: 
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

I constructed the Hamiltonian over a small circular region around a Dirac point whose radius was $5 \times 10^{8}m^{-1}$ (k_max) (Analytically the upper limit for k_max for validity of the model comes out to be around $5.9 \times 10^{8}m^{-1}$ , so our chosen value is well within the models accuracy range) 

One can now given either displacement field (D) and Induced charge density (n_tot) or potentials of bottom (V_b) and top gate (V_t) find the interlayer potential and using which one can construct the Hamiltonian and then diagonalize that to find the eigenstates and thus charge densities and other necessary variables are updated via some mixing (to ensure convergence, I used adaptive mixing based on the error and adjusted the mixing algorithm based on the convergence behavior) which is iteratively fed into the screening part of interlayer potential and this is how we solve self consistently.

Once the values converges (the relative error between charge densities across two consecutive iterations drops below 1e-6) we get fairly accurate values of the required parameters. Now so as to assess the accuracy and validate the model, I used it to calculate the band gap and quantum capacitance and then compared the two values using the following papers:
* **Band Gap:** Compared against experimental and *ab initio* density functional data from *Zhang et al., Nature 459, 820–823 (2009)*.
* **Quantum Capacitance:** Compared against compressibility measurements from *Henriksen and Eisenstein, Phys. Rev. B 82, 155450 (2010)*. 
### Band gap
Band gap was calculated simply by taking the difference of the second and the third band.
I used epsilon_r = 1.8 so as to account for the electrons which are deep in the valence band (far away from brillouin zone), since the low energy model does not account for them and they contribute to screening to a large extent, so the epsilon_r works as a parameter so as to account for them. The value of 1.8 was chosen based on the fit that it gave over the data from the paper. 

The values of the constants (taken from the paper) used for finding the band gap are as follows:
```
gamma_0 = 3.0 # In-plane hopping parameter in eV

gamma_1 = 0.40 # direct hopping paramter between dimer sites in eV

gamma_3 = 0.3 # direct hopping parameter between non-dimer sites in eV

gamma_4 = 0.15 # direct hopping parameter between dimer and non-dimer sites in eV

delta = 0.018 # On-site energy difference between dimer and non-dimer
```

The experimental data, DFT calculations and Self-consistent tight-binding were taken from figure 4 of the paper.

<img src="plots_for_read_me/band_gap_vs_D(compiled).png" alt="Description" width="80%">

From the plot it can be clearly seen that 1.8 gives the best fit while 1.0 underestimates screening and thus overestimates the band gap. 
So, in essence this is more of a calibration of the model rather than a validation but still we can see that our model correctly captures the general shape of the of the curve and saturation at higher D values. The plot in `figures/low_energy_model/band_gap_vs_D.png` is for epsilon_r = 1.8 and all the subsequent calculations for this model were done using the same value.

**Note:** The epsilon_r = 1.8 is not a fixed value, since it effectively accounts for electrons outside the region that I was considering in the brillouin zone, so you can vary the region of integration (k_max value) and based on that the value of epsilon_r which gives the best fit would change. For example decreasing the k_max value would then require increasing the epsilon_r value.

### Capacitance
The quantum capacitance can be calculated using the value of fermi level and induced charge density using the following formula (given in the paper).

$$C_{bt} = \frac{A_t d_g \epsilon_b \epsilon_t} {d_g\left(\epsilon_t d_b + \epsilon_b d_t\right) + \epsilon_0 d_b d_t} + C_s $$

$$ \text{Here } A_t \text{ is the area of the top gate and } d_g=\left(\frac{\epsilon_0}{e^2}\right)\frac{\partial\mu}{\partial n}. $$

The values of the constants used for calculating the capacitance are as follows
```
gamma_0 = 3.16 # In-plane hopping parameter in eV

gamma_1 = 0.381 # direct hopping paramter between dimer sites in eV

gamma_3 = 0.38 # direct hopping parameter between non-dimer sites in eV (0.38)

gamma_4 = 0.14 # direct hopping parameter between dimer and non-dimer sites in eV (0.14)

delta = 0.022 # On-site energy difference between dimer and non-dimer sites in eV (0.022)
```
(source : Edward McCann and Mikito Koshino 2013 Rep. Prog. Phys. 76 056503)

The plots for comparison are given in `figures/low_energy_model/`

**Note:** The paper had no mention of the value of $A_t$  so it has been used as a free parameter and the value of $500\mu m^{2}$ was chosen as a reasonable value which gave the best fit. In the plot for $D = 0.4 V/nm$  the peak is a bit higher than the ones from the paper and this can be attributed to the method which I used to get the value of capacitance from the fermi level, more details on it are at the end (see Known Limitations section) but essentially the values of capacitance in the range ($-0.9 V/nm$, $0.9 V/nm$) are inaccurate. 

## Full brillouin zone model 
The values of the constants used here are same as that for low energy model except for k_max and epsilon_r. 

The same self consistent loop as that for low energy model was used here except this time the full Hamiltonian was used over the complete brillouin zone, to integrate over the complete brillouin zone adaptive refinement over the grid was used, more on that below.

### Adaptive refinement
A major challenge in this model for me was to come up with the grid over which I would work. Using a adaptive refinement felt like a logical choice considering the amounts of variations in eigenvalues and eigenstates of the Hamiltonian over the brillouin zone and so as to save the computational power. I divided the complete brilliouin zone into smaller hexagonal rings over the varying radii, the number of points in each individual ring and the total number of rings were refined as per the variations in eigenvalues and eigenstates. I divided this into two parts for easiness of understanding and implementation of the algorithm, angular refinement and radial refinement. 

#### Angular refinement
For a given hexagonal ring, we start with 6 points over the 6 corners, for any two consecutive points we then calculate the value from the Hamiltonian at the two points and at the point at the center of those two points and if the difference between the interpolated value (average of the values at the two end points) comes out to be more than the value at the center, we then add the newer point and flag it for another stage of refinement and if it turns out to be less than the threshold we then still add the newer point and flag it as converged and no further refinement takes place around that point. The value for the threshold was found by checking the convergence for the quantity of interest (QoI) which in this case can be taken as the integral of any component of eignestates or the eigenvalues.

Below I have attached one such plots for a particular ring.
<img src="plots_for_read_me/angular_threshold_convergence.png" alt="Description" width="80%">

I ran this plot for various different values of QoI and for various different sizes of rings and based on that I decided `5e-4` to be an appropriate value for the threshold. 

#### Radial refinment
For given any two rings (let's call them ring 1 and ring 2) we insert a ring in between them (let's call that ring 3) and refine them using angular refinement. For every point on the ring 1 we find the closest point to it (in the angular direction) on the ring 2 and ring 3, then we compare the interpolated values found using the points on the ring 1 and ring 2 with ring 3 and then run the same algorithm for ring 2 by finding points closest to it on ring 1 and ring 3 and then we take the maximum of the errors and compares that to a certain threshold, if the error is more than the threshold the newer ring is added and is flagged for further refinement and if it comes out to be lower than the threshold we still add that value but then do not refine it further (add rings around it). To start this algorithm a point at the center of the brillouin zone (gamma point) and a ring at the boundary of the brillouin zone is added initially. Similar analysis to previous case is then done over here to find a suitable value for the threshold

<img src="plots_for_read_me/radial_threshold_convergence.png" alt="Description" width="80%">

It becomes increasingly computationally expensive to run it for values of threshold below `2e-2` due to large increment in the number of rings. The number of rings remains at 35 to 45 for values around `2.1e-2` and increases to 500 for values around `1.9e-2` and upto 2000 for `1.6e-2` without much improvement over accuracy so a value of `2.1e-2` was found to be at a good balance between the accuracy and computational cost. 

Below I have attached a scatter plot of all the points obtained after adaptive refinement for V=0

<img src="plots_for_read_me/k_grid.png" alt="Description" width="80%">
It can be clearly seen how teh density of the points increases as we get closer to Dirac points. 

### Band gap
Band gap was calculated by taking the difference of the second and the third band (same as for low energy model) but this time there was no need to modify the epsilon_r value as this time we are explicitly accounting for all the electrons, the plot for it is in the `figures/Full_brillouin_zone_model/band_gap_vs_D.png` , so this time we can say that this plot was a validation for the model rather than the calibration. The two curves (from the paper and this model) agree with each other and with the experimental data to a fair extent, the remaining gap I think can either be attributed to the fact that I wasn't able to run the simulation with much finer values of radial convergence threshold or due to the lack of accounting of sigma electrons.  

### Capacitance
Everything from the low energy model can be carried here too. All the issues that were there are also here too.  Also an agreement between the two plots can be seen for $D = 0.0 V/nm$ since it carried no such problem as that for $D = 0.4 V/nm$. 
## Repository Structure
* `/Low_energy_model/` - Simulation and plotting scripts for the low energy model.
  * `/set_1_band_gap/` - Gap vs. displacement field calculations.
  * `/set_2_capacitance_curves/` - 1D profile cuts of quantum capacitance $C_{bt}(n)$.
  * `/set_3_capacitance_contour_plot/` - 2D capacitance maps across $V_t$ and $V_b$.
* `/Full_brillouin_zone_model/` - The full-zone matrix implementation, featuring the modular `blg/` subpackage (`physics.py`, `mesh.py`, `io_utils.py`).
* `/data/` - Contains data generated by running run_simulation.py
* `/figures/` - Generated plots comparing model outputs against experimental data.
* `run_simulation.py` is for running the simulation and getting the output data in the `/data/` directory
* `plot.py` is for plotting the data and saving it in `/figures/`. 


### Known Limitations
* **Capacitance Scaling:** The literature reference omitted the specific device area, so it is treated as a free parameter and adjusted to match the experimental data magnitude.
* **Low-Field Deviation:** While the overall shape of the capacitance curve is accurate, there is an unresolved discrepancy in the absolute values of the capacitance near zero displacement field (roughly $-0.9\text{ V/nm}$ to $0.9\text{ V/nm}$). This can be attributed to taking the numerical derivative of the Fermi level to find capacitance which creates a peak at n=0 and the height of this peak continues to increase the more I refine my sweep grid of n_tot due to the finite discontinuity in the Fermi level curve at n_tot=0 and then this higher peak increases the surrounding values to Gaussian smoothening.  So, essentially the more I refine my sweep grid the peak value increases which ideally should not happen is directly caused by the numerical derivative, so any other method to find the quantum capacitance which skips the numerical derivative and handles the derivative at n_tot = 0 gracefully should resolve this issue which I am yet to come up with. 

## Getting Started

### Requirements
- Python 3.12
- cupy-cuda13x
- matplotlib
- numba
- numpy
- scipy

**Note**: Parts of the low energy model and the entirety of the k_mesh grid calculation in the Full Brillouin Zone Model were accelerated using Nvidia GPU so cuda is essential to run these scripts. Feel free to clone this and write it for CPU using numpy. 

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
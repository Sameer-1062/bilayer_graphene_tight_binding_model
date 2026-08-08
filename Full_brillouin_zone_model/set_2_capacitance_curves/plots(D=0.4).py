from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d


Data = np.load("data/generated/Full_brillouin_zone_model/capacitance_vs_n(D=0.4).npz")

exp_data = np.loadtxt("data/capacitance_data/experimental_data_2.csv", delimiter=',')
curve_fit_data = np.loadtxt("data/capacitance_data/curve_fit_2.csv", delimiter=',')

n_vals = Data['n_vals']
E_F_raw = Data['fermi_levels']


dn_step = n_vals[1] - n_vals[0]
E_F_J = E_F_raw * 1.6e-19                     # convert to Joules

# Calculate derivative (d mu / d n)
dE_F_dn = np.gradient(E_F_J, n_vals)

# Physical constants from the paper
eps_0 = 8.85e-12
eps_b, eps_t = 3.9 * eps_0, 3.3 * eps_0
d_b, d_t = 310e-9, 27.5e-9
e = 1.6e-19

# Calculate area-specific capacitance (F/m^2)
d_g = (eps_0 / e**2) * dE_F_dn
denom = d_g * (eps_t * d_b + eps_b * d_t) + eps_0 * d_b * d_t
C_bt_area = d_g * eps_b * eps_t / denom            


# we explicitly set the physical area to 500 um^2.
A_t = 5.0e-10  # m^2 (which is 500 um^2)
C_s = 54.8     # Stray capacitance in fF (explicitly measured in the paper text)

# Total capacitance in fF
C_bt_fF = C_bt_area * A_t * 1e15 + C_s

dn_step = n_vals[1] - n_vals[0]
delta_n = 3e15 # m^-2 (which is 3e11 cm^-2)
sigma = delta_n / dn_step
C_bt_fF_smoothed = gaussian_filter1d(C_bt_fF, sigma)

n_cm2 = n_vals * 1e-4
n_10_12 = n_cm2 / 1e12

plt.figure(figsize=(6, 5))
plt.plot(n_10_12, C_bt_fF_smoothed, color='green', label=r'Our model')
plt.plot(exp_data[:, 0], exp_data[:, 1], color='red', label='Experiment(from paper)')
plt.plot(curve_fit_data[:, 0], curve_fit_data[:, 1], color='black', label='Curve Fit (from paper)')

plt.xlabel(r'$n$ ($10^{12}$ cm$^{-2}$)', fontsize=14)
plt.ylabel(r'$C_{bt}$ (fF)', fontsize=14)
plt.title(r'Calculated Capacitance', fontsize=14)
plt.legend()
plt.tight_layout()
plt.savefig(f"figures/Full_brillouin_zone_model/capacitance_curve_D=0.4.png", dpi=300)
print(f"Saved plot to figures/Full_brillouin_zone_model/capacitance_curve_D=0.4.png")
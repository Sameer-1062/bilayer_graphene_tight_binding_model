import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
import matplotlib

matplotlib.use('Agg')


eps_0 = 8.854e-12  # Vacuum permittivity (F/m)
eps_b_rel, eps_t_rel = 3.9, 3.3
eps_b = eps_b_rel * eps_0
eps_t = eps_t_rel * eps_0
d_b, d_t = 310e-9, 27.5e-9  # Gate dielectric thicknesses (m)
e = 1.602e-19  # Elementary charge (C)

C_b = eps_b / d_b
C_t = eps_t / d_t

# Device dimensions and stray capacitance
A_t = 5.0e-10  # m^2 (500 um^2)
C_s = 54.8     # Stray capacitance in fF

# Grid offsets for CNP/D=0 reference
V_b0 = -0.5
V_t0 = 1.9

data_file = "data/generated/low_energy_model/capacitance_contour.txt"
Data = np.loadtxt(data_file, skiprows=1)

V_b_raw = Data[:, 0]
V_t_raw = Data[:, 1]
E_F_raw = Data[:, 2]

V_b_vals = np.unique(V_b_raw)
V_t_vals = np.unique(V_t_raw)
X, Y = np.meshgrid(V_b_vals, V_t_vals)

# Construct E_F 2D grid
E_F_grid = np.zeros((len(V_t_vals), len(V_b_vals)))
for j, vt in enumerate(V_t_vals):
    for i, vb in enumerate(V_b_vals):
        mask = np.isclose(V_b_raw, vb) & np.isclose(V_t_raw, vt)
        if np.any(mask):
            E_F_grid[j, i] = E_F_raw[mask][0]
        else:
            E_F_grid[j, i] = np.nan


delta_Vb_grid = X - V_b0
delta_Vt_grid = Y - V_t0

# Total charge density n_tot (m^-2) and displacement field D (V/m or F*V/m^2)
n_tot_grid = (1.0 / e) * (C_b * delta_Vb_grid + C_t * delta_Vt_grid)
D_grid = 0.5 * (C_b * delta_Vb_grid - C_t * delta_Vt_grid)


# Smooth E_F to handle discrete numerical noise
E_F_smooth = gaussian_filter(E_F_grid, sigma=1.0)

# Compute grid spacing
dV_t = V_t_vals[1] - V_t_vals[0]
dV_b = V_b_vals[1] - V_b_vals[0]

# np.gradient along axis 0 (V_t) and axis 1 (V_b)
dEF_dVt, dEF_dVb = np.gradient(E_F_smooth, dV_t, dV_b)

# Derivative d(E_F)/dn (assuming E_F raw is in eV)
dEF_dn = (e / 2.0) * ((1.0 / C_b) * dEF_dVb + (1.0 / C_t) * dEF_dVt)

# Quantum compressibility term d_g (in meters)
d_g = (eps_0 / e) * dEF_dn
d_g = np.maximum(d_g, 0)  # Avoid unphysical negative capacitance

# Area-specific capacitance C_bt_area
denom = d_g * (eps_t * d_b + eps_b * d_t) + eps_0 * d_b * d_t
C_bt_area = d_g * eps_b * eps_t / denom            

# Total capacitance in fF
C_bt_fF = C_bt_area * A_t * 1e15 + C_s
C_bt_fF_smoothed = gaussian_filter(C_bt_fF, sigma=0.5)


fig, ax = plt.subplots(figsize=(7, 6))

c = ax.pcolormesh(X, Y, C_bt_fF_smoothed, cmap='jet', shading='auto')

# Overlay D = 0 and n_tot = 0 contours
ax.contour(X, Y, D_grid, levels=[0], colors='black', linestyles='-', linewidths=1.5)
ax.contour(X, Y, n_tot_grid, levels=[0], colors='black', linestyles='--', linewidths=1.5)

# Dummy lines for legend
ax.plot([], [], color='black', linestyle='-', linewidth=1.5, label='D = 0')
ax.plot([], [], color='black', linestyle='--', linewidth=1.5, label='n = 0 (CNP)')

ax.set_xlabel(r'$V_b$ (V)', fontsize=14)
ax.set_ylabel(r'$V_t$ (V)', fontsize=14)
ax.set_title(r'Capacitance $C_{bt}$ (fF)', fontsize=14)

cbar = fig.colorbar(c, ax=ax, pad=0.02)
cbar.set_label(r'$C_{bt}$ (fF)', rotation=270, labelpad=20, fontsize=14)

# Colorbar range clipping for contrast
c.set_clim(np.percentile(C_bt_fF_smoothed, 2), np.percentile(C_bt_fF_smoothed, 99))

plt.legend(loc='upper left')
plt.tight_layout()

output_file = 'figures/low_energy_model/capacitance_contour_plot.png'
plt.savefig(output_file, dpi=300)
print(f"Heatmap successfully saved to {output_file}")
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from scipy.interpolate import RectBivariateSpline
import matplotlib

# Use a non-interactive backend for saving the plot
matplotlib.use('Agg')

# 1. Load the data
data_file = "data/generated/Full_brillouin_zone_model/capacitance_contour.npz"
data = np.load(data_file)

V_b_vals = data['V_b_vals']
V_t_vals = data['V_t_vals']
fermi_levels_1d = data['fermi_levels']

# 2. Verify we have the correct amount of data
N_Vb = len(V_b_vals)
N_Vt = len(V_t_vals)
expected_length = N_Vb * N_Vt

if len(fermi_levels_1d) != expected_length:
    raise ValueError(
        f"Missing data! The grid needs {expected_length} values ({N_Vb} V_b * {N_Vt} V_t), "
        f"but the file only has {len(fermi_levels_1d)}."
    )

# 3. Snap the 1D list into a 2D grid
E_F_grid = fermi_levels_1d.reshape((N_Vb, N_Vt)).T

# Smooth E_F to handle discrete steps and numerical noise
E_F_smooth = gaussian_filter(E_F_grid, sigma=1.0)

# Physical constants
eps_0 = 8.85e-12
eps_b, eps_t = 3.9 * eps_0, 3.3 * eps_0
d_b, d_t = 310e-9, 27.5e-9
e = 1.6e-19

C_b = eps_b / d_b
C_t = eps_t / d_t

# Compute gradients
dV_t = V_t_vals[1] - V_t_vals[0]
dV_b = V_b_vals[1] - V_b_vals[0]

# np.gradient
dEF_dVt, dEF_dVb = np.gradient(E_F_smooth, dV_t, dV_b)

# Chain rule to isolate dE_F / dn_tot at constant D
dEF_dn = (e / 2) * ( (1/C_b)*dEF_dVb + (1/C_t)*dEF_dVt )

# Compute quantum compressibility term d_g (in meters)
d_g = (eps_0 / e) * dEF_dn

# Ensure d_g is non-negative to avoid unphysical capacitance artifacts
d_g = np.maximum(d_g, 0)

# Calculate area-specific capacitance C_bt_area
denom = d_g * (eps_t * d_b + eps_b * d_t) + eps_0 * d_b * d_t
C_bt_area = d_g * eps_b * eps_t / denom            

# Device dimensions and stray capacitance from the reference analysis
A_t = 5.0e-10  # m^2 (500 um^2)
C_s = 54.8     # Stray capacitance in fF

# Total capacitance in fF
C_bt_fF = C_bt_area * A_t * 1e15 + C_s

# Smooth final capacitance map for aesthetics
C_bt_fF_smoothed = gaussian_filter(C_bt_fF, sigma=0.5)


res_multiplier = 2

V_b_hires = np.linspace(V_b_vals.min(), V_b_vals.max(), N_Vb * res_multiplier)
V_t_hires = np.linspace(V_t_vals.min(), V_t_vals.max(), N_Vt * res_multiplier)

# Create a spline representation of the smoothed data
# Note: Z shape is (N_Vt, N_Vb), so axes must be (V_t_vals, V_b_vals)
interp_spline = RectBivariateSpline(V_t_vals, V_b_vals, C_bt_fF_smoothed)

# Evaluate the spline on the new high-res grids
C_bt_hires = interp_spline(V_t_hires, V_b_hires)

# Create high-res meshgrids for plotting
X_hires, Y_hires = np.meshgrid(V_b_hires, V_t_hires)
# ==========================================


# Plotting
fig, ax = plt.subplots(figsize=(7, 6))

# Plot using the high-resolution grid
c = ax.pcolormesh(X_hires, Y_hires, C_bt_hires, cmap='jet', shading='auto')

# Calculate D and n_tot on the NEW high-res grid (X_hires, Y_hires) analytically
V_b0 = -0.5
V_t0 = 1.9
delta_Vb_grid = X_hires - V_b0
delta_Vt_grid = Y_hires - V_t0

# Compute n_tot and D grids analytically for the contours
n_tot_grid = (eps_0 / e) * ((eps_b * delta_Vb_grid) / d_b + (eps_t * delta_Vt_grid) / d_t)
D_grid = 0.5 * eps_0 * ((eps_b * delta_Vb_grid) / d_b - (eps_t * delta_Vt_grid) / d_t)

# Draw D = 0 contour (solid black)
ax.contour(X_hires, Y_hires, D_grid, levels=[0], colors='black', linestyles='-', linewidths=1.5)
# Draw n_tot = 0 contour (dashed black)
ax.contour(X_hires, Y_hires, n_tot_grid, levels=[0], colors='black', linestyles='--', linewidths=1.5)

# Add dummy plots for legend to capture the contour lines
ax.plot([], [], color='black', linestyle='-', linewidth=1.5, label='D = 0')
ax.plot([], [], color='black', linestyle='--', linewidth=1.5, label='n = 0 (CNP)')

ax.set_xlabel(r'$V_b$ (V)', fontsize=14)
ax.set_ylabel(r'$V_t$ (V)', fontsize=14)
ax.set_title(r'Capacitance $C_{bt}$ (fF)', fontsize=14)

ax.set_ylim(-2.3, 3.0)

# Colorbar matching the style
cbar = fig.colorbar(c, ax=ax, pad=0.02)
cbar.set_label(r'$C_{bt}$ (fF)', rotation=270, labelpad=20, fontsize=14)

# Force the colorbar to only cover the realistic range if there are extreme outliers
c.set_clim(np.percentile(C_bt_hires, 2), np.percentile(C_bt_hires, 99))

plt.legend(loc='upper left')
plt.tight_layout()

# Save the output
output_file = 'figures/Full_brillouin_zone_model/capacitance_contour_plot.png'
plt.savefig(output_file, dpi=300)
print(f"High-resolution heatmap successfully saved to {output_file}")
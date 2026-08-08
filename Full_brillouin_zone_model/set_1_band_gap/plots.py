import numpy as np
import matplotlib.pyplot as plt

red_curve = np.genfromtxt("data/band_gap_data/red_curve.csv", delimiter=",")
black_curve = np.genfromtxt("data/band_gap_data/black_curve.csv", delimiter=",")
exp_data = np.genfromtxt("data/band_gap_data/exp_data.csv", delimiter=",")
exp_data[:, 0] = exp_data[:, 0]  # Convert x-axis to nm

plt.plot(exp_data[0, 0], exp_data[0, 1], color="green", label="Experimental data")
plt.plot(exp_data[1:4, 0], exp_data[1:4, 1], '-o' ,color="green")
plt.plot(exp_data[4:7, 0], exp_data[4:7, 1], '-o' ,color="green")
plt.plot(exp_data[7:10, 0], exp_data[7:10, 1], '-o' ,color="green")
plt.plot(exp_data[10:13, 0], exp_data[10:13, 1], '-o' ,color="green")
plt.plot(exp_data[13:16, 0], exp_data[13:16, 1], '-o' ,color="green")
plt.plot(exp_data[16:19, 0], exp_data[16:19, 1], '-o' ,color="green")     

data = np.load("data/generated/Full_brillouin_zone_model/band_gap_vs_D.npz")
D_vals = data["D_vals"]/1e9  # Convert from V/m to V/nm
band2_max = data["E2_max_vals"]
band3_min = data["E3_min_vals"]

band_gap = (band3_min - band2_max)*1000  # Convert from eV to meV


plt.plot(red_curve[:, 0], red_curve[:, 1], label="DFT calculation (from paper)", color="red")
plt.plot(black_curve[:, 0], black_curve[:, 1], label="Self-consistent tight-binding (from paper)", color="black")
plt.plot(D_vals, band_gap, label="Full brillouin zone model (our model)", color="blue")
plt.xlabel("Displacement field ($V/nm^{-1}$)")
plt.ylabel("Band gap (meV)")
plt.title("Band gap vs Displacement field")
plt.legend()
plt.savefig("figures/Full_brillouin_zone_model/band_gap_vs_D.png", dpi=300)
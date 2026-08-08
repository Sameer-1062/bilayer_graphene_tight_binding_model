import numpy as np
import matplotlib.pyplot as plt

Data=np.loadtxt('data/generated/low_energy_model/band_gap_vs_D.txt', skiprows=1)
red_curve = np.genfromtxt("data/band_gap_data/red_curve.csv", delimiter=",")
black_curve = np.genfromtxt("data/band_gap_data/black_curve.csv", delimiter=",")
exp_data = np.genfromtxt("data/band_gap_data/exp_data.csv", delimiter=",")
exp_data[:, 0] = exp_data[:, 0] * 1e9  # Convert x-axis to nm

plt.plot(exp_data[0, 0], exp_data[0, 1], color="green", label="Experimental data")
plt.plot(exp_data[1:4, 0], exp_data[1:4, 1], '-o' ,color="green")
plt.plot(exp_data[4:7, 0], exp_data[4:7, 1], '-o' ,color="green")
plt.plot(exp_data[7:10, 0], exp_data[7:10, 1], '-o' ,color="green")
plt.plot(exp_data[10:13, 0], exp_data[10:13, 1], '-o' ,color="green")
plt.plot(exp_data[13:16, 0], exp_data[13:16, 1], '-o' ,color="green")
plt.plot(exp_data[16:19, 0], exp_data[16:19, 1], '-o' ,color="green")   



D_vals = Data[:, 0]
band_gaps = (Data[:, 2]-Data[:, 1])

plt.plot(D_vals, band_gaps * 1000, linestyle='-',label = "Low energy tight binding (Our model)" ,color='b')
plt.plot(red_curve[:, 0] * 1e9, red_curve[:, 1], label="DFT calculation (From paper)", color="red")
plt.plot(black_curve[:, 0] * 1e9, black_curve[:, 1], label="Self-consistent tight-binding (From paper)", color="black")
plt.title('Band Gap vs Interlayer Potential Difference D', fontsize=16)
plt.xlabel('Interlayer Potential Difference D (V/m)', fontsize=14)
plt.ylabel('Band Gap (meV)', fontsize=14)
plt.legend()
plt.savefig('figures/low_energy_model/band_gap_vs_D.png', dpi=300)
plt.show()
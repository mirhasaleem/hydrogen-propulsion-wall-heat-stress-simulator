"""
Plotting utilities for simulation results
"""
import matplotlib.pyplot as plt
import numpy as np
import os

def plot_all(temp_history, stress_history, grid, time, material, config):
    results_dir = config.results_dir
    # 1. Temperature vs thickness (snapshots)
    plt.figure()
    for t_idx in np.linspace(0, len(time)-1, 5, dtype=int):
        plt.plot(grid, temp_history[t_idx], label=f't={time[t_idx]:.2f}s')
    plt.xlabel('Wall Thickness [m]')
    plt.ylabel('Temperature [K]')
    plt.title(f'Temperature Profile ({material.name})')
    plt.legend()
    plt.savefig(os.path.join(results_dir, f"temp_vs_thickness_{material.name}.png"))
    plt.close()

    # 2. Surface temperature vs time
    plt.figure()
    plt.plot(time, temp_history[:, -1])
    plt.xlabel('Time [s]')
    plt.ylabel('Outer Surface Temperature [K]')
    plt.title(f'Surface Temperature ({material.name})')
    plt.savefig(os.path.join(results_dir, f"surface_temp_vs_time_{material.name}.png"))
    plt.close()

    # 3. Max stress vs time
    plt.figure()
    plt.plot(time, np.max(stress_history, axis=1))
    plt.xlabel('Time [s]')
    plt.ylabel('Max Thermal Stress [Pa]')
    plt.title(f'Max Stress Evolution ({material.name})')
    plt.savefig(os.path.join(results_dir, f"max_stress_vs_time_{material.name}.png"))
    plt.close()

    # 4. Stress distribution (final time)
    plt.figure()
    plt.plot(grid, stress_history[-1])
    plt.xlabel('Wall Thickness [m]')
    plt.ylabel('Thermal Stress [Pa]')
    plt.title(f'Thermal Stress Distribution ({material.name})')
    plt.savefig(os.path.join(results_dir, f"stress_distribution_{material.name}.png"))
    plt.close()

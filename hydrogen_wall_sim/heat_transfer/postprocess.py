"""
Postprocessing utilities for simulation results
"""
import numpy as np
import os
from utils import io

def save_all_results(temp_history, stress_history, grid, time, material, config):
    results_dir = config.results_dir
    np.save(os.path.join(results_dir, f"temperature_{material.name}.npy"), temp_history)
    np.save(os.path.join(results_dir, f"stress_{material.name}.npy"), stress_history)
    np.save(os.path.join(results_dir, "grid.npy"), grid)
    np.save(os.path.join(results_dir, "time.npy"), time)
    io.save_csv(os.path.join(results_dir, f"surface_temperature_{material.name}.csv"), time, temp_history[:, -1])
    io.save_csv(os.path.join(results_dir, f"max_stress_{material.name}.csv"), time, np.max(stress_history, axis=1))

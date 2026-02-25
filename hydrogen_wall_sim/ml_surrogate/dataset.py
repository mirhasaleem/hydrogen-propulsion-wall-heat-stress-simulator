"""
Dataset generation for ML surrogate model
"""
import numpy as np
import pandas as pd
from ..materials import aluminum, inconel, composite
from ..heat_transfer import solver
from ..config import SimulationConfig
import os

def generate_dataset(n_samples=100, save_path=None):
    # Parameter ranges
    T_flame_range = [2800, 3500]
    h_cool_range = [500, 2000]
    L_range = [0.005, 0.02]
    materials = [aluminum.AluminumAlloy(), inconel.Inconel(), composite.CarbonComposite()]
    material_names = ['aluminum', 'inconel', 'composite']
    data = []
    for i in range(n_samples):
        T_flame = np.random.uniform(*T_flame_range)
        h_cool = np.random.uniform(*h_cool_range)
        L = np.random.uniform(*L_range)
        mat_idx = np.random.randint(0, 3)
        mat = materials[mat_idx]
        config = SimulationConfig()
        config.T_flame = T_flame
        config.h_cool = h_cool
        config.L = L
        config.material = material_names[mat_idx]
        temp_history, grid, time = solver.run_simulation(config, mat)
        max_temp = np.max(temp_history)
        max_stress = np.max(mat.E * mat.alpha_th * (temp_history - config.T_ref) / (1 - mat.nu))
        data.append([T_flame, h_cool, L, material_names[mat_idx], max_temp, max_stress])
    df = pd.DataFrame(data, columns=['T_flame', 'h_cool', 'L', 'material', 'max_temp', 'max_stress'])
    if save_path:
        df.to_csv(save_path, index=False)
    return df

if __name__ == "__main__":
    # Save dataset to results directory
    results_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")
    os.makedirs(results_dir, exist_ok=True)
    save_path = os.path.join(results_dir, "ml_surrogate_dataset.csv")
    print(f"Generating ML surrogate dataset at {save_path} (this may take a while)...")
    df = generate_dataset(n_samples=100, save_path=save_path)
    print(f"Dataset saved: {save_path} ({len(df)} samples)")

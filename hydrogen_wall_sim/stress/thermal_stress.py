"""
Thermal stress calculation for wall
"""
import numpy as np

def compute_stress(temp_history, material, config):
    # σ = E α_th (T - T_ref) / (1 - ν)
    E = material.E
    alpha_th = material.alpha_th
    nu = material.nu
    T_ref = config.T_ref
    stress_history = E * alpha_th * (temp_history - T_ref) / (1 - nu)
    # Cap at yield strength
    stress_history = np.clip(stress_history, -material.sigma_yield, material.sigma_yield)
    return stress_history

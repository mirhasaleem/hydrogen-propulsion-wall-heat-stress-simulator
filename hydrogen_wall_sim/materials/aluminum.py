"""
Aluminum Alloy material properties for Hydrogen Wall Simulator
"""
import numpy as np

class AluminumAlloy:
    def __init__(self):
        self.name = 'Aluminum Alloy'
        self.rho = 2700  # kg/m^3
        self.E = 70e9    # Pa
        self.nu = 0.33   # Poisson's ratio
        self.alpha_th = 23e-6  # 1/K
        self.sigma_yield = 250e6  # Pa

    def k(self, T):
        # Thermal conductivity [W/m-K], decreases with T
        return 237 - 0.05 * (T - 300)

    def cp(self, T):
        # Specific heat [J/kg-K], increases with T
        return 900 + 0.1 * (T - 300)

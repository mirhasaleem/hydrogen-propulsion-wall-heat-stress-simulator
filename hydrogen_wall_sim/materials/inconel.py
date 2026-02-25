"""
Inconel (Nickel-based superalloy) material properties for Hydrogen Wall Simulator
"""
import numpy as np

class Inconel:
    def __init__(self):
        self.name = 'Inconel'
        self.rho = 8470  # kg/m^3
        self.E = 205e9   # Pa
        self.nu = 0.29   # Poisson's ratio
        self.alpha_th = 13e-6  # 1/K
        self.sigma_yield = 720e6  # Pa

    def k(self, T):
        # Thermal conductivity [W/m-K], weakly decreases with T
        return 15 - 0.002 * (T - 300)

    def cp(self, T):
        # Specific heat [J/kg-K], increases with T
        return 435 + 0.05 * (T - 300)

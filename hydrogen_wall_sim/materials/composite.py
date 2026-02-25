"""
Carbon Composite material properties for Hydrogen Wall Simulator
"""
import numpy as np

class CarbonComposite:
    def __init__(self):
        self.name = 'Carbon Composite'
        self.rho = 1600  # kg/m^3
        self.E = 120e9   # Pa
        self.nu = 0.18   # Poisson's ratio
        self.alpha_th = 4e-6  # 1/K
        self.sigma_yield = 400e6  # Pa

    def k(self, T):
        # Effective isotropic thermal conductivity [W/m-K]
        return 30 - 0.01 * (T - 300)

    def cp(self, T):
        # Specific heat [J/kg-K], increases with T
        return 710 + 0.08 * (T - 300)

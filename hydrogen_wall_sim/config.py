"""
Simulation configuration for Hydrogen Wall Simulator
"""
import os

class SimulationConfig:
    def __init__(self):
        # Geometry
        self.L = 0.01  # Wall thickness [m]
        self.nx = 200  # Number of spatial nodes

        # Time
        self.t_total = 5.0  # Total simulation time [s]
        self.dt = 0.002  # Time step [s]

        # Boundary conditions
        self.T_flame = 3200.0  # Inner wall temperature [K]
        self.h_cool = 800.0    # Outer wall convective cooling coefficient [W/m^2-K]
        self.T_coolant = 300.0 # Coolant temperature [K]

        # Material
        self.material = 'inconel'  # Options: 'aluminum', 'inconel', 'composite'

        # Output
        self.results_dir = os.path.join(os.path.dirname(__file__), 'results')
        if not os.path.exists(self.results_dir):
            os.makedirs(self.results_dir)
        self.save_interval = 10  # Save every N time steps
        self.T_ref = 300.0  # Reference temperature for stress [K]

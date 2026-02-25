"""
Main entry point for Hydrogen Combustion Chamber Wall Thermal–Stress Simulator
"""

from config import SimulationConfig
from materials import aluminum, inconel, composite
from heat_transfer import solver, postprocess
from stress import thermal_stress
from utils import plotting, io
import os


def main():
    # Load simulation configuration
    config = SimulationConfig()

    # Select material model
    materials = {
        'aluminum': aluminum.AluminumAlloy(),
        'inconel': inconel.Inconel(),
        'composite': composite.CarbonComposite()
    }
    material = materials[config.material]

    # Run heat transfer simulation
    temp_history, grid, time = solver.run_simulation(config, material)

    # Compute thermal stress
    stress_history = thermal_stress.compute_stress(temp_history, material, config)

    # Postprocess and save results
    postprocess.save_all_results(temp_history, stress_history, grid, time, material, config)
    plotting.plot_all(temp_history, stress_history, grid, time, material, config)

    print(f"Simulation complete. Results saved in {os.path.abspath(config.results_dir)}")

if __name__ == "__main__":
    main()

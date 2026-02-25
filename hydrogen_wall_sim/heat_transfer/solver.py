"""
Crank–Nicolson solver for transient 1D heat conduction with temperature-dependent properties
"""
import numpy as np
from .grid import create_grid
from .boundary_conditions import apply_inner_bc, apply_outer_bc


def run_simulation(config, material):
    x, dx = create_grid(config.L, config.nx)
    nt = int(config.t_total / config.dt) + 1
    T = np.ones(config.nx) * config.T_coolant
    temp_history = np.zeros((nt, config.nx))
    time = np.linspace(0, config.t_total, nt)

    for n in range(nt):
        T_old = T.copy()
        # Compute properties at current T
        k = material.k(T)
        cp = material.cp(T)
        alpha = k / (material.rho * cp)
        r = alpha * config.dt / (dx ** 2)

        # Build tridiagonal matrix for Crank–Nicolson
        A = np.zeros((config.nx, config.nx))
        b = np.zeros(config.nx)
        for i in range(1, config.nx - 1):
            A[i, i - 1] = -0.5 * r[i]
            A[i, i] = 1 + r[i]
            A[i, i + 1] = -0.5 * r[i]
            b[i] = (0.5 * r[i] * T_old[i - 1] + (1 - r[i]) * T_old[i] + 0.5 * r[i] * T_old[i + 1])
        # Boundary conditions
        A[0, 0] = 1.0
        b[0] = config.T_flame
        # Outer wall (ghost node for convection)
        kL = material.k(T_old[-1])
        h = config.h_cool
        A[-1, -1] = 1 + kL / dx / h
        A[-1, -2] = -kL / dx / h
        b[-1] = config.T_coolant
        # Solve
        T = np.linalg.solve(A, b)
        # Store
        temp_history[n, :] = T
        if n % config.save_interval == 0:
            print(f"Time {time[n]:.3f}s: Max T = {T.max():.1f} K, Min T = {T.min():.1f} K")
    return temp_history, x, time

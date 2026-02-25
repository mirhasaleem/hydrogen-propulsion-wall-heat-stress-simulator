"""
Grid generation for 1D wall
"""
import numpy as np

def create_grid(L, nx):
    dx = L / (nx - 1)
    x = np.linspace(0, L, nx)
    return x, dx

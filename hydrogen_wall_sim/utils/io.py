"""
I/O utilities for simulation results
"""
import numpy as np

def save_csv(filename, x, y):
    data = np.column_stack((x, y))
    np.savetxt(filename, data, delimiter=",", header="x,y", comments='')

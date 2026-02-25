"""
Boundary condition utilities for wall simulation
"""
def apply_inner_bc(T, T_flame):
    # Dirichlet at x=0
    T[0] = T_flame
    return T

def apply_outer_bc(T, k, dx, h_cool, T_coolant):
    # Convective BC at x=L using ghost node
    # -k (T_N - T_{N-1})/dx = h (T_N - T_coolant)
    # T_N = (k*T_{N-1}/dx + h*T_coolant) / (k/dx + h)
    T[-1] = (k * T[-2] / dx + h_cool * T_coolant) / (k / dx + h_cool)
    return T

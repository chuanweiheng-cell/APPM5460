#%% Imports and path set up

import os
import sys
from pathlib import Path


import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_bvp
import time

from parameters import (
    L, c0, cs, phi_0, phi_L,
    D_H, D_Na, D_Cl, D_OH,
    z_H, z_Na, z_Cl, z_OH,
    eps_0, eps_r, permittivity,
    k,
    Faraday,
    R_gas,
    Temp,
    EPS,
    make_plots,
    plot_style
)

plt.rcParams.update(plot_style)


#%% Characteristic scales and dimensionless groups

D = np.array([D_H, D_Na, D_OH, D_Cl])
Z = np.array([z_H, z_Na, z_OH, z_Cl])

# Characteristic length
L_star = L                           # [=] m

# Characteristic concentration
C_star = max(c0, cs)                 # [=] mol/m^3

# Characteristic diffusion 
D_star = np.max(D)                   # [=] m^2/s

# Characteristic time scale
tau = L_star ** 2 / D_star           # [=] s

# Characteristic flux
J_star = D_star * C_star / L_star    # [=] mol/(m^2 s)

# Characteristic current density
I_star = Faraday * J_star            # [=] A/m^2

# Characteristic electric potential
phi_star = R_gas * Temp / Faraday    # [=] V
grad_phi_star = phi_star / L_star    # [=] V/m

# Dimensionless diffusivities
d = D / D_star
d_H, d_Na, d_OH, d_Cl = d

# Non-dimensionalized boundary reservoir conditions
c0_hat = c0 / C_star
cs_hat = cs / C_star

# Non-dimensionalized applied potentials
psi_0_hat = phi_0 / phi_star
psi_L_hat = phi_L / phi_star

# Damkohler number
Da = k * C_star * tau
Da = 1e6 # artificial Damkohler number

# Debye length
lambda_Debye = np.sqrt(permittivity * R_gas * Temp / (Faraday ** 2 * C_star))  # [=] m
lambda_Debye = L * 1e-2  # artificial debye length

# Ratio
kappa = lambda_Debye / L_star

if __name__ == '__main__':
    
    print("Characteristic length:", L_star, 'm')
    print("Characteristic concentration:", C_star, 'mol/m^3')
    print("Characteristic diffusivity:", D_star, 'm^2/s')
    print("Characteristic time:", tau, 's')
    print("Characteristic flux:", J_star, 'mol/(m^2 s)')
    print("Thermal voltage:", phi_star, 'V')
    print("Voltage difference across boundary:", np.abs(phi_0 - phi_L)), 'V'
    print("Dimensionless diffusivities:", f'd_H={d_H:.2f}, d_Na={d_Na:.2f}, d_OH={d_OH:.2f}, d_Cl={d_Cl:.2f}')
    print("Damkohler number:", f'{Da:.2e}')
    print("Debye length:", f'{lambda_Debye:.2e} m')
    print("Kappa = Debye length / L:", f'{kappa:.2e}')


#%% Load and reconstruct the stationary solution

from scipy.interpolate import CubicHermiteSpline

load_path = Path(__file__).resolve().parent / 'data' / 'stationary_pnp_solution.npz'

with np.load(load_path) as data:

    x_eq = data['x']
    Y_eq = data['Y']
    dY_eq = data['dY_dx']

print(f'Data successfully loaded from: {load_path}')

# Reconstruct the continuous stationary solution
sol_eq = CubicHermiteSpline(
    x_eq,
    Y_eq,
    dY_eq,
    axis=1,
    extrapolate=False
)


#%% Define the first-order spectral eigenvalue problem

def linearized_pnp_ode(x, Y, p, C_eq, phi_eq, Da):

    # Unknown eigenvalue
    lmbd = p[0]

    # Eigenfunctions and their spatial derivatives
    (C_H, C_Na, C_OH, C_Cl,
     d_C_H, d_C_Na, d_C_OH, d_C_Cl,
     phi, d_phi) = Y

    # Stationary concentration profiles and their derivatives
    (C_H_eq, C_Na_eq, C_OH_eq, C_Cl_eq,
     d_C_H_eq, d_C_Na_eq, d_C_OH_eq, d_C_Cl_eq) = C_eq

    # Stationary potential and its derivatives
    (phi_eq, d_phi_eq, d2_phi_eq) = phi_eq

    # Linearized reaction kinetics
    R_H = R_OH = -Da * (C_H_eq*C_OH + C_H*C_OH_eq)

    # Linearized Poisson equation
    sum_ZC = z_H*C_H + z_Na*C_Na + z_OH*C_OH + z_Cl*C_Cl

    d2_phi = -(1.0 / kappa**2) * sum_ZC

    # Spectral ionic transport equations
    d2_C_H = (
        lmbd/d_H * C_H
        - z_H * (
            d_C_H*d_phi_eq
            + C_H*d2_phi_eq
            + d_C_H_eq*d_phi
            + C_H_eq*d2_phi
        )
        - R_H/d_H
    )

    d2_C_Na = (
        lmbd/d_Na * C_Na
        - z_Na * (
            d_C_Na*d_phi_eq
            + C_Na*d2_phi_eq
            + d_C_Na_eq*d_phi
            + C_Na_eq*d2_phi
        )
    )

    d2_C_OH = (
        lmbd/d_OH * C_OH
        - z_OH * (
            d_C_OH*d_phi_eq
            + C_OH*d2_phi_eq
            + d_C_OH_eq*d_phi
            + C_OH_eq*d2_phi
        )
        - R_OH/d_OH
    )

    d2_C_Cl = (
        lmbd/d_Cl * C_Cl
        - z_Cl * (
            d_C_Cl*d_phi_eq
            + C_Cl*d2_phi_eq
            + d_C_Cl_eq*d_phi
            + C_Cl_eq*d2_phi
        )
    )

    # Pack the first-order governing equations
    dY_dx = np.vstack([
        d_C_H,
        d_C_Na,
        d_C_OH,
        d_C_Cl,
        d2_C_H,
        d2_C_Na,
        d2_C_OH,
        d2_C_Cl,
        d_phi,
        d2_phi
    ])

    return dY_dx




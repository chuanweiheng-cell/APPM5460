#%% Imports and path set up

import os
import sys
from pathlib import Path

# PROJECT_ROOT = Path(__file__).resolve().parents[1]

# os.chdir(PROJECT_ROOT)

# if str(PROJECT_ROOT) not in sys.path:
#     sys.path.insert(0, str(PROJECT_ROOT))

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

#%% Toggle controls
plot = False
save_data = True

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


#%% Define the system of ODEs for the steady-state PNP equations

def pnp_ode(x, Y, Da):
    (C_H, C_Na, C_OH, C_Cl, J_H, J_Na, J_OH, J_Cl, psi, grad_psi) = Y
    
    # Compute the gradients of the concentrations using the Nernst-Planck equations
    grad_C_H  = -(z_H  * C_H  * grad_psi + J_H  / d_H)
    grad_C_Na = -(z_Na * C_Na * grad_psi + J_Na / d_Na)
    grad_C_OH = -(z_OH * C_OH * grad_psi + J_OH / d_OH)
    grad_C_Cl = -(z_Cl * C_Cl * grad_psi + J_Cl / d_Cl)
    
    # Reaction rate
    R = Da * C_H * C_OH
    
    # Compute the divergence of the fluxes using the reaction terms
    div_J_H  = -R
    div_J_Na = np.zeros_like(x)
    div_J_OH = -R        
    div_J_Cl = np.zeros_like(x)
    
    # Compute the Laplacian of the electric potential using the Poisson equation
    sum_ZC = z_H * C_H + z_Na * C_Na + z_OH * C_OH + z_Cl * C_Cl
    laplace_psi = -(1.0 / kappa ** 2) * sum_ZC 
    
    dY_dx = np.vstack((
        grad_C_H,
        grad_C_Na,
        grad_C_OH,
        grad_C_Cl,
        div_J_H,
        div_J_Na,
        div_J_OH,
        div_J_Cl,
        grad_psi,
        laplace_psi
        ))
    
    return dY_dx
        

#%% Boundary conditions for the steady-state PNP equations

def pnp_bc(Y0, YL):
    (C_H0, C_Na0, C_OH0, C_Cl0, J_H0, J_Na0, J_OH0, J_Cl0, psi0, grad_psi0) = Y0
    (C_HL, C_NaL, C_OHL, C_ClL, J_HL, J_NaL, J_OHL, J_ClL, psiL, grad_psiL) = YL
    
    # Boundary conditions at x=0
    bc_left = [
        C_H0  - c0_hat,
        C_Na0 - cs_hat,
        C_OH0,
        C_Cl0 - c0_hat - cs_hat,
        psi0 - psi_0_hat
    ]
    
    # Boundary conditions at x=L
    bc_right = [
        C_HL,
        C_NaL - c0_hat,
        C_OHL - c0_hat,
        C_ClL,
        psiL - psi_L_hat
    ]
    
    return np.array(bc_left + bc_right)


#%% Jacobian of the steady-state PNP equations

def pnp_jac(x, Y, Da):

    (
        C_H,
        C_Na,
        C_OH,
        C_Cl,
        J_H,
        J_Na,
        J_OH,
        J_Cl,
        psi,
        grad_psi
    ) = Y

    # Number of spatial mesh points
    m = x.size

    # ---------------------------------------------------------
    # Initialize Jacobian
    # ---------------------------------------------------------
    #
    # Shape:
    #
    #     (number of equations,
    #      number of state variables,
    #      number of mesh points)
    #
    # Here:
    #
    #     df_dY.shape = (10, 10, m)
    #
    # df_dY[i, j, q] means:
    #
    #     partial f_i / partial Y_j
    #
    # evaluated at mesh point q.

    df_dY = np.zeros((10, 10, m))

    # ---------------------------------------------------------
    # Equation 0:
    #
    # dC_H/dx
    #
    #     = -(z_H C_H grad_psi + J_H/d_H)
    # ---------------------------------------------------------

    df_dY[0, 0] = -z_H * grad_psi
    df_dY[0, 4] = -1.0 / d_H
    df_dY[0, 9] = -z_H * C_H

    # ---------------------------------------------------------
    # Equation 1:
    #
    # dC_Na/dx
    #
    #     = -(z_Na C_Na grad_psi + J_Na/d_Na)
    # ---------------------------------------------------------

    df_dY[1, 1] = -z_Na * grad_psi
    df_dY[1, 5] = -1.0 / d_Na
    df_dY[1, 9] = -z_Na * C_Na

    # ---------------------------------------------------------
    # Equation 2:
    #
    # dC_OH/dx
    #
    #     = -(z_OH C_OH grad_psi + J_OH/d_OH)
    # ---------------------------------------------------------

    df_dY[2, 2] = -z_OH * grad_psi
    df_dY[2, 6] = -1.0 / d_OH
    df_dY[2, 9] = -z_OH * C_OH

    # ---------------------------------------------------------
    # Equation 3:
    #
    # dC_Cl/dx
    #
    #     = -(z_Cl C_Cl grad_psi + J_Cl/d_Cl)
    # ---------------------------------------------------------

    df_dY[3, 3] = -z_Cl * grad_psi
    df_dY[3, 7] = -1.0 / d_Cl
    df_dY[3, 9] = -z_Cl * C_Cl

    # ---------------------------------------------------------
    # Equation 4:
    #
    # dJ_H/dx
    #
    #     = -Da C_H C_OH
    # ---------------------------------------------------------

    df_dY[4, 0] = -Da * C_OH
    df_dY[4, 2] = -Da * C_H

    # ---------------------------------------------------------
    # Equation 5:
    #
    # dJ_Na/dx = 0
    #
    # All derivatives are zero.
    # ---------------------------------------------------------

    # ---------------------------------------------------------
    # Equation 6:
    #
    # dJ_OH/dx
    #
    #     = -Da C_H C_OH
    # ---------------------------------------------------------

    df_dY[6, 0] = -Da * C_OH
    df_dY[6, 2] = -Da * C_H

    # ---------------------------------------------------------
    # Equation 7:
    #
    # dJ_Cl/dx = 0
    #
    # All derivatives are zero.
    # ---------------------------------------------------------

    # ---------------------------------------------------------
    # Equation 8:
    #
    # dpsi/dx = grad_psi
    # ---------------------------------------------------------

    df_dY[8, 9] = 1.0

    # ---------------------------------------------------------
    # Equation 9:
    #
    # d(grad_psi)/dx
    #
    #     = -(L/lambda_Debye)^2
    #       (z_H C_H
    #        + z_Na C_Na
    #        + z_OH C_OH
    #        + z_Cl C_Cl)
    # ---------------------------------------------------------

    poisson_factor = 1.0 / kappa ** 2

    df_dY[9, 0] = -poisson_factor * z_H
    df_dY[9, 1] = -poisson_factor * z_Na
    df_dY[9, 2] = -poisson_factor * z_OH
    df_dY[9, 3] = -poisson_factor * z_Cl

    return df_dY


#%% Jacobian of the boundary conditions

def pnp_bc_jac(Y0, YL):

    # ---------------------------------------------------------
    # Jacobian with respect to the left-boundary state Y0
    # ---------------------------------------------------------

    dbc_dY0 = np.zeros((10, 10))

    # Left-boundary residuals:
    #
    # bc[0] = C_H0  - c0_hat
    # bc[1] = C_Na0 - cs_hat
    # bc[2] = C_OH0
    # bc[3] = C_Cl0 - c0_hat - cs_hat
    # bc[4] = psi0 - psi_0_hat

    dbc_dY0[0, 0] = 1.0
    dbc_dY0[1, 1] = 1.0
    dbc_dY0[2, 2] = 1.0
    dbc_dY0[3, 3] = 1.0
    dbc_dY0[4, 8] = 1.0

    # ---------------------------------------------------------
    # Jacobian with respect to the right-boundary state YL
    # ---------------------------------------------------------

    dbc_dYL = np.zeros((10, 10))

    # Right-boundary residuals:
    #
    # bc[5] = C_HL
    # bc[6] = C_NaL - c0_hat
    # bc[7] = C_OHL - c0_hat
    # bc[8] = C_ClL
    # bc[9] = psiL - psi_L_hat

    dbc_dYL[5, 0] = 1.0
    dbc_dYL[6, 1] = 1.0
    dbc_dYL[7, 2] = 1.0
    dbc_dYL[8, 3] = 1.0
    dbc_dYL[9, 8] = 1.0

    return dbc_dY0, dbc_dYL


#%% JAX verification of ODE Jacobian

import os
os.environ['JAX_PLATFORMS'] = 'cpu'
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp


def pnp_rhs_point_jax(Y, Da):

    C_H, C_Na, C_OH, C_Cl, J_H, J_Na, J_OH, J_Cl, psi, grad_psi = Y

    R = Da * C_H * C_OH

    rho = (
        z_H * C_H
        + z_Na * C_Na
        + z_OH * C_OH
        + z_Cl * C_Cl
    )

    return jnp.array([
        -(z_H * C_H * grad_psi + J_H / d_H),
        -(z_Na * C_Na * grad_psi + J_Na / d_Na),
        -(z_OH * C_OH * grad_psi + J_OH / d_OH),
        -(z_Cl * C_Cl * grad_psi + J_Cl / d_Cl),
        -R,
        0.0,
        -R,
        0.0,
        grad_psi,
        -(1.0 / kappa ** 2) * rho
    ])


if __name__ == '__main__':

    # Representative test state
    Y_test = np.array([
        0.8,       # C_H
        0.3,       # C_Na
        0.2,       # C_OH
        0.9,       # C_Cl
        1.0,       # J_H
        0.1,       # J_Na
        -0.5,      # J_OH
        0.05,      # J_Cl
        -5.0,      # psi
        -10.0      # grad_psi
    ])

    # JAX automatic Jacobian
    jac_auto = jax.jacfwd(pnp_rhs_point_jax, argnums=0)

    J_jax = np.array(
        jac_auto(jnp.array(Y_test), Da)
    )

    # Your analytical Jacobian expects:
    #
    # Y.shape = (10, number of mesh points)
    #
    # so make this a one-point mesh.
    x_test = np.array([0.5])
    Y_test_2D = Y_test[:, None]

    J_analytic = pnp_jac(
        x_test,
        Y_test_2D,
        Da
    )[:, :, 0]

    # Compare
    jac_error = np.max(
        np.abs(J_analytic - J_jax)
    )

    print('\nJacobian verification:')
    print(f'Maximum absolute difference = {jac_error:.3e}')
    
    
#%% Spatial mesh

x_left_mesh = np.linspace(0.0, 0.05, 500)
x_bulk_left = np.linspace(0.05, 0.4, 300)

x_front = np.linspace(0.4, 0.6, 800)

x_bulk_right = np.linspace(0.6, 0.95, 300)
x_right_mesh = np.linspace(0.95, 1.0, 500)

x = np.unique(np.concatenate((
    x_left_mesh,
    x_bulk_left,
    x_front,
    x_bulk_right,
    x_right_mesh
)))

if __name__ == '__main__':
    print('\nInitial mesh:')
    print(f'Number of nodes: {x.size}')
    print(f'Minimum spacing: {np.min(np.diff(x)):.2e}')
    print(f'Maximum spacing: {np.max(np.diff(x)):.2e}')
    

#Max solve_BVP nodes
max_nodes = 1_000_000

#%% Initial guess for the solution

Y_guess = np.zeros((10, x.size))

# Concentration guesses
C_H_guess = c0_hat * (1.0 - x)

C_Na_guess = (cs_hat + (c0_hat - cs_hat) * x)

C_OH_guess = c0_hat * x

C_Cl_0_hat = -(z_H * c0_hat + z_Na * cs_hat) / z_Cl

C_Cl_L_hat = -(z_Na * c0_hat + z_OH * c0_hat) / z_Cl

C_Cl_guess = (C_Cl_0_hat + (C_Cl_L_hat - C_Cl_0_hat) * x)

Y_guess[0] = C_H_guess   
Y_guess[1] = C_Na_guess  
Y_guess[2] = C_OH_guess  
Y_guess[3] = C_Cl_guess  

# Flux guesses

grad_C_H_guess = -c0_hat

grad_C_Na_guess = (c0_hat - cs_hat)

grad_C_OH_guess = c0_hat

grad_C_Cl_guess = (C_Cl_L_hat - C_Cl_0_hat)

grad_psi_guess = (psi_L_hat - psi_0_hat)

J_H_guess  = -d_H  * (grad_C_H_guess  + z_H  * C_H_guess  * grad_psi_guess)

J_Na_guess = -d_Na * (grad_C_Na_guess + z_Na * C_Na_guess * grad_psi_guess)

J_OH_guess = -d_OH * (grad_C_OH_guess + z_OH * C_OH_guess * grad_psi_guess)

J_Cl_guess = -d_Cl * (grad_C_Cl_guess + z_Cl * C_Cl_guess * grad_psi_guess)

Y_guess[4] = J_H_guess
Y_guess[5] = J_Na_guess
Y_guess[6] = J_OH_guess
Y_guess[7] = J_Cl_guess

# Potential guess
Y_guess[8] = (psi_0_hat + (psi_L_hat - psi_0_hat) * x)

# Potential-gradient guess
Y_guess[9] = (psi_L_hat - psi_0_hat)


#%% Solve the boundary value problem using solve_bvp

if __name__ == '__main__':
    
    start_time = time.perf_counter()

    sol = solve_bvp(
        fun=lambda x, Y: pnp_ode(x, Y, Da),
        fun_jac=lambda x, Y: pnp_jac(x, Y, Da),
        bc=pnp_bc,
        bc_jac=pnp_bc_jac,
        x=x,
        y=Y_guess,
        tol=1e-4,
        max_nodes=max_nodes,
        verbose=2
    )

    end_time = time.perf_counter()

    print(f'\nSolver time: {end_time - start_time:.2f} seconds')
    print(f'Solver success: {sol.success}')
    print(f'Solver message: {sol.message}')
    print(f'Number of mesh nodes: {sol.x.size}')

    if not sol.success:
        raise RuntimeError(
            f'BVP solver failed: {sol.message}'
        )
        
    
#%% Extract results

if __name__ == '__main__':

    # Domain
    x = sol.x

    # Extracting solutions
    C_H, C_Na, C_OH, C_Cl, J_H, J_Na, J_OH, J_Cl, psi, grad_psi = sol.y

    # Reconstruction of reaction rate
    R = Da * C_H * C_OH

    # Reconstruction of current
    I = z_H * J_H + z_Na * J_Na + z_OH * J_OH + z_Cl * J_Cl

    # Reconstruction of charge density
    rho_E = z_H * C_H + z_Na * C_Na + z_OH * C_OH + z_Cl * C_Cl


#%% Save data

if __name__ == '__main__' and save_data:

    # Define the data directory relative to this script
    data_dir = Path(__file__).resolve().parent / 'data'
    data_dir.mkdir(parents=True, exist_ok=True)

    save_path = data_dir / 'stationary_pnp_solution.npz'

    np.savez_compressed(
        save_path,

        # Numerical solution
        x=sol.x,
        Y=sol.y,
        dY_dx=sol.yp,

        # Derived quantities
        R=R,
        I=I,
        rho_E=rho_E,

        # Dimensionless parameters
        Da=Da,
        kappa=kappa,
        d=d,
        Z=Z,

        # Dimensionless boundary conditions
        c0_hat=c0_hat,
        cs_hat=cs_hat,
        psi_0_hat=psi_0_hat,
        psi_L_hat=psi_L_hat,

        # Characteristic scales
        L_star=L_star,
        C_star=C_star,
        D_star=D_star,
        J_star=J_star,
        phi_star=phi_star,
        tau=tau,
        I_star=I_star,
        grad_phi_star=grad_phi_star
    )

    print(f'Data successfully saved to: {save_path}')
    

#%% Adaptive mesh diagnostics

# if __name__ == '__main__':

#     dx = np.diff(sol.x)

#     print('\nFinal adaptive mesh:')
#     print(f'Number of nodes: {sol.x.size}')
#     print(f'Minimum spacing: {np.min(dx):.2e}')
#     print(f'Maximum spacing: {np.max(dx):.2e}')
#     print(f'Debye-length ratio kappa: {kappa:.2e}')
#     print(f'Min dx / kappa: {np.min(dx) / kappa:.2e}')

#     fig, ax = plt.subplots(figsize=(8, 5))

#     ax.semilogy(sol.x[:-1], dx, label=r'$\Delta\hat{x}$')
#     ax.axhline(kappa, linestyle='--', label=r'$\kappa=\lambda_D/L$')

#     ax.set_xlabel(r'$\hat{x}$')
#     ax.set_ylabel(r'$\Delta\hat{x}$')
#     ax.set_title('Final Adaptive Mesh Spacing')
#     ax.legend(frameon=False)

#     plt.show()

#%% Plot results from initial solve

if __name__ == '__main__' and plot:

    # Concentration and reaction profiles
    fig, ax = plt.subplots(2, 1, figsize=(11, 9), 
                           sharex=True, 
                           constrained_layout=True)

    ax[0].plot(x, C_H, label=r'$\hat{C}_H$')
    ax[0].plot(x, C_Na, label=r'$\hat{C}_{Na}$')
    ax[0].plot(x, C_OH, label=r'$\hat{C}_{OH}$')
    ax[0].plot(x, C_Cl, label=r'$\hat{C}_{Cl}$')
    ax[0].set_ylabel(r'$\hat{C}$')
    ax[0].set_title(rf'Steady-State Concentration Profiles for $\Delta\phi={phi_0 - phi_L:.2f}\,\mathrm{{V}}$')
    ax[0].legend(frameon=False)

        
    ax[1].plot(x, R, 
               label=r'$\hat{R}=Da\hat{C}_H\hat{C}_{OH}$',
               color='m')
    ax[1].set_ylabel(r'$\hat{R}$')
    ax[1].set_xlabel(r'$\hat{x}$')
    ax[1].set_title(rf'Steady-State Reaction Rate Profile for $\Delta\phi={phi_0 - phi_L:.2f}\,\mathrm{{V}}$')
    ax[1].legend(frameon=False)
    
    plt.show()
    
    # Flux and current profiles
    fig, ax = plt.subplots(2, 1, figsize=(11, 9), 
                           sharex=True, 
                           constrained_layout=True)
    
    ax[0].plot(x, J_H, label=r'$\hat{J}_H$')
    ax[0].plot(x, J_Na, label=r'$\hat{J}_{Na}$')
    ax[0].plot(x, J_OH, label=r'$\hat{J}_{OH}$')
    ax[0].plot(x, J_Cl, label=r'$\hat{J}_{Cl}$')
    ax[0].set_ylabel(r'$\hat{J}$')
    ax[0].set_title(rf'Steady-State Flux Profiles for $\Delta\phi={phi_0 - phi_L:.2f}\,\mathrm{{V}}$')
    ax[0].legend(frameon=False)
    
    ax[1].plot(x, I, label=r'$\hat{I}=\sum_iz_i\hat{J}_i$', 
               color='y')
    ax[1].set_ylabel(r'$\hat{I}$')
    ax[1].set_xlabel(r'$\hat{x}$')
    ax[1].set_title(rf'Steady-State Current Profile for $\Delta\phi={phi_0 - phi_L:.2f}\,\mathrm{{V}}$')
    ax[1].legend(frameon=False)

    plt.show()

    # Electric potential and charge density profile
    fig, ax = plt.subplots(2, 1, figsize=(11, 9), sharex=True, constrained_layout=True)
    
    ax[0].plot(x, psi, label=r'$\hat{\psi}$', color='m')
    ax[0].set_ylabel(r'$\hat{\psi}$')
    ax[0].set_title(rf'Steady-State Electric Potential Profile for $\Delta\phi={phi_0 - phi_L:.2f}\,\mathrm{{V}}$')
    ax[0].legend(frameon=False)   
    
    ax[1].plot(x, rho_E, label=r'$\hat{{\rho}}_E$', color='m')
    ax[1].set_xlabel(r'$\hat{x}$')
    ax[1].set_ylabel(r'$\hat{{\rho}}_E$')
    ax[1].set_title(rf'Steady-State Charge Density for $\Delta\phi={phi_0 - phi_L:.2f}\,\mathrm{{V}}$')
    ax[1].legend(frameon=False)  

    plt.show()


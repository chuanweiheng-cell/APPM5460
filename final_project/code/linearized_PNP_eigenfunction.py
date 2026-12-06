#%% Imports and path set up

from pathlib import Path
import time

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_bvp
from scipy.interpolate import CubicHermiteSpline

from parameters import plot_style

plt.rcParams.update(plot_style)


#%% Toggle controls

plot = True
save_data = False
use_jacobian = True


#%% Load and reconstruct the stationary solution

load_path = Path(__file__).resolve().parent / 'data' / 'homotopy' / 'stationary_pnp_solution.npz'

with np.load(load_path) as data:

    x_eq = data['x']
    Y_eq = data['Y']
    dY_eq = data['dY_dx']

    Da = data['Da'].item()
    kappa = data['kappa'].item()
    d = data['d']
    Z = data['Z']

    c0_hat = data['c0_hat'].item()
    cs_hat = data['cs_hat'].item()
    psi_0_hat = data['psi_0_hat'].item()
    psi_L_hat = data['psi_L_hat'].item()

    L_star = data['L_star'].item()
    C_star = data['C_star'].item()
    D_star = data['D_star'].item()
    J_star = data['J_star'].item()
    phi_star = data['phi_star'].item()
    tau = data['tau'].item()

    I_star = data['I_star'].item()
    grad_phi_star = data['grad_phi_star'].item()

d_H, d_Na, d_OH, d_Cl = d
z_H, z_Na, z_OH, z_Cl = Z

lambda_Debye = kappa*L_star

# Stationary state: [C_H, C_Na, C_OH, C_Cl,
#                    J_H, J_Na, J_OH, J_Cl, phi, d_phi]
eq_sol = CubicHermiteSpline(
    x_eq, Y_eq, dY_eq,
    axis=1,
    extrapolate=False
)

if __name__ == '__main__':
    print(f'\nData successfully loaded from: {load_path}')
    print(f'Damkohler number: {Da:.2e}')
    print(f'Kappa: {kappa:.2e}')
    print(f'Number of stationary mesh nodes: {x_eq.size}')


#%% Evaluate the stationary profiles

def stationary_profiles(x):

    (C_H_eq, C_Na_eq, C_OH_eq, C_Cl_eq,
     J_H_eq, J_Na_eq, J_OH_eq, J_Cl_eq,
     phi_eq, d_phi_eq) = eq_sol(x)

    # Concentration gradients from Nernst-Planck
    d_C_H_eq  = -(J_H_eq/d_H  + z_H*C_H_eq*d_phi_eq)
    d_C_Na_eq = -(J_Na_eq/d_Na + z_Na*C_Na_eq*d_phi_eq)
    d_C_OH_eq = -(J_OH_eq/d_OH + z_OH*C_OH_eq*d_phi_eq)
    d_C_Cl_eq = -(J_Cl_eq/d_Cl + z_Cl*C_Cl_eq*d_phi_eq)

    # Potential Laplacian from Poisson
    sum_ZC_eq = (
        z_H*C_H_eq + z_Na*C_Na_eq
        + z_OH*C_OH_eq + z_Cl*C_Cl_eq
    )
    d2_phi_eq = -sum_ZC_eq/kappa**2

    C_eq = np.vstack([
        C_H_eq, C_Na_eq, C_OH_eq, C_Cl_eq,
        d_C_H_eq, d_C_Na_eq, d_C_OH_eq, d_C_Cl_eq
    ])

    phi_eq = np.vstack([phi_eq, d_phi_eq, d2_phi_eq])

    return C_eq, phi_eq


#%% Define the first-order spectral eigenvalue problem

def linearized_pnp_ode(x, Y, p):

    lmbd = p[0]

    # Spectral state: concentration modes, their derivatives,
    # potential mode and its derivative
    (C_H, C_Na, C_OH, C_Cl,
     d_C_H, d_C_Na, d_C_OH, d_C_Cl,
     phi, d_phi) = Y

    C_eq, phi_eq = stationary_profiles(x)

    (C_H_eq, C_Na_eq, C_OH_eq, C_Cl_eq,
     d_C_H_eq, d_C_Na_eq, d_C_OH_eq, d_C_Cl_eq) = C_eq

    phi_eq, d_phi_eq, d2_phi_eq = phi_eq

    # Linearized reaction kinetics
    R_H = R_OH = -Da*(C_H_eq*C_OH + C_H*C_OH_eq)

    # Linearized Poisson equation
    sum_ZC = z_H*C_H + z_Na*C_Na + z_OH*C_OH + z_Cl*C_Cl
    d2_phi = -sum_ZC/kappa**2

    # Spectral ionic transport equations
    d2_C_H = (
        lmbd/d_H*C_H
        - z_H*(d_C_H*d_phi_eq + C_H*d2_phi_eq
               + d_C_H_eq*d_phi + C_H_eq*d2_phi)
        - R_H/d_H
    )

    d2_C_Na = (
        lmbd/d_Na*C_Na
        - z_Na*(d_C_Na*d_phi_eq + C_Na*d2_phi_eq
                + d_C_Na_eq*d_phi + C_Na_eq*d2_phi)
    )

    d2_C_OH = (
        lmbd/d_OH*C_OH
        - z_OH*(d_C_OH*d_phi_eq + C_OH*d2_phi_eq
                + d_C_OH_eq*d_phi + C_OH_eq*d2_phi)
        - R_OH/d_OH
    )

    d2_C_Cl = (
        lmbd/d_Cl*C_Cl
        - z_Cl*(d_C_Cl*d_phi_eq + C_Cl*d2_phi_eq
                + d_C_Cl_eq*d_phi + C_Cl_eq*d2_phi)
    )

    return np.vstack([
        d_C_H, d_C_Na, d_C_OH, d_C_Cl,
        d2_C_H, d2_C_Na, d2_C_OH, d2_C_Cl,
        d_phi, d2_phi
    ])


#%% Boundary conditions for the spectral eigenvalue problem

def linearized_pnp_bc(Y0, YL, p):

    (C_H0, C_Na0, C_OH0, C_Cl0,
     d_C_H0, d_C_Na0, d_C_OH0, d_C_Cl0,
     phi0, d_phi0) = Y0

    (C_HL, C_NaL, C_OHL, C_ClL,
     d_C_HL, d_C_NaL, d_C_OHL, d_C_ClL,
     phiL, d_phiL) = YL

    bc_left = [C_H0, C_Na0, C_OH0, C_Cl0, phi0]
    bc_right = [C_HL, C_NaL, C_OHL, C_ClL, phiL]
    bc_normalization = [d_C_H0 - 1.0]

    return np.array(bc_left + bc_right + bc_normalization)


#%% Jacobian of the spectral governing equations

def linearized_pnp_jac(x, Y, p):

    lmbd = p[0]
    m = x.size

    C_eq, phi_eq = stationary_profiles(x)
    C_eq, d_C_eq = C_eq[:4], C_eq[4:]
    phi_eq, d_phi_eq, d2_phi_eq = phi_eq

    dtype = np.result_type(Y, p, float)
    df_dY = np.zeros((10, 10, m), dtype=dtype)
    df_dp = np.zeros((10, 1, m), dtype=dtype)

    for i in range(4):

        # First concentration derivative
        df_dY[i, i+4] = 1.0

        # Electrostatic coupling through Poisson's equation
        df_dY[i+4, :4] = Z[i]*C_eq[i]*Z[:, None]/kappa**2

        # Concentration and gradient contributions
        df_dY[i+4, i] += lmbd/d[i] - Z[i]*d2_phi_eq
        df_dY[i+4, i+4] = -Z[i]*d_phi_eq
        df_dY[i+4, 9] = -Z[i]*d_C_eq[i]

        # Derivative with respect to lambda
        df_dp[i+4, 0] = Y[i]/d[i]

    # Reaction contributions for H and OH
    for i in (0, 2):
        df_dY[i+4, 0] += Da*C_eq[2]/d[i]
        df_dY[i+4, 2] += Da*C_eq[0]/d[i]

    # Potential and Poisson equations
    df_dY[8, 9] = 1.0
    df_dY[9, :4] = -Z[:, None]/kappa**2

    return df_dY, df_dp


#%% Jacobian of the spectral boundary conditions

def linearized_pnp_bc_jac(Y0, YL, p):

    dbc_dY0 = np.zeros((11, 10))
    dbc_dYL = np.zeros((11, 10))
    dbc_dp = np.zeros((11, 1))

    dbc_dY0[:4, :4] = np.eye(4)
    dbc_dY0[4, 8] = 1.0

    dbc_dYL[5:9, :4] = np.eye(4)
    dbc_dYL[9, 8] = 1.0

    dbc_dY0[10, 4] = 1.0

    return dbc_dY0, dbc_dYL, dbc_dp


#%% Spatial mesh

x = x_eq.copy()
max_nodes = max(100_000, x.size)


#%% Initial guess for the eigenfunctions

n = 1

C_H_guess = np.sin(n*np.pi*x)/(n*np.pi)
C_Na_guess = np.zeros_like(x)
C_OH_guess = np.zeros_like(x)
C_Cl_guess = -(z_H/z_Cl)*C_H_guess

# Initially electroneutral perturbation; not an imposed constraint

d_C_H_guess = np.cos(n*np.pi*x)
d_C_Na_guess = np.zeros_like(x)
d_C_OH_guess = np.zeros_like(x)
d_C_Cl_guess = -(z_H/z_Cl)*d_C_H_guess

phi_guess = np.zeros_like(x)
d_phi_guess = np.zeros_like(x)

Y_guess = np.vstack([
    C_H_guess, C_Na_guess, C_OH_guess, C_Cl_guess,
    d_C_H_guess, d_C_Na_guess, d_C_OH_guess, d_C_Cl_guess,
    phi_guess, d_phi_guess
])


#%% Initial guess for the eigenvalue

lmbd_guess = -np.min(d)*(n*np.pi)**2
p_guess = np.array([lmbd_guess])

# Permit complex arithmetic if a complex eigenvalue guess is supplied
Y_guess = Y_guess.astype(np.result_type(Y_guess, p_guess))


#%% Solve the spectral eigenvalue problem

if __name__ == '__main__':

    start_time = time.perf_counter()

    sol = solve_bvp(
        fun=linearized_pnp_ode,
        fun_jac=linearized_pnp_jac if use_jacobian else None,
        bc=linearized_pnp_bc,
        bc_jac=linearized_pnp_bc_jac if use_jacobian else None,
        x=x,
        y=Y_guess,
        p=p_guess,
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
        raise RuntimeError(f'BVP solver failed: {sol.message}')


#%% Extract results

if __name__ == '__main__':

    x = sol.x
    lmbd = sol.p[0]

    (C_H, C_Na, C_OH, C_Cl,
     d_C_H, d_C_Na, d_C_OH, d_C_Cl,
     phi, d_phi) = sol.y

    bc_error = np.max(np.abs(
        linearized_pnp_bc(sol.y[:, 0], sol.y[:, -1], sol.p)
    ))

    print(f'\nEigenvalue: {lmbd}')
    print(f'Real part: {np.real(lmbd):.8e}')
    print(f'Imaginary part: {np.imag(lmbd):.8e}')
    print(f'Dimensional growth rate: {lmbd/tau} 1/s')
    print(f'Normalization: {d_C_H[0]}')
    print(f'Maximum BC residual: {bc_error:.3e}')
    print(f'Maximum RMS residual: {np.max(sol.rms_residuals):.3e}')


#%% Save spectral results

if __name__ == '__main__' and save_data:

    save_path = load_path.parent / 'spectral_pnp_eigenpair.npz'

    np.savez_compressed(
        save_path,
        x=sol.x,
        Y=sol.y,
        dY_dx=sol.yp,
        lmbd=lmbd,
        lmbd_guess=lmbd_guess,
        Da=Da,
        kappa=kappa,
        d=d,
        Z=Z,
        tau=tau,
        base_x=x_eq,
        base_Y=Y_eq,
        base_dY_dx=dY_eq,
        bc_error=bc_error,
        rms_residuals=sol.rms_residuals
    )

    print(f'Data successfully saved to: {save_path}')


#%% Plot eigenfunctions

if __name__ == '__main__' and plot:

    fig, ax = plt.subplots(2, 1, figsize=(10, 8),
                           sharex=True, constrained_layout=True)

    complex_mode = np.iscomplexobj(sol.y)

    for C, label in zip(
        (C_H, C_Na, C_OH, C_Cl),
        (r'$\widehat{c}_{H^+}$', r'$\widehat{c}_{Na^+}$',
         r'$\widehat{c}_{OH^-}$', r'$\widehat{c}_{Cl^-}$')
    ):
        line, = ax[0].plot(x, np.real(C), label=label)
        if complex_mode:
            ax[0].plot(x, np.imag(C), '--', color=line.get_color())

    ax[0].set_ylabel('Concentration eigenfunctions')
    ax[0].legend(frameon=False)

    line, = ax[1].plot(x, np.real(phi), label=r'$\widehat{\phi}$')
    if complex_mode:
        ax[1].plot(x, np.imag(phi), '--', color=line.get_color())

    ax[1].set_xlabel(r'$x$')
    ax[1].set_ylabel('Potential eigenfunction')
    ax[1].legend(frameon=False)

    fig.suptitle(f'Eigenvalue: {lmbd:.6g}' +
                 (' (solid: real, dashed: imaginary)' if complex_mode else ''))

    plt.show()



if __name__ == '__main__' and plot:

    # Perturbation magnitude and dimensionless times
    epsilon = 0.001
    lmbd = sol.p[0]

    if abs(lmbd.real) > 1e-12:
        tau_lmbd = 1/abs(lmbd.real)
        t_values = tau_lmbd*np.array([0, 0.5, 1, 2, 5])
    else:
        t_values = np.array([0, 0.5, 1, 2, 5])

    # Common spatial mesh
    x_plot = np.unique(np.concatenate([
        x_eq,
        sol.x,
        np.linspace(0.0, 1.0, 2000)
    ]))

    # Stationary concentrations and eigenfunctions
    C_eq = eq_sol(x_plot)[:4]
    C_eigen = sol.sol(x_plot)[:4]

    species = [
        r'$H^+$',
        r'$Na^+$',
        r'$OH^-$',
        r'$Cl^-$'
    ]

    fig, ax = plt.subplots(
        2, 2,
        figsize=(12, 8),
        sharex=True,
        constrained_layout=True
    )

    ax = ax.ravel()

    for i in range(4):

        # Zero deviation from the stationary solution
        ax[i].axhline(
            0.0,
            color='k',
            linestyle='--',
            linewidth=2,
            label='Stationary solution'
        )

        for t in t_values:

            # Concentration deviation
            delta_C = epsilon*np.real(
                C_eigen[i]*np.exp(lmbd*t)
            )

            # Reconstructed total concentration
            C_perturbed = C_eq[i] + delta_C

            ax[i].plot(
                x_plot,
                delta_C,
                label=rf'$t={t:.3f}$'
            )

            # Check physical admissibility
            if np.min(C_perturbed) < -1e-8:
                print(
                    f'Warning: Negative concentration for '
                    f'{species[i]} at t={t:.3f}. '
                    f'Minimum = {np.min(C_perturbed):.3e}'
                )

        ax[i].set_title(species[i])
        ax[i].set_xlabel(r'$x$')
        ax[i].set_ylabel(r'$\Delta c_i(x,t)$')
        ax[i].ticklabel_format(
            axis='y',
            style='sci',
            scilimits=(0, 0)
        )
        ax[i].legend(frameon=False)

    fig.suptitle(
        rf'Linearized Concentration Perturbations, '
        rf'$\lambda={lmbd:.5g}$, '
        rf'$\epsilon={epsilon}$'
    )

    plt.show()
    
#%% Plot temporal evolution of concentration perturbations

if __name__ == '__main__' and plot:

    # Perturbation magnitude and dimensionless times
    epsilon = 0.001
    lmbd = sol.p[0]

    if abs(lmbd.real) > 1e-12:
        tau_lmbd = 1/abs(lmbd.real)
        t_values = tau_lmbd*np.array([0, 0.5, 1, 2, 5])
    else:
        t_values = np.array([0, 0.5, 1, 2, 5])

    # Common spatial mesh
    x_plot = np.unique(np.concatenate([
        x_eq,
        sol.x,
        np.linspace(0.0, 1.0, 2000)
    ]))

    # Stationary concentrations and spatial eigenfunctions
    C_eq = eq_sol(x_plot)[:4]
    C_eigen = sol.sol(x_plot)[:4]

    species = [
        r'$H^+$',
        r'$Na^+$',
        r'$OH^-$',
        r'$Cl^-$'
    ]

    fig, ax = plt.subplots(
        2, 2,
        figsize=(12, 8),
        sharex=True,
        constrained_layout=True
    )

    ax = ax.ravel()

    for i in range(4):

        # Zero perturbation reference
        ax[i].axhline(
            0.0,
            color='k',
            linestyle='--',
            linewidth=2,
            label='Zero perturbation'
        )

        for t in t_values:

            # Temporal evolution of the scaled perturbation
            delta_C = epsilon*np.real(
                C_eigen[i]*np.exp(lmbd*t)
            )

            ax[i].plot(
                x_plot,
                delta_C,
                label=rf'$t={t:.3f}$'
            )

            # Reconstruct total concentration for admissibility check
            C_perturbed = C_eq[i] + delta_C

            if np.min(C_perturbed) < -1e-8:
                print(
                    f'Warning: Negative concentration for '
                    f'{species[i]} at t={t:.3f}. '
                    f'Minimum = {np.min(C_perturbed):.3e}'
                )

        ax[i].set_title(species[i])
        ax[i].set_xlabel(r'$x$')
        ax[i].set_ylabel(r'$\epsilon\widetilde{c}_i(x,t)$')

        ax[i].ticklabel_format(
            axis='y',
            style='sci',
            scilimits=(0, 0)
        )

        ax[i].legend(frameon=False)

    fig.suptitle(
        rf'Temporal Evolution of Concentration Perturbations, '
        rf'$\lambda={lmbd:.5g}$, '
        rf'$\epsilon={epsilon}$'
    )

    plt.show()
#%% Imports and path set up

from pathlib import Path
import time

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_bvp

from parameters import (
    L, c0, cs, phi_0, phi_L,
    D_H, D_Na, D_Cl, D_OH,
    z_H, z_Na, z_Cl, z_OH,
    permittivity, k, Faraday, R_gas, Temp, plot_style
)

plt.rcParams.update(plot_style)


#%% Run controls

plot_figs = False
save_data = True
verify_jacobian = False

Da_start = 1e-1
kappa_start = 0.01131

# Continuation step sizes in log10(parameter) space
Da_log_step = 0.10
kappa_log_step = 0.10
min_log_step = 1e-4

# Maximum change of either boundary potential per voltage step [V]
voltage_step = 0.005
min_voltage_step = 1e-6

step_growth = 1.25
max_attempts = 20_000
max_nodes = 100_000
tol = 1e-4
verbose = 2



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

# Debye length
lambda_Debye = np.sqrt(permittivity * R_gas * Temp / (Faraday ** 2 * C_star))  # [=] m

# Ratio
kappa = lambda_Debye / L_star

# Gamma factor
Gamma = Da * kappa ** 2

# Target values
Da_target = Da
kappa_target = kappa
psi_0_target = 0
psi_L_target = -5

if __name__ == '__main__':
    print(f'Physical Da target: {Da_target:.12e}')
    print(f'Physical kappa target: {kappa_target:.12e}')
    print(f'Target voltage difference: {phi_star*(psi_0_target - psi_L_target):.6e} V')
    print(f'Gamma target: {Da_target*kappa_target**2:.6e}')

# The spectral solver reads this filename. Only replace on target success.
data_dir = Path(__file__).resolve().parent / 'data' / 'homotopy' / 'da_sweep'
# save_path = data_dir / f'stationary_pnp_solution_Da_{Da_target:.2e}.npz'
save_path = data_dir / f'stationary_pnp_solution_Da_physical.npz'



#%% Define the system of ODEs for the steady-state PNP equations

def pnp_ode(x, Y, Da, kappa):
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
    laplace_psi = - (1 / kappa) ** 2 * sum_ZC 
    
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
    

#%% Jacobian of the steady-state PNP equations

def pnp_jac(x, Y, Da, kappa):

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

    poisson_factor = (1 / kappa) ** 2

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


#%% Optional JAX verification of ODE Jacobian

if __name__ == '__main__' and verify_jacobian:
    import jax
    jax.config.update('jax_enable_x64', True)
    import jax.numpy as jnp

    def pnp_rhs_point_jax(Y, Da, kappa):
        C = Y[:4]
        J = Y[4:8]
        grad_psi = Y[9]
        R = Da*C[0]*C[2]
        return jnp.concatenate([
            -(J/jnp.asarray(d) + jnp.asarray(Z)*C*grad_psi),
            jnp.array([-R, 0.0, -R, 0.0]),
            jnp.array([grad_psi, -jnp.sum(jnp.asarray(Z)*C)/kappa**2])
        ])

    Y_test = np.array([0.8, 0.3, 0.2, 0.9, 1.0, 0.1, -0.5, 0.05, -5.0, -10.0])
    J_jax = np.asarray(jax.jacfwd(pnp_rhs_point_jax, argnums=0)(
        jnp.asarray(Y_test), Da_target, kappa_target
    ))
    J_analytic = pnp_jac(np.array([0.5]), Y_test[:, None], Da_target, kappa_target)[:, :, 0]
    np.testing.assert_allclose(J_analytic, J_jax, rtol=1e-12, atol=1e-10)
    print(f'Jacobian verification: {np.max(np.abs(J_analytic-J_jax)):.3e}')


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
    

#%% Boundary conditions for the steady-state PNP equations

def pnp_bc(Y0, YL, psi_left, psi_right):
    bc_left = [
        Y0[0] - c0_hat,
        Y0[1] - cs_hat,
        Y0[2],
        Y0[3] - c0_hat - cs_hat,
        Y0[8] - psi_left
    ]

    bc_right = [
        YL[0],
        YL[1] - c0_hat,
        YL[2] - c0_hat,
        YL[3],
        YL[8] - psi_right
    ]

    return np.array(bc_left + bc_right)


#%% Initial guess for homogeneous voltage boundaries

C_left = np.array([c0_hat, cs_hat, 0.0, c0_hat + cs_hat])
C_right = np.array([0.0, c0_hat, c0_hat, 0.0])

Y_guess = np.zeros((10, x.size))
Y_guess[:4] = C_left[:, None] + (C_right - C_left)[:, None]*x
Y_guess[4:8] = (-d*(C_right - C_left))[:, None]


#%% Solve a single stationary boundary-value problem

def solve_stationary(x, Y_guess, Da_trial, kappa_trial, psi_left, psi_right):
    return solve_bvp(
        fun=lambda x, Y: pnp_ode(x, Y, Da_trial, kappa_trial),
        fun_jac=lambda x, Y: pnp_jac(x, Y, Da_trial, kappa_trial),
        bc=lambda Y0, YL: pnp_bc(Y0, YL, psi_left, psi_right),
        bc_jac=pnp_bc_jac,
        x=x,
        y=Y_guess,
        tol=tol,
        max_nodes=max_nodes,
        verbose=verbose
    )


def report_solution(sol):
    print(f'Solver success: {sol.success}')
    print(f'Solver message: {sol.message}')
    print(f'Number of mesh nodes: {sol.x.size}')
    print(f'Maximum RMS residual: {np.max(sol.rms_residuals):.3e}')
    if sol.success:
        I = Z @ sol.y[4:8]
        print(f'Current variation: {I_star*np.ptp(I):.3e} A/m^2')


#%% Adaptive parameter continuation

# Parameter s is either log10(Da), log10(kappa), or a voltage-path fraction.
# parameter_map(s) returns (Da, kappa, left potential, right potential).

def continuation(sol, s_start, s_target, step_max, step_min, parameter_map, name):
    s = float(s_start)
    step = step_max
    direction = np.sign(s_target - s)

    if direction == 0:
        print(f'\n{name}: already at target.')
        return sol

    for attempt in range(1, max_attempts + 1):
        remaining = abs(s_target - s)
        s_trial = s_target if step >= remaining else s + direction*step

        Da_trial, kappa_trial, psi_left, psi_right = parameter_map(s_trial)
        _, _, psi_left_old, psi_right_old = parameter_map(s)

        print(f'\n{name}, attempt {attempt}: '
              f'Da={Da_trial:.12e}, kappa={kappa_trial:.12e}, '
              f'Delta phi={(psi_left-psi_right)*phi_star:.6e} V')

        # Keep the last converged adaptive mesh and solution.
        x_trial = sol.x.copy()
        Y_trial = sol.y.copy()

        # Affine potential predictor, used during voltage continuation.
        delta_left = psi_left - psi_left_old
        delta_right = psi_right - psi_right_old
        Y_trial[8] += delta_left*(1.0 - x_trial) + delta_right*x_trial
        Y_trial[9] += delta_right - delta_left

        trial = solve_stationary(
            x_trial, Y_trial, Da_trial, kappa_trial, psi_left, psi_right
        )
        report_solution(trial)

        if trial.success and np.all(np.isfinite(trial.y)):
            sol = trial
            s = s_trial
            if s == s_target:
                print(f'{name}: target reached.')
                return sol
            step = min(step_max, step*step_growth)
        else:
            # Retry from last successful solution, never from failed iterate.
            attempted_step = abs(s_trial - s)
            step = attempted_step/2.0
            if step < step_min or s + direction*step == s:
                raise RuntimeError(
                    f'{name} failed before reaching target. '
                    f'Last converged parameters: {parameter_map(s)}. '
                    f'Last attempted parameters: {parameter_map(s_trial)}. '
                    f'{trial.message}. No new target data saved.'
                )
            print(f'Retrying with smaller continuation step: {step:.3e}')

    raise RuntimeError(f'{name}: exceeded max_attempts. No new target data saved.')


#%% Da homotopic continuation for homogeneous voltage boundaries

if __name__ == '__main__':
    start_time = time.perf_counter()

    if not np.isfinite(Da_target) or Da_target < 0:
        raise ValueError('Da_target must be finite and nonnegative.')
    if not np.isfinite(kappa_target) or kappa_target <= 0:
        raise ValueError('kappa_target must be finite and positive.')

    Da_initial = min(Da_start, Da_target)
    kappa_initial = max(kappa_start, kappa_target)

    print(f'\nInitial solve: Da={Da_initial:.6e}, kappa={kappa_initial:.6e}')
    sol = solve_stationary(x, Y_guess, Da_initial, kappa_initial, 0.0, 0.0)
    report_solution(sol)
    if not sol.success or not np.all(np.isfinite(sol.y)):
        raise RuntimeError(f'Initial BVP failed: {sol.message}')

    if Da_initial != Da_target:
        log_Da_target = np.log10(Da_target)

        def Da_path(s):
            Da_trial = Da_target if s == log_Da_target else 10.0**s
            return Da_trial, kappa_initial, 0.0, 0.0

        sol = continuation(
            sol, np.log10(Da_initial), log_Da_target,
            Da_log_step, min_log_step, Da_path, 'Da continuation'
        )

    Da_current = Da_target
    print(f'\nDa stage completed: {Da_current:.12e}')


#%% Kappa homotopic continuation for homogeneous voltage boundaries

if __name__ == '__main__':
    log_kappa_target = np.log10(kappa_target)

    def kappa_path(s):
        kappa_trial = kappa_target if s == log_kappa_target else 10.0**s
        return Da_target, kappa_trial, 0.0, 0.0

    sol = continuation(
        sol, np.log10(kappa_initial), log_kappa_target,
        kappa_log_step, min_log_step, kappa_path, 'Kappa continuation'
    )

    kappa_current = kappa_target
    print(f'\nKappa stage completed: {kappa_current:.12e}')


#%% Voltage homotopic continuation to the prescribed boundary values

if __name__ == '__main__':
    # Use the actual reservoir potentials, not a hard-coded IV sweep.
    voltage_span = phi_star*max(abs(psi_0_target), abs(psi_L_target))

    if voltage_span > 0:
        def voltage_path(s):
            return Da_target, kappa_target, s*psi_0_target, s*psi_L_target

        sol = continuation(
            sol, 0.0, 1.0,
            min(1.0, voltage_step/voltage_span),
            min(1.0, min_voltage_step/voltage_span),
            voltage_path, 'Voltage continuation'
        )
    else:
        print('\nVoltage continuation skipped: both target potentials are zero.')

    psi_0_current = psi_0_target
    psi_L_current = psi_L_target


#%% Extract and verify final results

if __name__ == '__main__':
    if not sol.success:
        raise RuntimeError(f'Final BVP failed: {sol.message}')

    x = sol.x
    C_H, C_Na, C_OH, C_Cl, J_H, J_Na, J_OH, J_Cl, psi, grad_psi = sol.y

    Da = Da_current
    kappa = kappa_current
    psi_0_hat = psi_0_current
    psi_L_hat = psi_L_current
    R = Da*C_H*C_OH
    I = Z @ sol.y[4:8]
    rho_E = Z @ sol.y[:4]

    bc_error = np.max(np.abs(pnp_bc(sol.y[:, 0], sol.y[:, -1], psi_0_hat, psi_L_hat)))
    rms_error = np.max(sol.rms_residuals)

    # Check both target attainment and final solution diagnostics before export.
    assert Da == Da_target and kappa == kappa_target
    assert psi_0_hat == psi_0_target and psi_L_hat == psi_L_target
    if not (np.all(np.isfinite(sol.y)) and np.all(np.isfinite(sol.yp))
            and np.isfinite(bc_error) and np.isfinite(rms_error)
            and bc_error <= tol and rms_error <= tol):
        raise RuntimeError('Final solution failed residual or finiteness checks.')

    # Check concentration admissibility on nodes and interval midpoints.
    x_check = np.sort(np.concatenate([x, (x[:-1] + x[1:])/2]))
    min_C = np.min(sol.sol(x_check)[:4])
    if min_C < -1e-8:
        raise RuntimeError(f'Negative stationary concentration: {min_C:.3e}. No target data saved.')

    print('\nPhysical target solution reached')
    print(f'Da: {Da:.12e}')
    print(f'Kappa: {kappa:.12e}')
    print(f'Voltage difference: {phi_star*(psi_0_hat-psi_L_hat):.6e} V')
    print(f'Number of mesh nodes: {x.size}')
    print(f'Maximum BC residual: {bc_error:.3e}')
    print(f'Maximum RMS residual: {rms_error:.3e}')
    print(f'Minimum sampled concentration: {min_C:.3e}')
    print(f'Current variation: {I_star*np.ptp(I):.3e} A/m^2')
    print(f'Total continuation time: {time.perf_counter()-start_time:.2f} s')


#%% Save data for spectral stability analysis

if __name__ == '__main__' and save_data:
    data_dir.mkdir(parents=True, exist_ok=True)
    temp_path = save_path.with_name(save_path.stem + '.tmp.npz')

    np.savez_compressed(
        temp_path,
        x=sol.x,
        Y=sol.y,
        dY_dx=sol.yp,
        R=R,
        I=I,
        rho_E=rho_E,
        Da=Da,
        kappa=kappa,
        d=d,
        Z=Z,
        c0_hat=c0_hat,
        cs_hat=cs_hat,
        psi_0_hat=psi_0_hat,
        psi_L_hat=psi_L_hat,
        L_star=L_star,
        C_star=C_star,
        D_star=D_star,
        J_star=J_star,
        phi_star=phi_star,
        tau=tau,
        I_star=I_star,
        grad_phi_star=grad_phi_star,
        target_reached=True,
        max_bc_residual=bc_error,
        max_rms_residual=rms_error
    )
    temp_path.replace(save_path)
    print(f'Data successfully saved to: {save_path}')


#%% Plot final stationary profiles

if __name__ == '__main__' and plot_figs:
    fig, ax = plt.subplots(3, 2, figsize=(12, 10), sharex=True,
                           constrained_layout=True)
    species = [r'$H^+$', r'$Na^+$', r'$OH^-$', r'$Cl^-$']

    for i, label in enumerate(species):
        ax[0, 0].plot(x, sol.y[i], label=label)
        ax[1, 0].plot(x, sol.y[i+4], label=label)

    ax[0, 0].set_ylabel(r'$c_i^*$')
    ax[0, 0].legend(frameon=False)
    ax[0, 1].plot(x, R)
    ax[0, 1].set_ylabel(r'$\mathrm{Da}c_H^*c_{OH}^*$')
    ax[1, 0].set_ylabel(r'$J_i^*$')
    ax[1, 0].legend(frameon=False)
    ax[1, 1].plot(x, I)
    ax[1, 1].set_ylabel(r'$I^*$')
    ax[2, 0].plot(x, psi)
    ax[2, 0].set_ylabel(r'$\phi^*$')
    ax[2, 1].plot(x, rho_E)
    ax[2, 1].set_ylabel(r'$\sum_i z_i c_i^*$')
    for axis in ax[-1]:
        axis.set_xlabel(r'$x$')
    fig.suptitle(rf'Physical stationary PNP: $\mathrm{{Da}}={Da:.3e}$, '
                 rf'$\kappa={kappa:.3e}$, '
                 rf'$\Delta\phi={phi_star*(psi_0_hat-psi_L_hat):.3g}$ V')
    plt.show()

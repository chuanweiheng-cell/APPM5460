#%% Imports
from pathlib import Path
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicHermiteSpline
from scipy.sparse import bmat, diags, eye, hstack, vstack
from scipy.sparse.linalg import LinearOperator, eigs, splu, ArpackNoConvergence

from parameters import plot_style

plt.rcParams.update(plot_style)


#%% Parameters
N_values = [2000]

mesh = 'adaptive'
k = 15
method = 'shift-invert'
sigma = 0.0
plot = True

load_path = Path(__file__).resolve().parent / 'data' / 'homotopy' / 'stationary_pnp_solution.npz'


with np.load(load_path) as data:
    print(f'Loaded stationary solution: {load_path.name}')
    print(f'Left boundary potential: {data["psi_0_hat"].item()}')
    print(f'Right boundary potential: {data["psi_L_hat"].item()}')
    

#%% Load stationary PNP solution
with np.load(load_path) as data:
    x_eq, Y_eq, dY_eq = data['x'], data['Y'], data['dY_dx']
    Da, kappa = data['Da'].item(), data['kappa'].item()
    d, Z = data['d'], data['Z']
    tau = data['tau'].item()
    if 'target_reached' in data and not data['target_reached'].item():
        raise ValueError('Stationary solution did not reach the target parameters.')

# Species ordering: H, Na, OH, Cl
# Stationary state: [C_H, C_Na, C_OH, C_Cl, J_H, J_Na, J_OH, J_Cl, phi, phi_x]
eq_sol = CubicHermiteSpline(x_eq, Y_eq, dY_eq, axis=1, extrapolate=False)

#%% Mesh resolution sweep

results = {}

for N in N_values:

    # Spatial mesh and finite difference operators
    if N < 2 or not 1 <= k < 4*N-1:
        raise ValueError('Require N >= 2 and 1 <= k < 4*N-1.')

    if mesh == 'uniform':
        x = np.linspace(0.0, 1.0, N+2)
    elif mesh == 'adaptive':
        x = np.interp(
            np.linspace(0, x_eq.size-1, N+2),
            np.arange(x_eq.size),
            x_eq
        )
    else:
        raise ValueError('Unknown mesh type.')

    x_int = x[1:-1]
    h_L = x_int - x[:-2]
    h_R = x[2:] - x_int

    D1 = diags([
        (-h_R/(h_L*(h_L+h_R)))[1:],
        (h_R-h_L)/(h_L*h_R),
        (h_L/(h_R*(h_L+h_R)))[:-1]
    ], [-1, 0, 1], shape=(N, N), format='csc')

    D2 = diags([
        (2/(h_L*(h_L+h_R)))[1:],
        -2/(h_L*h_R),
        (2/(h_R*(h_L+h_R)))[:-1]
    ], [-1, 0, 1], shape=(N, N), format='csc')

    I = eye(N, format='csc')

    # Stationary coefficients
    Y = eq_sol(x_int)
    C, J = Y[:4], Y[4:8]
    phi, phi_x = Y[8], Y[9]

    C_x = -J/d[:, None] - Z[:, None]*C*phi_x
    phi_xx = -(Z @ C)/kappa**2

    # Construct the discretized PNP operator
    A_blocks = [[None for _ in range(4)] for _ in range(4)]
    B_blocks = []
    C_diag = [diags(C_i, format='csc') for C_i in C]

    for i in range(4):
        A_blocks[i][i] = d[i]*(
            D2 + Z[i]*(diags(phi_x) @ D1 + diags(phi_xx))
        )

        B_blocks.append(
            d[i]*Z[i]*(diags(C_x[i]) @ D1 + C_diag[i] @ D2)
        )

    # Linearized reaction kinetics
    for i in (0, 2):
        for j, other in ((0, 2), (2, 0)):
            R_ij = -Da*C_diag[other]

            A_blocks[i][j] = (
                R_ij if A_blocks[i][j] is None
                else A_blocks[i][j] + R_ij
            )

    A = bmat(A_blocks, format='csc')
    B = vstack(B_blocks, format='csc')
    P = -kappa**2*D2
    Z_h = hstack([z_i*I for z_i in Z], format='csc')

    P_lu = splu(P)

    # Reduced Jacobian operator
    def potential(v):
        rhs = Z_h @ v

        if np.iscomplexobj(rhs):
            return P_lu.solve(rhs.real) + 1j*P_lu.solve(rhs.imag)

        return P_lu.solve(rhs)

    def jacobian_action(v):
        return A @ v + B @ potential(v)

    J_h = LinearOperator(
        (4*N, 4*N),
        matvec=jacobian_action,
        dtype=np.float64
    )

    # Arnoldi iteration
    start = time.perf_counter()

    options = dict(
        k=k,
        tol=1e-9,
        maxiter=2000,
        ncv=min(4*N, max(40, 2*k+1)),
        v0=np.random.default_rng(42).standard_normal(4*N)
    )

    try:
        if method == 'LR':

            eigenvalues, eigenvectors = eigs(
                J_h,
                which='LR',
                **options
            )

        elif method == 'shift-invert':

            K_shift = bmat([
                [A-sigma*eye(4*N, format='csc'), B],
                [Z_h, -P]
            ], format='csc')

            K_lu = splu(K_shift)

            def inverse_action(v):
                return K_lu.solve(
                    np.concatenate((v, np.zeros(N)))
                )[:4*N]

            OPinv = LinearOperator(
                (4*N, 4*N),
                matvec=inverse_action,
                dtype=np.float64
            )

            eigenvalues, eigenvectors = eigs(
                J_h,
                sigma=sigma,
                which='LM',
                OPinv=OPinv,
                **options
            )

        else:
            raise ValueError('Unknown Arnoldi method.')

    except ArpackNoConvergence as exc:
        raise RuntimeError(
            f'Arnoldi failed to converge for N = {N}: '
            f'{len(exc.eigenvalues)} eigenpairs.'
        ) from exc

    elapsed_time = time.perf_counter() - start

    # Sort eigenvalues by decreasing real part
    idx = np.argsort(eigenvalues.real)[::-1]

    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    # Numerical diagnostics
    residuals = np.zeros(len(eigenvalues))
    inverse_residuals = np.full(len(eigenvalues), np.nan)

    print('\n' + '='*70)
    print(f'N = {N}, mesh = {mesh}, method = {method}')
    print(f'Da = {Da:.6e}, kappa = {kappa:.6e}')
    print(f'Elapsed time: {elapsed_time:.3f} s')
    print('Eigenvalue (nondimensional)          Absolute residual / ||v||')

    for i, (lmbd, v) in enumerate(zip(eigenvalues, eigenvectors.T)):

        residuals[i] = (
            np.linalg.norm(jacobian_action(v)-lmbd*v)
            / np.linalg.norm(v)
        )

        print(
            f'{lmbd.real: .10e} {lmbd.imag:+.6e}j'
            f'       {residuals[i]:.3e}'
        )

        if method == 'shift-invert':

            w = inverse_action(v.real) + 1j*inverse_action(v.imag)

            inverse_residuals[i] = (
                np.linalg.norm((lmbd-sigma)*w-v)
                / np.linalg.norm(v)
            )

            print(f'    Transformed residual: {inverse_residuals[i]:.3e}')

    lmbd = eigenvalues[0]

    print(f'Rightmost returned eigenvalue: {lmbd}')
    print(f'Dimensional eigenvalue (1/s): {lmbd/tau}')

    if method == 'shift-invert':
        print('Shift-invert searches near sigma; this is not a certified spectral bound.')

    print('Check mesh convergence and original residuals; transformed convergence alone is insufficient.')

    # Store numerical results
    results[N] = {
        'eigenvalues': eigenvalues.copy(),
        'eigenvectors': eigenvectors.copy(),
        'residuals': residuals.copy(),
        'inverse_residuals': inverse_residuals.copy(),
        'elapsed_time': elapsed_time,
        'rightmost_eigenvalue': eigenvalues[0],
        'x': x.copy(),
        'h_min': np.min(np.diff(x)),
        'h_max': np.max(np.diff(x))
    }

    # Plot spectrum and eigenfunctions
    if plot:

        plt.figure()
        plt.scatter(eigenvalues.real, eigenvalues.imag)
        plt.axvline(0, color='k', linestyle='--')
        plt.xlabel(r'$\mathrm{Re}(\lambda)$')
        plt.ylabel(r'$\mathrm{Im}(\lambda)$')
        plt.title(f'Computed Eigenvalues, N = {N}')
        plt.tight_layout()

        v = eigenvectors[:, 0].copy()
        v *= np.exp(-1j*np.angle(v[np.argmax(np.abs(v))]))

        C_hat = v.reshape(4, N)
        phi_hat = potential(v)

        fig, ax = plt.subplots(2, 1, sharex=True)

        for c_i, label in zip(
            C_hat,
            [r'$H^+$', r'$Na^+$', r'$OH^-$', r'$Cl^-$']
        ):
            ax[0].plot(x, np.r_[0, c_i.real, 0], label=label)

        ax[0].set_ylabel(r'$\mathrm{Re}(\widehat{c}_i)$')
        ax[0].legend(frameon=False)

        ax[1].plot(x, np.r_[0, phi_hat.real, 0])
        ax[1].set_ylabel(r'$\mathrm{Re}(\widehat{\phi})$')
        ax[1].set_xlabel(r'$x$')

        fig.suptitle(f'N = {N}, Eigenvalue = {lmbd:.5g}')
        fig.tight_layout()

#%% Rightmost eigenvalue convergence

rightmost_eigenvalues = [
    results[N]['rightmost_eigenvalue'] for N in N_values
]

rightmost_real = [lmbd.real for lmbd in rightmost_eigenvalues]
rightmost_imag = [lmbd.imag for lmbd in rightmost_eigenvalues]

if plot:
    fig, ax = plt.subplots()

    ax.semilogx(N_values, rightmost_real, 'o-', label='Arnoldi')
    ax.axhline(rightmost_real[-1], color='k', linestyle='--',
               label='Finest mesh result')

    ax.set_xlabel(r'Number of interior nodes, $N$')
    ax.set_ylabel(r'$\mathrm{Re}(\lambda)$')
    ax.set_title('Mesh Convergence of Rightmost Returned Eigenvalue')

    ax.ticklabel_format(axis='y', style='plain', useOffset=False)
    ax.legend(frameon=False)
    ax.margins(y=0.1)

    fig.tight_layout()
    plt.show()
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
N = 1000                   # Number of interior nodes
mesh = 'adaptive'            # 'uniform' or 'adaptive' (stationary mesh distribution)
k = 6                        # Number of eigenpairs
method = 'shift-invert'       # 'LR' or 'shift-invert'
sigma = 0.0                  # Shift for shift-invert
plot = True

load_path = Path(__file__).resolve().parent / 'data' / 'homotopy' / 'da_sweep' /'stationary_pnp_solution_Da_physical.npz'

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

#%% Spatial mesh and finite difference operators
if N < 2 or not 1 <= k < 4*N-1:
    raise ValueError('Require N >= 2 and 1 <= k < 4*N-1.')

if mesh == 'uniform':
    x = np.linspace(0.0, 1.0, N+2)
elif mesh == 'adaptive':
    x = np.interp(np.linspace(0, x_eq.size-1, N+2), np.arange(x_eq.size), x_eq)
else:
    raise ValueError('Unknown mesh type.')

x_int = x[1:-1]
h_L = x_int - x[:-2]
h_R = x[2:] - x_int

# Three-point formulas on a nonuniform mesh; reduce to central differences
# on a uniform mesh. Boundary perturbations are zero and omitted.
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

#%% Stationary coefficients
Y = eq_sol(x_int)
C, J = Y[:4], Y[4:8]
phi, phi_x = Y[8], Y[9]
C_x = -J/d[:, None] - Z[:, None]*C*phi_x
phi_xx = -(Z @ C)/kappa**2

#%% Construct the discretized PNP operator
# lambda*c = A*c + B*phi, P*phi = Z_h*c
# A: 4N x 4N; B: 4N x N; P: N x N; Z_h: N x 4N
A_blocks = [[None for _ in range(4)] for _ in range(4)]
B_blocks = []
C_diag = [diags(C_i, format='csc') for C_i in C]

for i in range(4):
    A_blocks[i][i] = d[i]*(D2 + Z[i]*(diags(phi_x) @ D1 + diags(phi_xx)))
    B_blocks.append(d[i]*Z[i]*(diags(C_x[i]) @ D1 + C_diag[i] @ D2))

# Reaction kinetics: R_H = R_OH = -Da*(C_OH*c_H + C_H*c_OH)
for i in (0, 2):
    for j, other in ((0, 2), (2, 0)):
        R_ij = -Da*C_diag[other]
        A_blocks[i][j] = R_ij if A_blocks[i][j] is None else A_blocks[i][j] + R_ij

A = bmat(A_blocks, format='csc')
B = vstack(B_blocks, format='csc')
P = -kappa**2*D2
Z_h = hstack([z_i*I for z_i in Z], format='csc')
P_lu = splu(P)

# J_h = A + B*P^{-1}*Z_h; apply without forming the dense matrix.
def potential(v):
    rhs = Z_h @ v
    if np.iscomplexobj(rhs):
        return P_lu.solve(rhs.real) + 1j*P_lu.solve(rhs.imag)
    return P_lu.solve(rhs)

def jacobian_action(v):
    return A @ v + B @ potential(v)

J_h = LinearOperator((4*N, 4*N), matvec=jacobian_action, dtype=np.float64)

#%% Arnoldi iteration
# LR targets largest real part. Shift-invert targets eigenvalues near sigma.
# The latter uses the sparse augmented system rather than a dense inverse.
start = time.perf_counter()
options = dict(k=k, tol=1e-9, maxiter=2000, ncv=min(4*N, max(40, 2*k+1)),
               v0=np.random.default_rng(42).standard_normal(4*N))

try:
    if method == 'LR':
        eigenvalues, eigenvectors = eigs(J_h, which='LR', **options)
    elif method == 'shift-invert':
        K_shift = bmat([[A-sigma*eye(4*N, format='csc'), B],
                        [Z_h, -P]], format='csc')
        K_lu = splu(K_shift)

        def inverse_action(v):
            return K_lu.solve(np.concatenate((v, np.zeros(N))))[:4*N]

        OPinv = LinearOperator((4*N, 4*N), matvec=inverse_action, dtype=np.float64)
        eigenvalues, eigenvectors = eigs(J_h, sigma=sigma, which='LM', OPinv=OPinv, **options)
    else:
        raise ValueError('Unknown Arnoldi method.')
except ArpackNoConvergence as exc:
    raise RuntimeError(f'Arnoldi failed to converge: {len(exc.eigenvalues)} eigenpairs. Try shift-invert or increase ncv/maxiter.') from exc

idx = np.argsort(eigenvalues.real)[::-1]
eigenvalues, eigenvectors = eigenvalues[idx], eigenvectors[:, idx]

print(f'\nN = {N}, mesh = {mesh}, method = {method}')
print(f'Da = {Da:.6e}, kappa = {kappa:.6e}')
print(f'Elapsed time: {time.perf_counter()-start:.3f} s')
print('Eigenvalue (nondimensional)          Absolute residual / ||v||')
for lmbd, v in zip(eigenvalues, eigenvectors.T):
    residual = np.linalg.norm(jacobian_action(v)-lmbd*v)/np.linalg.norm(v)
    print(f'{lmbd.real: .10e} {lmbd.imag:+.6e}j       {residual:.3e}')
    if method == 'shift-invert':
        w = inverse_action(v.real) + 1j*inverse_action(v.imag)
        inverse_residual = np.linalg.norm((lmbd-sigma)*w-v)/np.linalg.norm(v)
        print(f'    Transformed residual: {inverse_residual:.3e}')

lmbd = eigenvalues[0]
print(f'Rightmost returned eigenvalue: {lmbd}')
print(f'Dimensional eigenvalue (1/s): {lmbd/tau}')
if method == 'shift-invert':
    print('Shift-invert searches near sigma; this is not a certified spectral bound.')
print('Check mesh convergence and original residuals; transformed convergence alone is insufficient.')

#%% Plot spectrum and eigenfunctions
if plot:
    plt.figure()
    plt.scatter(eigenvalues.real, eigenvalues.imag)
    plt.axvline(0, color='k', linestyle='--')
    plt.xlabel(r'$\mathrm{Re}(\lambda)$')
    plt.ylabel(r'$\mathrm{Im}(\lambda)$')
    plt.tight_layout()

    v = eigenvectors[:, 0].copy()
    v *= np.exp(-1j*np.angle(v[np.argmax(np.abs(v))]))
    C_hat = v.reshape(4, N)
    phi_hat = potential(v)
    fig, ax = plt.subplots(2, 1, sharex=True)
    for c_i, label in zip(C_hat, [r'$H^+$', r'$Na^+$', r'$OH^-$', r'$Cl^-$']):
        ax[0].plot(x, np.r_[0, c_i.real, 0], label=label)
    ax[0].set_ylabel(r'$\mathrm{Re}(\widehat{c}_i)$')
    ax[0].legend(frameon=False)
    ax[1].plot(x, np.r_[0, phi_hat.real, 0])
    ax[1].set_ylabel(r'$\mathrm{Re}(\widehat{\phi})$')
    ax[1].set_xlabel(r'$x$')
    fig.tight_layout()
    plt.show()

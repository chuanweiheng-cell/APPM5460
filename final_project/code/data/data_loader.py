#%% Inspect NPZ file
import numpy as np
from pathlib import Path

load_path = Path(__file__).resolve().parent / 'stationary_pnp_solution.npz'

with np.load(load_path) as data:
    print(data.files)
    print(data['psi_L_hat'])
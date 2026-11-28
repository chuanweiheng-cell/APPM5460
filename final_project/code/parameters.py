#%% Physical / model parameters

# Domain length
L = 5e-4                        # [=] m

# Boundary concentrations
c0 = 1                          # [=] mol/m^3
cs = 0.2                        # [=] mol/m^3

# Boundary potentials
phi_0 = 0.0                     # [=] V
phi_L = 0.0                     # [=] V

# Diffusivities
D_H  = 9.31e-9                  # [=] m^2/s
D_Na = 1.33e-9                  # [=] m^2/s
D_Cl = 2.03e-9                  # [=] m^2/s
D_OH = 5.27e-9                  # [=] m^2/s

# Valencies
z_H = 1
z_Na = 1
z_Cl = -1
z_OH = -1

# Vacuum permittivity 
eps_0 = 8.8541878128e-12        # [=] F/m

# Relative permittivity of water near room temperature 
eps_r = 78.3                    # [=] non-dimensional

# Electrolyte permittivity 
permittivity = eps_r * eps_0    # [=] F/m

# Rate constant
k = 1.3e11                      # [=] mol/s

# Faraday constant
Faraday = 96485.33212           # [=] C/mol

# Ideal gas constant
R_gas = 8.314462618             # [=] J/(mol K)

# Temperature (absolute)
Temp = 298.15                   # [=] K


#%% Numerical parameters

# Small floor to avoid division by zero in denominators
EPS = 1e-16

# Analytic continuation settings
cs_seed = 0.2
n_continuation_steps = 60

# Plot switch
make_plots = True


#%% Plot style

plot_style = {
    "font.size": 13,
    "axes.labelsize": 14,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 180
}
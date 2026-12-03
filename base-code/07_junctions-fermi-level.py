"""
Simulation 5: information along the junction with the Fermi level inside the VP gap or inside the first VP band,
with and without Anderson disorder.

The information per scale along a quasi-1D strip counts all the channels at the Fermi level, left and right movers
alike: l^2 i^l / alpha -> c_L + c_R (alpha = 1 / (6 ln 2)), up to the localization length of each channel. Chirality
only protects c_R - c_L = 2 at the junction. Hence:
    - Ef = 0 (inside the VP gap): only the two chiral modes cross the Fermi level, l^2 i / alpha -> 2.
    - Ef in the first VP band of the w = 6 junction (Delta_1 = 0.54 < Ef < Delta_2 = 0.72): the two degenerate VP
      bands add a right and a left mover each, l^2 i / alpha -> 6 in the clean junction. With disorder these
      counter-propagating pairs backscatter and localize, and the information should drop back to the protected
      value 2 beyond their localization length.
The abrupt junction (no VP states) is the reference. Both Fermi levels use the same diagonalization, and for each
disorder strength and realization the same V is used for the two junctions.

The samples are taller than in 05_junctions-disorder.py (Nx x Ny = 40 x 96, strips of length Ny / 2 = 48) to reach
the scales where the VP channels are localized.

Output: data/07_junctions-fermi-level.h5 (figure: plotting/fig7-VP-fermi-level.py)
"""

#%% Modules setup

# Math
import numpy as np

# Logging
import logging
import time

# Modules
from modules.functions import *
from modules.lattice import Lattice_2d
from modules.qwz_model import QWZ_Hamiltonian_Kwant, mass_junction, anderson_disorder, check_site_order
from modules.opdm import spectrum, OPDM
from modules.info_lattice import GaussianState, strip_local_information, average_strip_information
from modules.logging_config import setup_logging

setup_logging()
loger_main = logging.getLogger(__name__)


#%% Variables
t                 = 1.                                # Hopping amplitude
M0                = 1.                                # Bulk mass (M_left = -M0 -> C = +1, M_right = M0 -> C = -1)
width_list        = [0., 6.]                          # Widths of the junction (0: abrupt)
Ef_list           = [0., 0.63]                        # Fermi levels: VP gap, first VP band of the w = 6 junction
Nx                = 40                                # Sample
Ny                = 96
x0                = (Nx - 1) / 2                      # Position of the junction
W_list            = [0., 1., 2., 3.]                  # Disorder strengths
n_realizations    = 6                                 # Disorder realizations (1 for W = 0)
seed              = 2028                              # Seed of the disorder realizations
W_edge            = 4                                 # Width of the strip at the left edge
W_junction        = 16                                # Width of the strip around the junction
strips            = {'left': (0, W_edge),                                 # (first column, width)
                     'junction': (int(np.ceil(x0 - W_junction / 2)), W_junction)}
n_jobs            = 10                                # Parallel processes


#%% Functions

def strip_information(lattice, state, strip):
    x_start, W = strip
    y0, L = lattice.Ny // 4, lattice.Ny // 2
    i_strip = strip_local_information(state, lattice.site_grid(x_start, y0, W, L), n_jobs=n_jobs)
    return average_strip_information(i_strip)


#%% Main
lattice = Lattice_2d(Nx=Nx, Ny=Ny)
lattice.build_lattice()
results = {}

for iW, W in enumerate(W_list):
    n_real = 1 if W == 0 else n_realizations
    results[W] = {f'width={w}': {f'i_{name}_Ef={Ef}': [] for name in strips for Ef in Ef_list} for w in width_list}

    for r in range(n_real):
        start = time.time()
        V = anderson_disorder(lattice.Nsites, W, np.random.default_rng([seed, iW, r]))
        for width in width_list:
            M = (lambda xx, yy, w=width: mass_junction(xx, -M0, M0, x0, w))
            syst = QWZ_Hamiltonian_Kwant(lattice, {'t': t, 'M': M, 'V': V}).finalized()
            check_site_order(syst)
            energy, eigenstates = spectrum(syst.hamiltonian_submatrix())
            for Ef in Ef_list:
                state = GaussianState(OPDM(energy, eigenstates, Ef=Ef))
                for name, strip in strips.items():
                    results[W][f'width={width}'][f'i_{name}_Ef={Ef}'].append(strip_information(lattice, state, strip))
                del state
            del eigenstates
        loger_main.info(f'W = {W}: realization {r + 1}/{n_real} done in {time.time() - start:.0f}s')

    for key in results[W]:
        results[W][key] = {name: np.array(value) for name, value in results[W][key].items()}


#%% Saving data
data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
filepath = os.path.join(data_dir, '07_junctions-fermi-level.h5')

with h5py.File(filepath, 'w') as f:
    simulation = f.create_group('Simulation')
    for W in W_list:
        group_W = simulation.create_group(f'W={W}')
        for key, value in results[W].items():
            store_my_dict(group_W.create_group(key), value)

    parameters = f.create_group('Parameters')
    store_my_data(parameters, 't', t)
    store_my_data(parameters, 'M0', M0)
    store_my_data(parameters, 'width_list', width_list)
    store_my_data(parameters, 'Ef_list', Ef_list)
    store_my_data(parameters, 'Nx', Nx)
    store_my_data(parameters, 'Ny', Ny)
    store_my_data(parameters, 'x0', x0)
    store_my_data(parameters, 'W_list', W_list)
    store_my_data(parameters, 'n_realizations', n_realizations)
    store_my_data(parameters, 'seed', seed)
    store_my_data(parameters, 'W_edge', W_edge)
    store_my_data(parameters, 'W_junction', W_junction)
    for name, strip in strips.items():
        store_my_data(parameters, f'strip_{name}', strip)

loger_main.info(f'Data saved in {filepath}')

"""
Simulation 4b: local Chern marker and full 2D information lattice of the disordered junctions.

Same junctions and disorder as 05_junctions-disorder.py, on the Nx x Ny sample of 04_junctions.py. For each disorder
strength we take one realization V (the same for the three junctions) and compute the local Chern marker and the
full information lattice. The marker is also averaged over n_marker realizations.

Output: data/06_junctions-disorder-lattice.h5 (figure: plotting/fig5-junctions-disorder.py)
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
from modules.topology import local_chern_marker
from modules.info_lattice import GaussianState, InfoLattice2d
from modules.logging_config import setup_logging

setup_logging()
loger_main = logging.getLogger(__name__)


#%% Variables
t                 = 1.                                # Hopping amplitude
M0                = 1.                                # Bulk mass (M_left = -M0 -> C = +1, M_right = M0 -> C = -1)
width_list        = [0., 3., 6.]                      # Widths of the junction (0: abrupt)
Nx                = 40                                # Sample
Ny                = 24
x0                = (Nx - 1) / 2                      # Position of the junction
W_list            = [2., 3.]                          # Disorder strengths
n_marker          = 20                                # Realizations for the averaged marker
seed              = 2027                              # Seed of the disorder realizations
n_jobs            = 10                                # Parallel processes


#%% Main
lattice = Lattice_2d(Nx=Nx, Ny=Ny)
lattice.build_lattice()
results = {}


def ground_state(M, V):
    syst = QWZ_Hamiltonian_Kwant(lattice, {'t': t, 'M': M, 'V': V}).finalized()
    check_site_order(syst)
    energy, eigenstates = spectrum(syst.hamiltonian_submatrix())
    return energy, OPDM(energy, eigenstates)


for iW, W in enumerate(W_list):
    results[W] = {}
    V_list = [anderson_disorder(lattice.Nsites, W, np.random.default_rng([seed, iW, r])) for r in range(n_marker)]
    results[W]['V'] = V_list[0]

    for width in width_list:
        start = time.time()
        res = results[W][f'width={width}'] = {}
        M = (lambda xx, yy, w=width: mass_junction(xx, -M0, M0, x0, w))
        res['mass'] = M(np.arange(Nx), 0)

        # Disorder-averaged marker
        markers = [local_chern_marker(ground_state(M, V)[1], lattice.x, lattice.y) for V in V_list]
        res['marker_avg'] = np.mean(markers, axis=0)
        res['marker'] = markers[0]

        # Full information lattice of the first realization
        energy, rho = ground_state(M, V_list[0])
        res['energy'] = energy
        info_lattice = InfoLattice2d(lattice.site_grid())
        info_lattice.compute(GaussianState(rho), n_jobs=n_jobs)
        res['i_local'] = info_lattice.i_local
        loger_main.info(f'W = {W}, width {width}: done in {time.time() - start:.0f}s | total information = '
                        f'{info_lattice.total_information():.6f} (expected {2 * lattice.Nsites})')


#%% Saving data
data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
filepath = os.path.join(data_dir, '06_junctions-disorder-lattice.h5')

with h5py.File(filepath, 'w') as f:
    simulation = f.create_group('Simulation')
    store_my_data(simulation, 'x', lattice.x)
    store_my_data(simulation, 'y', lattice.y)
    for W in W_list:
        group_W = simulation.create_group(f'W={W}')
        store_my_data(group_W, 'V', results[W]['V'])
        for width in width_list:
            store_my_dict(group_W.create_group(f'width={width}'), results[W][f'width={width}'])

    parameters = f.create_group('Parameters')
    store_my_data(parameters, 't', t)
    store_my_data(parameters, 'M0', M0)
    store_my_data(parameters, 'width_list', width_list)
    store_my_data(parameters, 'Nx', Nx)
    store_my_data(parameters, 'Ny', Ny)
    store_my_data(parameters, 'x0', x0)
    store_my_data(parameters, 'W_list', W_list)
    store_my_data(parameters, 'n_marker', n_marker)
    store_my_data(parameters, 'seed', seed)

loger_main.info(f'Data saved in {filepath}')

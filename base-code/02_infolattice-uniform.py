"""
Simulation 2: 2D information lattice of the QWZ ground state in a uniform phase (C = +1, -1, 0).

    - Full information lattice (all rectangles) of an Nx x Ny sample with open boundaries.
    - Quasi-1D information along the left edge (Fig. 10 of arXiv:2512.20793): local information inside a strip of
      width W_edge along the left edge, covering the central half of the edge (no corners), on samples of
      increasing height. For a chiral edge with central charge c, the average local information decays as
          i^l = alpha / l^2,   alpha = c / (6 ln 2)   (c = 1 here).

The ground state is Gaussian, so everything follows from the OPDM (see modules/info_lattice.py).

Output: data/02_infolattice-uniform.h5 (figure: plotting/fig2-infolattice-uniform.py)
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
from modules.qwz_model import QWZ_Hamiltonian_Kwant, check_site_order
from modules.opdm import spectrum, OPDM
from modules.info_lattice import GaussianState, InfoLattice2d, strip_local_information, average_strip_information
from modules.logging_config import setup_logging

setup_logging()
loger_main = logging.getLogger(__name__)


#%% Variables
t                 = 1.                                # Hopping amplitude
M_list            = [-1., 1., 3.]                     # Masses giving C = +1, -1, 0
Nx                = 30                                # Sample for the full information lattice
Ny                = 30
Ny_edge_list      = [30, 48, 96]                      # Heights of the samples used for the edge information
W_edge            = 4                                 # Width of the edge strip (zeta + 1 in the paper)
n_jobs            = 10                                # Parallel processes


#%% Functions

def ground_state(Nx, Ny, M):
    lattice = Lattice_2d(Nx=Nx, Ny=Ny)
    lattice.build_lattice()
    syst = QWZ_Hamiltonian_Kwant(lattice, {'t': t, 'M': M}).finalized()
    check_site_order(syst)
    energy, eigenstates = spectrum(syst.hamiltonian_submatrix())
    return lattice, GaussianState(OPDM(energy, eigenstates))


#%% Main

results = {}
for M in M_list:
    results[M] = {}

    # Full information lattice
    start = time.time()
    lattice, state = ground_state(Nx, Ny, M)
    info_lattice = InfoLattice2d(lattice.site_grid())
    info_lattice.compute(state, n_jobs=n_jobs)
    loger_main.info(f'M = {M}: information lattice done in {time.time() - start:.0f}s | total information = '
                    f'{info_lattice.total_information():.6f} (expected {2 * lattice.Nsites})')
    results[M]['i_local'] = info_lattice.i_local
    results[M]['i_vn'] = info_lattice.i_vn

    # Information along the left edge, central half of the edge
    for Ny_edge in Ny_edge_list:
        start = time.time()
        lattice, state = (lattice, state) if Ny_edge == Ny else ground_state(Nx, Ny_edge, M)
        y0, L = Ny_edge // 4, Ny_edge // 2
        i_strip = strip_local_information(state, lattice.site_grid(0, y0, W_edge, L), n_jobs=n_jobs)
        results[M][f'i_edge_Ny={Ny_edge}'] = average_strip_information(i_strip)
        loger_main.info(f'M = {M}: edge information on a {Nx}x{Ny_edge} sample done in {time.time() - start:.0f}s')


#%% Saving data
data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
filepath = os.path.join(data_dir, '02_infolattice-uniform.h5')

with h5py.File(filepath, 'w') as f:
    simulation = f.create_group('Simulation')
    for M in M_list:
        group = simulation.create_group(f'M={M}')
        store_my_dict(group, results[M])

    parameters = f.create_group('Parameters')
    store_my_data(parameters, 't', t)
    store_my_data(parameters, 'M_list', M_list)
    store_my_data(parameters, 'Nx', Nx)
    store_my_data(parameters, 'Ny', Ny)
    store_my_data(parameters, 'Ny_edge_list', Ny_edge_list)
    store_my_data(parameters, 'W_edge', W_edge)

loger_main.info(f'Data saved in {filepath}')

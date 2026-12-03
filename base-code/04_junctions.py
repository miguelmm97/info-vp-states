"""
Simulation 3b: junctions between C = +1 and C = -1 QWZ insulators, with an abrupt and two smooth interfaces.

Mass profile along x (uniform along y):
    M(x) = M0 tanh((x - x0) / width),   M_left = -M0 (C = +1),  M_right = +M0 (C = -1),
with width = 0 (abrupt: only the two chiral interface modes) and two smooth junctions hosting an increasing number
of Volkov-Pankratov (VP) states (see 03_junction-spectra.py).

For each junction we compute, with open boundary conditions:
    - the local Chern marker on an Nx x Ny sample,
    - the full 2D information lattice of the same sample,
    - the quasi-1D information along vertical strips (central half of the sample height, no corners) at the
      left edge (C = +1), the right edge (C = -1) and around the junction, on samples of increasing height.
A strip of the same width as the junction strip in the bulk of a uniform sample is stored as a reference for the
bulk contribution.

Output: data/04_junctions.h5 (figures: plotting/fig3-junctions.py, plotting/fig4-VP-states.py)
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
from modules.qwz_model import QWZ_Hamiltonian_Kwant, mass_junction, check_site_order
from modules.opdm import spectrum, OPDM
from modules.topology import local_chern_marker
from modules.info_lattice import GaussianState, InfoLattice2d, strip_local_information, average_strip_information
from modules.logging_config import setup_logging

setup_logging()
loger_main = logging.getLogger(__name__)


#%% Variables
t                 = 1.                                # Hopping amplitude
M0                = 1.                                # Bulk mass (M_left = -M0 -> C = +1, M_right = M0 -> C = -1)
width_list        = [0., 3., 6.]                      # Widths of the junction (0: abrupt)
Nx                = 40                                # Sample for the marker and the full information lattice
Ny                = 24
x0                = (Nx - 1) / 2                      # Position of the junction
Ny_strip_list     = [24, 48, 96]                      # Heights of the samples used for the strips
W_edge            = 4                                 # Width of the strips at the outer edges
W_junction        = 16                                # Width of the strip around the junction
strips            = {'left': (0, W_edge),                                 # (first column, width)
                     'right': (Nx - W_edge, W_edge),
                     'junction': (int(np.ceil(x0 - W_junction / 2)), W_junction)}
n_jobs            = 10                                # Parallel processes


#%% Functions

def ground_state(Nx, Ny, M):
    lattice = Lattice_2d(Nx=Nx, Ny=Ny)
    lattice.build_lattice()
    syst = QWZ_Hamiltonian_Kwant(lattice, {'t': t, 'M': M}).finalized()
    check_site_order(syst)
    energy, eigenstates = spectrum(syst.hamiltonian_submatrix())
    rho = OPDM(energy, eigenstates)
    return lattice, energy, rho


def strip_information(lattice, state, strip):
    x_start, W = strip
    y0, L = lattice.Ny // 4, lattice.Ny // 2
    i_strip = strip_local_information(state, lattice.site_grid(x_start, y0, W, L), n_jobs=n_jobs)
    return average_strip_information(i_strip)


#%% Main
sample = Lattice_2d(Nx=Nx, Ny=Ny)
sample.build_lattice()
results = {}

for width in width_list:
    results[width] = {}
    M = (lambda xx, yy, w=width: mass_junction(xx, -M0, M0, x0, w))

    # Marker and full information lattice of the Nx x Ny sample
    start = time.time()
    lattice, energy, rho = ground_state(Nx, Ny, M)
    state = GaussianState(rho)
    results[width]['mass'] = M(np.arange(Nx), 0)
    results[width]['energy'] = energy
    results[width]['marker'] = local_chern_marker(rho, lattice.x, lattice.y)
    info_lattice = InfoLattice2d(lattice.site_grid())
    info_lattice.compute(state, n_jobs=n_jobs)
    results[width]['i_local'] = info_lattice.i_local
    results[width]['i_vn'] = info_lattice.i_vn
    loger_main.info(f'Width {width}: information lattice done in {time.time() - start:.0f}s | total information = '
                    f'{info_lattice.total_information():.6f} (expected {2 * lattice.Nsites})')

    # Strips on samples of increasing height
    for Ny_strip in Ny_strip_list:
        start = time.time()
        if Ny_strip != Ny:
            lattice, energy, rho = ground_state(Nx, Ny_strip, M)
            state = GaussianState(rho)
        for name, strip in strips.items():
            results[width][f'i_{name}_Ny={Ny_strip}'] = strip_information(lattice, state, strip)
        loger_main.info(f'Width {width}: strips on a {Nx}x{Ny_strip} sample done in {time.time() - start:.0f}s')
        del rho, state

# Bulk reference: junction-sized strip in a uniform C = +1 sample
results['reference'] = {}
for Ny_strip in Ny_strip_list:
    lattice, energy, rho = ground_state(Nx, Ny_strip, -M0)
    state = GaussianState(rho)
    results['reference'][f'i_bulk_Ny={Ny_strip}'] = strip_information(lattice, state, strips['junction'])
    results['reference'][f'i_edge_Ny={Ny_strip}'] = strip_information(lattice, state, strips['left'])
    loger_main.info(f'Reference strips on a {Nx}x{Ny_strip} uniform sample done')


#%% Saving data
data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
filepath = os.path.join(data_dir, '04_junctions.h5')

with h5py.File(filepath, 'w') as f:
    simulation = f.create_group('Simulation')
    store_my_data(simulation, 'x', sample.x)
    store_my_data(simulation, 'y', sample.y)
    for width in width_list:
        group = simulation.create_group(f'width={width}')
        store_my_dict(group, results[width])
    group = simulation.create_group('reference')
    store_my_dict(group, results['reference'])

    parameters = f.create_group('Parameters')
    store_my_data(parameters, 't', t)
    store_my_data(parameters, 'M0', M0)
    store_my_data(parameters, 'width_list', width_list)
    store_my_data(parameters, 'Nx', Nx)
    store_my_data(parameters, 'Ny', Ny)
    store_my_data(parameters, 'x0', x0)
    store_my_data(parameters, 'Ny_strip_list', Ny_strip_list)
    store_my_data(parameters, 'W_edge', W_edge)
    store_my_data(parameters, 'W_junction', W_junction)
    for name, strip in strips.items():
        store_my_data(parameters, f'strip_{name}', strip)

loger_main.info(f'Data saved in {filepath}')

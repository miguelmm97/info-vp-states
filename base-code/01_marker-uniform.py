"""
Simulation 1: local Chern marker of the QWZ model in a uniform phase, with open boundary conditions.

For the three phases C = +1 (M = -1), C = -1 (M = +1) and C = 0 (M = 3) we compute the local Chern marker over the
whole sample and check that
    - its bulk average reproduces the Chern number computed in momentum space (Fukui-Hatsugai-Suzuki),
    - it adds up to zero over the sample (the bulk value is compensated at the edges).
The three masses have the same bulk gap (2|d|_min = 2).

Output: data/01_marker-uniform.h5 (figure: plotting/fig1-marker-uniform.py)
"""

#%% Modules setup

# Math
import numpy as np

# Logging
import logging

# Modules
from modules.functions import *
from modules.lattice import Lattice_2d
from modules.qwz_model import QWZ_Hamiltonian_Kwant, QWZ_bloch_Hamiltonian, check_site_order
from modules.opdm import spectrum, OPDM
from modules.topology import local_chern_marker, bulk_avg_marker, chern_number_FHS
from modules.logging_config import setup_logging

setup_logging()
loger_main = logging.getLogger(__name__)


#%% Variables
t                 = 1.                                # Hopping amplitude
M_list            = [-1., 1., 3.]                     # Masses giving C = +1, -1, 0
Nx                = 30                                # Number of sites along x
Ny                = 30                                # Number of sites along y
cutoff_bulk       = 0.25                              # Fraction of the sample excluded from the bulk average
Nk                = 60                                # k-points per direction for the FHS Chern number


#%% Main

lattice = Lattice_2d(Nx=Nx, Ny=Ny)
lattice.build_lattice()

results = {}
for M in M_list:

    # Chern number in momentum space
    C_FHS = chern_number_FHS(lambda kx, ky: QWZ_bloch_Hamiltonian(kx, ky, M, t), Nk=Nk)

    # Ground state with open boundaries
    loger_main.info(f'M = {M}: calculating ground state...')
    syst = QWZ_Hamiltonian_Kwant(lattice, {'t': t, 'M': M}).finalized()
    check_site_order(syst)
    energy, eigenstates = spectrum(syst.hamiltonian_submatrix())
    rho = OPDM(energy, eigenstates)

    # Local Chern marker
    marker = local_chern_marker(rho, lattice.x, lattice.y)
    avg_bulk = bulk_avg_marker(lattice.x, lattice.y, marker, Nx, Ny, cutoff_x=cutoff_bulk, cutoff_y=cutoff_bulk)
    loger_main.info(f'M = {M}: C (FHS) = {C_FHS:.4f} | bulk marker = {avg_bulk:.4f} | '
                    f'total marker = {np.sum(marker):.2e}')
    results[M] = {'marker': marker, 'energy': energy, 'C_FHS': C_FHS, 'avg_bulk': avg_bulk,
                  'total': np.sum(marker)}


#%% Saving data
data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
filepath = os.path.join(data_dir, '01_marker-uniform.h5')

with h5py.File(filepath, 'w') as f:
    simulation = f.create_group('Simulation')
    store_my_data(simulation, 'x', lattice.x)
    store_my_data(simulation, 'y', lattice.y)
    for M in M_list:
        group = simulation.create_group(f'M={M}')
        store_my_dict(group, results[M])

    parameters = f.create_group('Parameters')
    store_my_data(parameters, 't', t)
    store_my_data(parameters, 'M_list', M_list)
    store_my_data(parameters, 'Nx', Nx)
    store_my_data(parameters, 'Ny', Ny)
    store_my_data(parameters, 'cutoff_bulk', cutoff_bulk)
    store_my_data(parameters, 'Nk', Nk)

loger_main.info(f'Data saved in {filepath}')

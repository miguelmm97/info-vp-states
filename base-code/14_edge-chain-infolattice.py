"""
Simulation 9: 1D information lattice of the chain made of the top and bottom edges of the junction sample, for the
two-loop toy (modules/loop_network.py) and for the QWZ junction with the staggered-mass mixer of
base-code/12_junction-transmission-info.py, as a function of the transmission T between the two loops.

The chain runs along x; its site x is the supersite made of the top rows (y = Ny - 2, Ny - 1) and the bottom rows
(y = 0, 1) of column x, which hold the top and bottom edge states. Blocks inside one domain contain the top and bottom
edges of the same loop; blocks that cross the junction contain the top-left / bottom-right and top-right /
bottom-left pairs, which are only correlated through the transmission between the loops.

Stored: i_chain[T, l, n], the quasi-1D local information of the block of columns n .. n + l (zero for n >= Nx - l),
for both models; for QWZ the mixer strengths V0 (T = sin^2(12 V0); the kwant T_net is in data/12).

Output: data/14_edge-chain-infolattice.h5 (figure: plotting/fig14-edge-chain-infolattice.py)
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
from modules.info_lattice import GaussianState, strip_local_information
from modules.loop_network import sample_opdm
from modules.logging_config import setup_logging

setup_logging()
loger_main = logging.getLogger(__name__)


#%% Variables
t                 = 1.                                # Hopping amplitude
M0                = 1.                                # Bulk mass (M_left = -M0 -> C = +1, M_right = M0 -> C = -1)
Nx                = 40                                # Sample
Ny                = 24
x0                = (Nx - 1) / 2                      # Position of the junction
T_list            = np.linspace(0, 1, 11)             # Transmissions (toy) and target transmissions (mixer)
mixer_columns     = (19, 20)                          # Columns and rows of the staggered mass (as in 12)
mixer_rows        = (4, 19)
edge_rows         = [0, 1, Ny - 2, Ny - 1]            # Rows of each supersite of the chain


#%% Main
chain_grid = np.array([[x + Nx * y for x in range(Nx)] for y in edge_rows])     # (rows, columns): supersite = column
results = {'toy': [], 'qwz': []}

# Toy
for T in T_list:
    rho, _ = sample_opdm(Nx, Ny, T)
    results['toy'].append(strip_local_information(GaussianState(rho, norbs=1), chain_grid, norbs=1))
    loger_main.info(f'Toy, T = {T:.1f} done')

# QWZ junction with the mixer
lattice = Lattice_2d(Nx=Nx, Ny=Ny)
lattice.build_lattice()
V0_list = np.arcsin(np.sqrt(T_list)) / (0.75 * (mixer_rows[1] - mixer_rows[0] + 1))
for V0 in V0_list:
    start = time.time()

    def M(xx, yy, V0=V0):
        mixer = int(xx) in mixer_columns and mixer_rows[0] <= yy <= mixer_rows[1]
        return mass_junction(xx, -M0, M0, x0, 0.) + (V0 * (-1) ** (int(xx) + int(yy)) if mixer else 0.)

    syst = QWZ_Hamiltonian_Kwant(lattice, {'t': t, 'M': M, 'V': None}).finalized()
    check_site_order(syst)
    energy, eigenstates = spectrum(syst.hamiltonian_submatrix())
    results['qwz'].append(strip_local_information(GaussianState(OPDM(energy, eigenstates)), chain_grid))
    loger_main.info(f'QWZ, V0 = {V0:.4f} (T = {np.sin(12 * V0) ** 2:.2f}) done ({time.time() - start:.0f}s)')

results = {name: np.array(value) for name, value in results.items()}
for name, i_chain in results.items():
    cross = [np.sum([i_chain[k, l, n] for l in range(Nx) for n in range(Nx - l) if n <= 18 and n + l >= 21])
             for k in range(len(T_list))]
    loger_main.info(f'{name}: information in the blocks from columns <= 18 to columns >= 21 vs T: '
                    f'{np.array2string(np.array(cross), precision=4)}')


#%% Saving data
data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
filepath = os.path.join(data_dir, '14_edge-chain-infolattice.h5')

with h5py.File(filepath, 'w') as f:
    simulation = f.create_group('Simulation')
    store_my_data(simulation, 'i_chain_toy', results['toy'])
    store_my_data(simulation, 'i_chain_qwz', results['qwz'])

    parameters = f.create_group('Parameters')
    store_my_data(parameters, 't', t)
    store_my_data(parameters, 'M0', M0)
    store_my_data(parameters, 'Nx', Nx)
    store_my_data(parameters, 'Ny', Ny)
    store_my_data(parameters, 'x0', x0)
    store_my_data(parameters, 'T_list', T_list)
    store_my_data(parameters, 'V0_list', V0_list)
    store_my_data(parameters, 'mixer_columns', mixer_columns)
    store_my_data(parameters, 'mixer_rows', mixer_rows)
    store_my_data(parameters, 'edge_rows', edge_rows)

loger_main.info(f'Data saved in {filepath}')

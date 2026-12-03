"""
Simulation 11: 1D information lattice of the edge chain (as in 14_edge-chain-infolattice.py) for the disordered QWZ
junction sample of 11_junction-loops-spectra.py: 40 x 24, M0 = 1, abrupt and w = 6 junctions, one disorder pattern v
(seed 2032) scaled by W, Fermi level E = 0. The transmission between the loops for these samples (kwant, T_net) is in
data/11_junction-loops-spectra.h5.

The chain runs along x; its site x is rows 0, 1, 22, 23 of column x (top and bottom edges). For each sample we also
store the in-gap edge levels just below and above E = 0 (as in 12_junction-transmission-info.py), to tell whether the
Fermi level falls between two pairs of levels or inside a split pair.

Output: data/16_junction-edge-chain.h5 (figure: plotting/fig16-junction-edge-chain.py)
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
from modules.logging_config import setup_logging

setup_logging()
loger_main = logging.getLogger(__name__)


#%% Variables (sample as in 11_junction-loops-spectra.py)
t                 = 1.                                # Hopping amplitude
M0                = 1.                                # Bulk mass (M_left = -M0 -> C = +1, M_right = M0 -> C = -1)
width_list        = [0., 6.]                          # Widths of the junction (0: abrupt)
Nx                = 40                                # Sample
Ny                = 24
x0                = (Nx - 1) / 2                      # Position of the junction
W_list            = np.round(np.linspace(0, 3, 31), 2)  # Disorder strengths (every other W of 11)
seed              = 2032                              # Seed of the disorder pattern (as in 11)
edge_rows         = [0, 1, Ny - 2, Ny - 1]            # Rows of each supersite of the chain
edge_depth        = 2                                 # Outer edges: sites within edge_depth of the boundary...
junction_distance = 8                                 # ... and more than junction_distance from the junction
E_window          = 0.4                               # In-gap levels |E| < E_window


#%% Main
lattice = Lattice_2d(Nx=Nx, Ny=Ny)
lattice.build_lattice()
x, y = lattice.x, lattice.y
outer = (x < edge_depth) | (x > Nx - 1 - edge_depth) | (y < edge_depth) | (y > Ny - 1 - edge_depth)
edges = outer & (np.abs(x - x0) > junction_distance)
v = np.random.default_rng(seed).uniform(-0.5, 0.5, lattice.Nsites)
chain_grid = np.array([[xx + Nx * yy for xx in range(Nx)] for yy in edge_rows])

results = {}
for width in width_list:
    M = (lambda xx, yy, w=width: mass_junction(xx, -M0, M0, x0, w))
    i_chain, levels = [], []
    for W in W_list:
        start = time.time()
        syst = QWZ_Hamiltonian_Kwant(lattice, {'t': t, 'M': M, 'V': W * v}).finalized()
        check_site_order(syst)
        energy, eigenstates = spectrum(syst.hamiltonian_submatrix())
        i_chain.append(strip_local_information(GaussianState(OPDM(energy, eigenstates)), chain_grid))

        # In-gap edge levels: the three just below and the three just above E = 0
        weight = np.sum(np.abs(eigenstates.reshape(lattice.Nsites, 2, -1)) ** 2, axis=1)[edges].sum(axis=0)
        E = energy[(np.abs(energy) < E_window) & (weight > 0.3)]
        below, above = E[E < 0][-3:], E[E > 0][:3]
        levels.append(np.concatenate([np.pad(below, (3 - len(below), 0), constant_values=np.nan),
                                      np.pad(above, (0, 3 - len(above)), constant_values=np.nan)]))
        loger_main.info(f'width = {width}, W = {W:.1f} done ({time.time() - start:.0f}s)')
    results[f'width={width}'] = {'i_chain': np.array(i_chain), 'levels': np.array(levels)}


#%% Saving data
data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
filepath = os.path.join(data_dir, '16_junction-edge-chain.h5')

with h5py.File(filepath, 'w') as f:
    simulation = f.create_group('Simulation')
    for key, value in results.items():
        store_my_dict(simulation.create_group(key), value)

    parameters = f.create_group('Parameters')
    store_my_data(parameters, 't', t)
    store_my_data(parameters, 'M0', M0)
    store_my_data(parameters, 'width_list', width_list)
    store_my_data(parameters, 'Nx', Nx)
    store_my_data(parameters, 'Ny', Ny)
    store_my_data(parameters, 'x0', x0)
    store_my_data(parameters, 'W_list', W_list)
    store_my_data(parameters, 'seed', seed)
    store_my_data(parameters, 'edge_rows', edge_rows)

loger_main.info(f'Data saved in {filepath}')

"""
Simulation 10: is the convex dependence on T of the information crossing the junction (Fig. 14(h)) caused by the
short loops? Toy model only (modules/loop_network.py), same chain as in 14_edge-chain-infolattice.py: site x of the
chain is rows 0, 1, Ny - 2, Ny - 1 of column x of an Nx = 40 wide sample.

Two ways of making the loops longer:
    - taller: the toy on Nx x Ny samples with Ny = 24 ... 500 (loop length 2 Ny + 36). The junction gets longer
      too, so the distances between the top and bottom edges (which are joined through the junction) grow with the
      loop: the ratio of these distances to the loop length stays the same,
    - side edges: the 40 x 24 geometry, junction and node unchanged, with `extra` additional sites inserted in the
      middle of the left side edge of the left loop and of the right side edge of the right loop (loop length
      84 + extra). The added sites are not on the chain, which sees exactly the same geometry as in Fig. 14.

Stored: i_chain[T, l, n] for every geometry.

Output: data/15_toy-loop-length.h5 (figure: plotting/fig15-toy-loop-length.py)
"""

#%% Modules setup

# Math
import numpy as np

# Logging
import logging

# Modules
from modules.functions import *
from modules.info_lattice import GaussianState, strip_local_information
from modules.loop_network import filled_states, ring_sites
from modules.logging_config import setup_logging

setup_logging()
loger_main = logging.getLogger(__name__)


#%% Variables
Nx         = 40                                       # Width of the sample
T_list     = np.linspace(0, 1, 11)                    # Transmissions at the node
Ny_list    = [24, 48, 96, 200, 500]                   # Taller samples
extra_list = [0, 100, 400, 1000, 4000]                # Extra sites in the side edges (Ny = 24)


#%% Functions

def chain_information(rings, Ny, T):
    """
    Information lattice of the chain (rows 0, 1, Ny - 2, Ny - 1 of each column) for two rings given as lists of
    (x, y), or None for sites that are not on the sample.
    """
    rows = [0, 1, Ny - 2, Ny - 1]
    chain_index = {(x, y): x + Nx * w for w, y in enumerate(rows) for x in range(Nx)}
    L = len(rings[0])
    phi = np.zeros((len(chain_index), L), dtype=complex)
    for a, ring in enumerate(rings):
        positions = [(s, chain_index[site]) for s, site in enumerate(ring) if site in chain_index]
        s, c = np.array(positions).T
        phi[c] = filled_states(L, T, s)[a * len(s): (a + 1) * len(s)]
    rho = phi @ phi.conj().T
    grid = np.arange(len(chain_index)).reshape(len(rows), Nx)
    return strip_local_information(GaussianState(rho, norbs=1), grid, norbs=1)


def longer_side_edges(extra):
    """ Rings of the 40 x 24 sample with extra sites (None) inserted in the middle of their outer side edges."""
    left, right = ring_sites(Nx, 24)
    middle = left.index((0, 11)) + 1
    left = left[:middle] + [None] * extra + left[middle:]
    right = [None if site is None else (Nx - 1 - site[0], site[1]) for site in left]
    return left, right


#%% Main
results = {}
for Ny in Ny_list:
    results[f'taller/Ny={Ny}'] = np.array([chain_information(ring_sites(Nx, Ny), Ny, T) for T in T_list])
    loger_main.info(f'Taller sample Ny = {Ny} (loop length {len(ring_sites(Nx, Ny)[0])}) done')
for extra in extra_list:
    results[f'side_edges/extra={extra}'] = np.array([chain_information(longer_side_edges(extra), 24, T)
                                                     for T in T_list])
    loger_main.info(f'Side edges + {extra} (loop length {84 + extra}) done')

for key, i_chain in results.items():
    diamond = np.array([sum(i_chain[k, l, n] for l in range(Nx) for n in range(Nx - l) if n <= 17 and n + l >= 22)
                        for k in range(len(T_list))])
    loger_main.info(f'{key}: diamond at T = 1: {diamond[-1]:.3e}, normalized at T = 0.25, 0.5, 0.75: '
                    f'{np.interp(0.25, T_list, diamond) / diamond[-1]:.3f}, {diamond[5] / diamond[-1]:.3f}, '
                    f'{np.interp(0.75, T_list, diamond) / diamond[-1]:.3f}')


#%% Saving data
data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
filepath = os.path.join(data_dir, '15_toy-loop-length.h5')

with h5py.File(filepath, 'w') as f:
    simulation = f.create_group('Simulation')
    for key, value in results.items():
        store_my_data(simulation, key, value)

    parameters = f.create_group('Parameters')
    store_my_data(parameters, 'Nx', Nx)
    store_my_data(parameters, 'T_list', T_list)
    store_my_data(parameters, 'Ny_list', Ny_list)
    store_my_data(parameters, 'extra_list', extra_list)

loger_main.info(f'Data saved in {filepath}')

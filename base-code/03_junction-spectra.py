"""
Simulation 3a: band structure of the C = +1 | C = -1 junctions, to identify the Volkov-Pankratov (VP) states.

Ribbon geometry: finite along x (same width Nx as the samples of 04_junctions.py) and infinite along y, with the
mass profile
    M(x) = M0 tanh((x - x0) / width)      (M_left = -M0 -> C = +1, M_right = +M0 -> C = -1),
and width = 0 for the abrupt junction. Besides the two chiral interface modes (|Delta C| = 2, one from each Dirac
cone at (pi, 0) and (0, pi)), smooth junctions host massive VP bands with gaps Delta_n < M0 (bulk gap). The
continuum prediction for the tanh profile is stored for comparison (qwz_model.VP_gaps).

For each state we store its energy, mean position <x> and spread sigma_x, used to tell apart states localized at
the junction, at the outer edges, or in the bulk.

Output: data/03_junction-spectra.h5 (figure: plotting/fig4-VP-states.py)
"""

#%% Modules setup

# Math
import numpy as np

# Logging
import logging

# Modules
from modules.functions import *
from modules.qwz_model import QWZ_ribbon_Kwant, mass_junction, VP_gaps
from modules.logging_config import setup_logging

setup_logging()
loger_main = logging.getLogger(__name__)


#%% Variables
t                 = 1.                                # Hopping amplitude
M0                = 1.                                # Bulk mass (M_left = -M0, M_right = M0)
width_list        = [0., 3., 6.]                      # Widths of the junction (0: abrupt)
Nx                = 40                                # Width of the ribbon
x0                = (Nx - 1) / 2                      # Position of the junction
Nk                = 301                               # Number of ky points in [-pi, pi]


#%% Main
ky_list = np.linspace(-np.pi, np.pi, Nk)
x = np.arange(Nx)
results = {}

for width in width_list:
    loger_main.info(f'Junction width {width}: calculating bands...')
    M = (lambda xx, yy, w=width: mass_junction(xx, -M0, M0, x0, w))
    ribbon = QWZ_ribbon_Kwant(Nx, {'t': t, 'M': M}).finalized()
    H0, T = ribbon.cell_hamiltonian(), ribbon.inter_cell_hopping()

    energy = np.zeros((Nk, 2 * Nx))
    x_mean = np.zeros((Nk, 2 * Nx))
    x_spread = np.zeros((Nk, 2 * Nx))
    for i, ky in enumerate(ky_list):
        H = H0 + T * np.exp(-1j * ky) + T.conj().T * np.exp(1j * ky)
        energy[i], states = np.linalg.eigh(H)
        weight = np.sum(np.abs(states.reshape(Nx, 2, -1)) ** 2, axis=1)
        x_mean[i] = x @ weight
        x_spread[i] = np.sqrt(np.abs((x ** 2) @ weight - x_mean[i] ** 2))

    # Gaps of the interface bands at the Dirac points (ky = 0 and pi): states localized at the junction
    idx_0 = np.argmin(np.abs(ky_list))
    localized = (x_spread[idx_0] < Nx / 8) & (np.abs(x_mean[idx_0] - x0) < Nx / 4)
    gaps = np.sort(np.abs(energy[idx_0][localized & (np.abs(energy[idx_0]) < 0.98 * M0)]))[::2]
    loger_main.info(f'Junction width {width}: interface gaps at ky=0 {np.round(gaps, 3)} | continuum '
                    f'{np.round(VP_gaps(M0, width), 3)}')

    results[width] = {'energy': energy, 'x_mean': x_mean, 'x_spread': x_spread, 'mass': M(x, 0),
                      'gaps_lattice': gaps, 'gaps_continuum': VP_gaps(M0, width)}


#%% Saving data
data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
filepath = os.path.join(data_dir, '03_junction-spectra.h5')

with h5py.File(filepath, 'w') as f:
    simulation = f.create_group('Simulation')
    store_my_data(simulation, 'ky', ky_list)
    for width in width_list:
        group = simulation.create_group(f'width={width}')
        store_my_dict(group, results[width])

    parameters = f.create_group('Parameters')
    store_my_data(parameters, 't', t)
    store_my_data(parameters, 'M0', M0)
    store_my_data(parameters, 'width_list', width_list)
    store_my_data(parameters, 'Nx', Nx)
    store_my_data(parameters, 'x0', x0)

loger_main.info(f'Data saved in {filepath}')

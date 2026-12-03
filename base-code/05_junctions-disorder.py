"""
Simulation 4a: junctions between C = +1 and C = -1 QWZ insulators with Anderson disorder. Information along the
edges and the junction, and density of states at the junction, averaged over disorder realizations.

Same junctions as 04_junctions.py (M(x) = M0 tanh((x - x0) / width), width = 0, 3, 6), plus onsite disorder
V_i sigma_0 with V_i uniform in [-W/2, W/2]. Scale of W: the bulk gap is 2 (|E| < 1) and the lowest VP gaps are
Delta_VP = 0.72 (width 3) and 0.54 (width 6), so W < 2 Delta_VP leaves the VP gap untouched while larger W puts
states inside it. The bulk stays in the C = +-1 phases up to W ~ 3 (the disorder-averaged bulk marker is 1.000 at
W = 2 and 0.999 at W = 3, and drops to 0.91 at W = 4).

For each disorder strength and realization, the same V is used for the three junctions and for the uniform
reference sample (common random numbers), so that differences between junctions are not due to different samples.
For each sample (Nx x Ny_strip, open boundaries) we store:
    - the quasi-1D information along the strips at the left edge (C = +1), right edge (C = -1) and junction
      (central half of the sample height),
    - the density of states, total and projected on the junction region |x - x0| < W_junction / 2.
Reference (uniform C = +1 sample, same V): a junction-sized strip in the bulk and the left edge.

Output: data/05_junctions-disorder.h5 (figures: plotting/fig5-junctions-disorder.py, fig6-VP-disorder.py)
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
width_list        = [0., 3., 6.]                      # Widths of the junction (0: abrupt)
Nx                = 40                                # Sample
Ny                = 64
x0                = (Nx - 1) / 2                      # Position of the junction
W_list            = [0., 1., 2., 3.]                  # Disorder strengths
n_realizations    = 10                                # Disorder realizations (1 for W = 0)
seed              = 2026                              # Seed of the disorder realizations
W_edge            = 4                                 # Width of the strips at the outer edges
W_junction        = 16                                # Width of the strip around the junction
strips            = {'left': (0, W_edge),                                 # (first column, width)
                     'right': (Nx - W_edge, W_edge),
                     'junction': (int(np.ceil(x0 - W_junction / 2)), W_junction)}
energy_bins       = np.linspace(-2, 2, 81)            # Bins for the density of states
n_jobs            = 10                                # Parallel processes


#%% Functions

def ground_state(lattice, M, V):
    syst = QWZ_Hamiltonian_Kwant(lattice, {'t': t, 'M': M, 'V': V}).finalized()
    check_site_order(syst)
    energy, eigenstates = spectrum(syst.hamiltonian_submatrix())
    return energy, eigenstates, GaussianState(OPDM(energy, eigenstates))


def strip_information(lattice, state, strip):
    x_start, W = strip
    y0, L = lattice.Ny // 4, lattice.Ny // 2
    i_strip = strip_local_information(state, lattice.site_grid(x_start, y0, W, L), n_jobs=n_jobs)
    return average_strip_information(i_strip)


def density_of_states(lattice, energy, eigenstates, region):
    """ DOS per row of the sample (states per unit energy), total and projected on the sites in region."""
    weight = np.sum(np.abs(eigenstates.reshape(lattice.Nsites, 2, -1)) ** 2, axis=1)[region].sum(axis=0)
    norm = lattice.Ny * np.diff(energy_bins)
    return np.histogram(energy, energy_bins)[0] / norm, np.histogram(energy, energy_bins, weights=weight)[0] / norm


#%% Main
lattice = Lattice_2d(Nx=Nx, Ny=Ny)
lattice.build_lattice()
junction_region = np.abs(lattice.x - x0) < W_junction / 2
results = {}

for iW, W in enumerate(W_list):
    n_real = 1 if W == 0 else n_realizations
    results[W] = {f'width={w}': {key: [] for key in ['i_left', 'i_right', 'i_junction', 'dos', 'dos_junction']}
                  for w in width_list}
    results[W]['reference'] = {'i_bulk': [], 'i_edge': []}

    for r in range(n_real):
        start = time.time()
        rng = np.random.default_rng([seed, iW, r])
        V = anderson_disorder(lattice.Nsites, W, rng)

        for width in width_list:
            M = (lambda xx, yy, w=width: mass_junction(xx, -M0, M0, x0, w))
            energy, eigenstates, state = ground_state(lattice, M, V)
            res = results[W][f'width={width}']
            for name, strip in strips.items():
                res[f'i_{name}'].append(strip_information(lattice, state, strip))
            dos, dos_junction = density_of_states(lattice, energy, eigenstates, junction_region)
            res['dos'].append(dos)
            res['dos_junction'].append(dos_junction)
            del eigenstates, state

        energy, eigenstates, state = ground_state(lattice, -M0, V)
        results[W]['reference']['i_bulk'].append(strip_information(lattice, state, strips['junction']))
        results[W]['reference']['i_edge'].append(strip_information(lattice, state, strips['left']))
        del eigenstates, state
        loger_main.info(f'W = {W}: realization {r + 1}/{n_real} done in {time.time() - start:.0f}s')

    for key in results[W]:
        results[W][key] = {name: np.array(value) for name, value in results[W][key].items()}


#%% Saving data
data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
filepath = os.path.join(data_dir, '05_junctions-disorder.h5')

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
    store_my_data(parameters, 'Nx', Nx)
    store_my_data(parameters, 'Ny', Ny)
    store_my_data(parameters, 'x0', x0)
    store_my_data(parameters, 'W_list', W_list)
    store_my_data(parameters, 'n_realizations', n_realizations)
    store_my_data(parameters, 'seed', seed)
    store_my_data(parameters, 'W_edge', W_edge)
    store_my_data(parameters, 'W_junction', W_junction)
    store_my_data(parameters, 'energy_bins', energy_bins)
    for name, strip in strips.items():
        store_my_data(parameters, f'strip_{name}', strip)

loger_main.info(f'Data saved in {filepath}')

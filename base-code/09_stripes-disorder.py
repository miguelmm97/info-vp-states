"""
Simulation 6b: information along a C = -1 stripe in a C = +1 background, with Anderson disorder.

Sample Nx x Ny = 40 x 64 (open boundaries) with the mass profile of qwz_model.mass_stripe (M0 = 0.8, see
08_stripe-spectra.py): two junctions of opposite orientation at x1,2 = xc -+ d/2, each with two co-propagating
chiral modes, so the stripe carries 2 right movers and 2 left movers. Fermi level at E = 0.

The information per scale along a strip covering the whole stripe (columns within d/2 + margin of xc, middle half
of the rows) counts c_L + c_R: l^2 i / alpha -> 4 while the two junctions are decoupled. Hybridization across the
stripe (clean: gap ~ exp(-d / xi)) and disorder-induced backscattering between the counter-propagating junctions
should bring it to 0 beyond the corresponding length. Smooth junctions (width > 0) host VP states, which for narrow
stripes are shared by both junctions.

For each realization we store:
    - the strip information along the stripe,
    - the density of states projected on the stripe,
    - for the first realization, the local Chern marker of the whole sample,
    - the bulk Chern marker of the uniform background (M = -M0) with the same disorder, to check that the bulk stays
      topological.
The same V is used for all stripes of a realization.

Output: data/09_stripes-disorder.h5 (figure: plotting/fig8-stripes.py)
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
from modules.qwz_model import QWZ_Hamiltonian_Kwant, mass_stripe, anderson_disorder, check_site_order
from modules.opdm import spectrum, OPDM
from modules.topology import local_chern_marker
from modules.info_lattice import GaussianState, strip_local_information, average_strip_information
from modules.logging_config import setup_logging

setup_logging()
loger_main = logging.getLogger(__name__)


#%% Variables
t                 = 1.                                # Hopping amplitude
M0                = 0.8                               # Mass: -M0 in the background (C = +1), +M0 in the stripe (C = -1)
width_list        = [0., 3., 6.]                      # Widths of the junctions (0: abrupt)
d_list            = [4, 8, 12]                        # Widths of the stripe
Nx                = 40                                # Sample
Ny                = 64
xc                = (Nx - 1) / 2                      # Center of the stripe
margin            = 5                                 # Strip: columns within d/2 + margin of xc
W_list            = [0., 1., 2., 3.]                  # Disorder strengths
n_realizations    = 4                                 # Disorder realizations (1 for W = 0)
seed              = 2029                              # Seed of the disorder realizations
energy_bins       = np.linspace(-2, 2, 81)            # Bins for the density of states
n_jobs            = 10                                # Parallel processes


#%% Functions

def stripe_strip(d):
    """ (first column, width) of the strip covering the stripe: columns within d/2 + margin of xc."""
    x_start = int(np.ceil(xc - d / 2 - margin))
    return x_start, int(round(2 * (xc - x_start))) + 1


def strip_information(lattice, state, strip):
    x_start, W = strip
    y0, L = lattice.Ny // 4, lattice.Ny // 2
    i_strip = strip_local_information(state, lattice.site_grid(x_start, y0, W, L), n_jobs=n_jobs)
    return average_strip_information(i_strip)


def projected_dos(lattice, energy, eigenstates, region):
    """ DOS per row (states per unit energy) projected on the sites in region."""
    weight = np.sum(np.abs(eigenstates.reshape(lattice.Nsites, 2, -1)) ** 2, axis=1)[region].sum(axis=0)
    return np.histogram(energy, energy_bins, weights=weight)[0] / (lattice.Ny * np.diff(energy_bins))


def ground_state(lattice, M, V):
    syst = QWZ_Hamiltonian_Kwant(lattice, {'t': t, 'M': M, 'V': V}).finalized()
    check_site_order(syst)
    energy, eigenstates = spectrum(syst.hamiltonian_submatrix())
    return energy, eigenstates, OPDM(energy, eigenstates)


#%% Main
lattice = Lattice_2d(Nx=Nx, Ny=Ny)
lattice.build_lattice()
bulk = (np.abs(lattice.x - xc) < 6) & (np.abs(lattice.y - (Ny - 1) / 2) < 16)
results = {}

for iW, W in enumerate(W_list):
    n_real = 1 if W == 0 else n_realizations
    results[W] = {f'width={w}/d={d}': {'i_stripe': [], 'dos_stripe': []} for w in width_list for d in d_list}
    results[W]['reference'] = {'bulk_marker': []}

    for r in range(n_real):
        start = time.time()
        V = anderson_disorder(lattice.Nsites, W, np.random.default_rng([seed, iW, r]))

        for width in width_list:
            for d in d_list:
                M = (lambda xx, yy, d=d, w=width: mass_stripe(xx, M0, xc, d, w))
                energy, eigenstates, rho = ground_state(lattice, M, V)
                res = results[W][f'width={width}/d={d}']
                res['i_stripe'].append(strip_information(lattice, GaussianState(rho), stripe_strip(d)))
                res['dos_stripe'].append(projected_dos(lattice, energy, eigenstates,
                                                       np.abs(lattice.x - xc) < d / 2 + margin))
                if r == 0:
                    res['marker'] = local_chern_marker(rho, lattice.x, lattice.y)
                    res['mass'] = M(np.arange(Nx), 0)
                del energy, eigenstates, rho

        _, _, rho = ground_state(lattice, -M0, V)
        results[W]['reference']['bulk_marker'].append(np.mean(local_chern_marker(rho, lattice.x, lattice.y)[bulk]))
        del rho
        loger_main.info(f'W = {W}: realization {r + 1}/{n_real} done in {time.time() - start:.0f}s '
                        f'(bulk marker {results[W]["reference"]["bulk_marker"][-1]:.3f})')

    for key in results[W]:
        results[W][key] = {name: np.array(value) for name, value in results[W][key].items()}


#%% Saving data
data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
filepath = os.path.join(data_dir, '09_stripes-disorder.h5')

with h5py.File(filepath, 'w') as f:
    simulation = f.create_group('Simulation')
    for W in W_list:
        for key, value in results[W].items():
            store_my_dict(simulation.create_group(f'W={W}/{key}'), value)

    parameters = f.create_group('Parameters')
    store_my_data(parameters, 't', t)
    store_my_data(parameters, 'M0', M0)
    store_my_data(parameters, 'width_list', width_list)
    store_my_data(parameters, 'd_list', d_list)
    store_my_data(parameters, 'Nx', Nx)
    store_my_data(parameters, 'Ny', Ny)
    store_my_data(parameters, 'xc', xc)
    store_my_data(parameters, 'margin', margin)
    store_my_data(parameters, 'W_list', W_list)
    store_my_data(parameters, 'n_realizations', n_realizations)
    store_my_data(parameters, 'seed', seed)
    store_my_data(parameters, 'energy_bins', energy_bins)
    for d in d_list:
        store_my_data(parameters, f'strip_d={d}', stripe_strip(d))

loger_main.info(f'Data saved in {filepath}')

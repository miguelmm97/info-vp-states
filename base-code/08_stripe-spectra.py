"""
Simulation 6a: band structure of a C = -1 stripe in a C = +1 background (clean ribbons).

Ribbon geometry: finite along x (Nx = 40), infinite along y, with the mass profile of qwz_model.mass_stripe: two
junctions of opposite orientation at x1,2 = xc -+ d/2. Each junction carries two co-propagating chiral modes, and
the two junctions propagate in opposite directions, so across the stripe there are 2 right movers and 2 left movers.
They hybridize through the stripe and open a gap at E = 0 that closes exponentially with d. Smooth junctions add
VP states, which for narrow stripes belong to both junctions at the same time.

M0 = 0.8 instead of 1: at M = +1 and ky = pi the QWZ chain across the stripe has a flat band, the ky = pi junction
modes then have no tail inside the stripe, and the abrupt stripe stays exactly gapless for every d (fine tuning).

Each junction has one chiral mode crossing E = 0 at ky = 0 and one at ky = pi, so the stripe has two pairs of
counter-propagating modes with different hybridization gaps. At fixed ky the junction modes are zero modes of the
chain H = sin(kx) sigma_x + (m(x) + cos kx) sigma_z, m(x) = M(x) + cos(ky), whose amplitude changes by a factor |m(x)|
per site, so across the inverted region they decay as exp(-A), with A = sum_{M(x) > 0} |ln|M(x) + cos ky||, and the
gap is ~ exp(-A). Abrupt stripe: A = d ln(1 + M0) = 0.59 d at ky = 0, and A = -d ln(1 - M0) = 1.61 d at ky = pi.
Smooth stripes are only weakly inverted (A ~ sum of M(x) > 0) and hybridize much more for the same d.

For each state we store its energy, mean position <x> and spread sigma_x, and for each stripe the gap at E = 0 of
the states localized in the stripe, separately for the ky ~ 0 (|ky| < pi/2) and ky ~ pi pairs.

Output: data/08_stripe-spectra.h5 (figure: plotting/fig8-stripes.py)
"""

#%% Modules setup

# Math
import numpy as np

# Logging
import logging

# Modules
from modules.functions import *
from modules.qwz_model import QWZ_ribbon_Kwant, mass_stripe
from modules.logging_config import setup_logging

setup_logging()
loger_main = logging.getLogger(__name__)


#%% Variables
t                 = 1.                                # Hopping amplitude
M0                = 0.8                               # Mass: -M0 in the background (C = +1), +M0 in the stripe (C = -1)
width_list        = [0., 3., 6.]                      # Widths of the junctions (0: abrupt)
d_list            = [2, 4, 6, 8, 10, 12, 16]          # Widths of the stripe (distance between the two junctions)
d_bands           = [4, 8, 12]                        # Stripes for which the full bands are stored
Nx                = 40                                # Width of the ribbon
xc                = (Nx - 1) / 2                      # Center of the stripe
Nk                = 301                               # Number of ky points in [-pi, pi]
margin            = 5                                 # States with > 80% weight within d/2 + margin of xc: stripe


#%% Main
ky_list = np.linspace(-np.pi, np.pi, Nk)
x = np.arange(Nx)
results = {}

for width in width_list:
    gaps = []
    for d in d_list:
        M = (lambda xx, yy, d=d, w=width: mass_stripe(xx, M0, xc, d, w))
        ribbon = QWZ_ribbon_Kwant(Nx, {'t': t, 'M': M}).finalized()
        H0, T = ribbon.cell_hamiltonian(), ribbon.inter_cell_hopping()

        energy, x_mean, x_spread = np.zeros((Nk, 2 * Nx)), np.zeros((Nk, 2 * Nx)), np.zeros((Nk, 2 * Nx))
        gap = [np.inf, np.inf]                                    # [ky ~ 0, ky ~ pi]
        for i, ky in enumerate(ky_list):
            H = H0 + T * np.exp(-1j * ky) + T.conj().T * np.exp(1j * ky)
            energy[i], states = np.linalg.eigh(H)
            weight = np.sum(np.abs(states.reshape(Nx, 2, -1)) ** 2, axis=1)
            x_mean[i] = x @ weight
            x_spread[i] = np.sqrt(np.abs((x ** 2) @ weight - x_mean[i] ** 2))
            in_stripe = weight[np.abs(x - xc) < d / 2 + margin].sum(axis=0) > 0.8
            valley = int(np.abs(ky) > np.pi / 2)
            if np.any(in_stripe):
                gap[valley] = min(gap[valley], np.min(np.abs(energy[i][in_stripe])))
        gaps.append(gap)
        loger_main.info(f'width = {width}, d = {d}: M at the center {M(xc, 0):+.2f}, gap at E = 0 '
                        f'{gap[0]:.1e} (ky ~ 0), {gap[1]:.1e} (ky ~ pi)')
        if d in d_bands:
            results[f'width={width}/d={d}'] = {'energy': energy, 'x_mean': x_mean, 'x_spread': x_spread,
                                               'mass': M(x, 0)}
    results[f'width={width}/gaps_0'] = np.array(gaps)[:, 0]
    results[f'width={width}/gaps_pi'] = np.array(gaps)[:, 1]


#%% Saving data
data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
filepath = os.path.join(data_dir, '08_stripe-spectra.h5')

with h5py.File(filepath, 'w') as f:
    simulation = f.create_group('Simulation')
    store_my_data(simulation, 'ky', ky_list)
    for key, value in results.items():
        if isinstance(value, dict):
            store_my_dict(simulation.create_group(key), value)
        else:
            store_my_data(simulation, key, value)

    parameters = f.create_group('Parameters')
    store_my_data(parameters, 't', t)
    store_my_data(parameters, 'M0', M0)
    store_my_data(parameters, 'width_list', width_list)
    store_my_data(parameters, 'd_list', d_list)
    store_my_data(parameters, 'd_bands', d_bands)
    store_my_data(parameters, 'Nx', Nx)
    store_my_data(parameters, 'xc', xc)
    store_my_data(parameters, 'margin', margin)

loger_main.info(f'Data saved in {filepath}')

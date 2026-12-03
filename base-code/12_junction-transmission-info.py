"""
Simulation 7b: can the transmission between the two chiral loops of the junction sample be read from the information
lattice?

The edge states of the 40 x 24 junction sample (M0 = 1) form two chiral loops, one per Chern domain, joined at the
junction, where the two co-propagating channels (ky = 0 and ky = pi) can be mixed: a particle coming from one domain
leaves into the other with probability T. Correlations between the two domains, i.e. information in blocks wider than
a loop, should then grow with T.

T is measured in three ways (energies |E| <= 0.1 for kwant):
    - T_net: two-terminal transmission between a C = +1 lead and a C = -1 lead attached on both sides of the same
      sample (modules/transport.py). This is the transmission between the two loops: junction plus corners,
    - T_spec: from the spectrum of the closed sample, T = m sin^2(pi dE / Delta), averaged over the in-gap edge
      levels with |E| < E_spec (see 11_junction-loops-spectra.py),
    - T_junction: valley mixing of the junction alone (clean leads along y, no corners). With Anderson disorder it is
      much smaller than T_net: a scalar potential cannot couple the two junction channels (orthogonal spinors), so
      the loops are mixed mostly at the corners, where the junction meets the outer edges.
The information is the quasi-1D local information along x with whole columns (24 sites) as supersites, i_x[l, n];
summed over n it equals the information per multiscale I(l_x, l_y) of Figs. 3 and 5 summed over l_y. We also store
the three in-gap edge levels just below and above E = 0: when the Fermi level falls inside a split pair of levels, the
ground state fills one state shared by both loops and not its partner, which correlates the two domains in proportion
to how much that state is shared, independently of T.

Two families of samples:
    - mixer: clean abrupt junction plus a staggered mass V0 (-1)^(x+y) sigma_z on the two junction columns (x = 19,
      20) for rows 4-19. The two junction channels have orthogonal spinors (sigma_y = -1 and +1), so only a
      sigma_z (or sigma_x) term couples them at first order; the coupling is 0.75 V0 per row and resonant at all
      energies (momentum transfer pi), so the channels undergo Rabi oscillations, T = sin^2(12 V0). This calibrates
      the information against a known T.
    - Anderson disorder, W = 0-3, abrupt and w = 6 junctions.

Output: data/12_junction-transmission-info.h5 (figure: plotting/fig12-transmission-info.py)
"""

#%% Modules setup

# Math
from numpy import pi
import numpy as np

# Logging
import logging
import time

# Modules
from modules.functions import *
from modules.lattice import Lattice_2d
from modules.qwz_model import (QWZ_Hamiltonian_Kwant, QWZ_scattering_Kwant, QWZ_two_terminal_Kwant, mass_junction,
                               anderson_disorder, check_site_order)
from modules.transport import domain_transmission, junction_valley_mixing
from modules.opdm import spectrum, OPDM
from modules.info_lattice import GaussianState, strip_local_information
from modules.logging_config import setup_logging

setup_logging()
loger_main = logging.getLogger(__name__)


#%% Variables
t                 = 1.                                # Hopping amplitude
M0                = 1.                                # Bulk mass (M_left = -M0 -> C = +1, M_right = M0 -> C = -1)
Nx                = 40                                # Sample
Ny                = 24
x0                = (Nx - 1) / 2                      # Position of the junction
T_mixer           = np.linspace(0, 1, 11)             # Target transmissions of the mixer
mixer_columns     = (19, 20)                          # Columns and rows of the staggered mass
mixer_rows        = (4, 19)
width_list        = [0., 6.]                          # Widths of the junction with Anderson disorder
W_list            = [0., 0.5, 1., 1.5, 2., 2.5, 3.]   # Disorder strengths
n_realizations    = 6                                 # Disorder realizations (1 for W = 0)
seed              = 2033                              # Seed of the disorder realizations
energies_kwant    = np.linspace(-0.1, 0.1, 5)         # Energies for the kwant transmission
E_spec            = 0.25                              # In-gap levels |E| < E_spec for the spectral T
edge_depth        = 2                                 # Outer edges: sites within edge_depth of the boundary...
junction_distance = 8                                 # ... and more than junction_distance from the junction
n_jobs            = 8                                 # Parallel processes


#%% Functions

def edge_weights(eigenstates):
    """ Weight of each eigenstate on the outer edges of the left and right domains."""
    weight = np.sum(np.abs(eigenstates.reshape(lattice.Nsites, 2, -1)) ** 2, axis=1)
    return weight[left_edges].sum(axis=0), weight[right_edges].sum(axis=0)


def spectral_transmission(energy, w_left, w_right):
    """
    T = m sin^2(pi dE / Delta) averaged over the in-gap edge levels (|E| < E_spec, weight > 0.3 on the outer edges),
    with dE the spacing to the next level, Delta the spacing to the next-but-one (level spacing of one loop) and
    m = 4 w_L w_R / (w_L + w_R)^2. Returns the mean T and the mean m.
    """
    keep = np.where((np.abs(energy) < E_spec + 0.15) & (w_left + w_right > 0.3))[0]
    E = energy[keep]
    m = 4 * w_left[keep] * w_right[keep] / (w_left[keep] + w_right[keep]) ** 2
    levels = [n for n in range(len(E) - 2) if np.abs(E[n]) < E_spec]
    T = [m[n] * np.sin(pi * (E[n + 1] - E[n]) / (E[n + 2] - E[n])) ** 2 for n in levels]
    return np.mean(T), np.mean(m[levels])


def levels_near_fermi(energy, w_left, w_right, n=3):
    """
    The n in-gap edge levels just below and just above E = 0 (NaN if missing). The levels come in pairs (one state
    per loop when the loops are decoupled), so the spacings alternate between the splitting of a pair and the gap
    between pairs: from them one can tell whether the Fermi level falls inside a pair or between two pairs.
    """
    E = energy[(np.abs(energy) < E_spec + 0.15) & (w_left + w_right > 0.3)]
    below, above = E[E < 0][-n:], E[E > 0][:n]
    return np.concatenate([np.pad(below, (n - len(below), 0), constant_values=np.nan),
                           np.pad(above, (0, n - len(above)), constant_values=np.nan)])


def sample(M, V):
    """ Transmissions and information along x for the junction sample with mass M(x, y) and potential V."""
    T_net = domain_transmission(QWZ_two_terminal_Kwant(Nx, Ny, {'t': t, 'M': M, 'M_left': -M0, 'M_right': M0,
                                                               'V': V}), energies_kwant)
    fsyst = QWZ_scattering_Kwant(Nx, Ny, {'t': t, 'M': M, 'M_lead': lambda xx: M(xx, -1), 'V': V})
    T_junction = np.array([junction_valley_mixing(fsyst, energy, x0) for energy in energies_kwant])

    syst = QWZ_Hamiltonian_Kwant(lattice, {'t': t, 'M': M, 'V': V}).finalized()
    check_site_order(syst)
    energy, eigenstates = spectrum(syst.hamiltonian_submatrix())
    w_left, w_right = edge_weights(eigenstates)
    T_spec, m = spectral_transmission(energy, w_left, w_right)
    levels = levels_near_fermi(energy, w_left, w_right)
    i_x = strip_local_information(GaussianState(OPDM(energy, eigenstates)), lattice.site_grid().T, n_jobs=n_jobs)
    return {'T_net': T_net, 'T_junction': T_junction, 'T_spec': T_spec, 'm': m, 'levels': levels, 'i_x': i_x}


def stack(samples):
    return {name: np.array([s[name] for s in samples]) for name in samples[0]}


#%% Main
lattice = Lattice_2d(Nx=Nx, Ny=Ny)
lattice.build_lattice()
x, y = lattice.x, lattice.y
outer = (x < edge_depth) | (x > Nx - 1 - edge_depth) | (y < edge_depth) | (y > Ny - 1 - edge_depth)
left_edges, right_edges = outer & (x < x0 - junction_distance), outer & (x > x0 + junction_distance)
results = {}

# Mixer: clean abrupt junction with a staggered mass on the junction columns
mixer_samples = []
for T_target in T_mixer:
    V0 = np.arcsin(np.sqrt(T_target)) / (0.75 * (mixer_rows[1] - mixer_rows[0] + 1))

    def M(xx, yy, V0=V0):
        mixer = int(xx) in mixer_columns and mixer_rows[0] <= yy <= mixer_rows[1]
        return mass_junction(xx, -M0, M0, x0, 0.) + (V0 * (-1) ** (int(xx) + int(yy)) if mixer else 0.)

    mixer_samples.append(sample(M, None))
    loger_main.info(f'Mixer V0 = {V0:.3f}: T target {T_target:.2f}, T_net {np.mean(mixer_samples[-1]["T_net"]):.3f}, '
                    f'T_spec {mixer_samples[-1]["T_spec"]:.3f}')
results['mixer'] = {'V0': np.arcsin(np.sqrt(T_mixer)) / (0.75 * (mixer_rows[1] - mixer_rows[0] + 1)),
                    **stack(mixer_samples)}

# Anderson disorder
for width in width_list:
    M = (lambda xx, yy, w=width: mass_junction(xx, -M0, M0, x0, w))
    for iW, W in enumerate(W_list):
        start, samples = time.time(), []
        for r in range(1 if W == 0 else n_realizations):
            V = anderson_disorder(lattice.Nsites, W, np.random.default_rng([seed, iW, r]))
            samples.append(sample(M, V))
        results[f'anderson/width={width}/W={W}'] = stack(samples)
        loger_main.info(f'width = {width}, W = {W}: T_net {np.mean([s["T_net"].mean() for s in samples]):.3f}, '
                        f'T_spec {np.mean([s["T_spec"] for s in samples]):.3f}, '
                        f'T_junction {np.mean([s["T_junction"].mean() for s in samples]):.3f} ({time.time() - start:.0f}s)')


#%% Saving data
data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
filepath = os.path.join(data_dir, '12_junction-transmission-info.h5')

with h5py.File(filepath, 'w') as f:
    simulation = f.create_group('Simulation')
    for key, value in results.items():
        store_my_dict(simulation.create_group(key), value)

    parameters = f.create_group('Parameters')
    store_my_data(parameters, 't', t)
    store_my_data(parameters, 'M0', M0)
    store_my_data(parameters, 'Nx', Nx)
    store_my_data(parameters, 'Ny', Ny)
    store_my_data(parameters, 'x0', x0)
    store_my_data(parameters, 'T_mixer', T_mixer)
    store_my_data(parameters, 'mixer_columns', mixer_columns)
    store_my_data(parameters, 'mixer_rows', mixer_rows)
    store_my_data(parameters, 'width_list', width_list)
    store_my_data(parameters, 'W_list', W_list)
    store_my_data(parameters, 'n_realizations', n_realizations)
    store_my_data(parameters, 'seed', seed)
    store_my_data(parameters, 'energies_kwant', energies_kwant)
    store_my_data(parameters, 'E_spec', E_spec)
    store_my_data(parameters, 'edge_depth', edge_depth)
    store_my_data(parameters, 'junction_distance', junction_distance)

loger_main.info(f'Data saved in {filepath}')

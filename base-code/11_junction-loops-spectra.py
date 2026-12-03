"""
Simulation 7a: spectrum of the junction sample (40 x 24, M0 = 1) vs disorder, resolving on which Chern domain each
in-gap state lives.

Each junction channel (ky = 0 and ky = pi) continues into the outer edge of one domain, so in the clean sample the
edge states form two independent chiral loops, one per domain, with identical ladders: every level is doubly
degenerate, with spacing Delta = 2 pi v / L_loop ~ 0.07. Disorder mixes the two co-propagating junction channels, so
that a particle goes from one loop to the other with probability T, and it also detunes the two loops. For a network
of two equal loops, each pair of levels splits by dE with
    sin^2(pi dE / Delta) = T + (1 - T) sin^2(chi / 2)        (chi: detuning phase between the loops),
and its eigenstates are shared between the domains with m = 4 w_L w_R / (w_L + w_R)^2 = T / sin^2(pi dE / Delta).
So T = m sin^2(pi dE / Delta) can be read from the spectrum. We check it against kwant: T_net, the two-terminal
transmission between a C = +1 lead and a C = -1 lead attached on both sides of the same disordered sample (junction
plus corners, modules/transport.py), and T_junction, the valley mixing of the junction alone (no corners).

A single disorder pattern v (uniform in [-1/2, 1/2]) is scaled, V = W v, to follow the levels with W. For every W we
store the energies and, for each state, its weight on the outer edges of the left and right domains (sites within 2
of the boundary and more than 8 from the junction) and on the junction (|x - x0| < 4). Exactly degenerate levels are
rotated so that each one lives on a single domain when possible. For W in W_maps we also store |psi|^2 of the in-gap
edge states closest to E = 0.

Output: data/11_junction-loops-spectra.h5 (figure: plotting/fig11-junction-loops.py)
"""

#%% Modules setup

# Math
import numpy as np

# Logging
import logging

# Modules
from modules.functions import *
from modules.lattice import Lattice_2d
from modules.qwz_model import (QWZ_Hamiltonian_Kwant, QWZ_two_terminal_Kwant, QWZ_scattering_Kwant, mass_junction,
                               check_site_order)
from modules.transport import domain_transmission, junction_valley_mixing
from modules.opdm import spectrum
from modules.logging_config import setup_logging

setup_logging()
loger_main = logging.getLogger(__name__)


#%% Variables
t                 = 1.                                # Hopping amplitude
M0                = 1.                                # Bulk mass (M_left = -M0 -> C = +1, M_right = M0 -> C = -1)
width_list        = [0., 6.]                          # Widths of the junction (0: abrupt)
Nx                = 40                                # Sample
Ny                = 24
x0                = (Nx - 1) / 2                      # Position of the junction
W_flow            = np.linspace(0, 3, 61)             # Disorder strengths for the spectral flow
W_maps            = [0., 1., 3.]                      # Disorder strengths for the maps of |psi|^2
n_maps            = 4                                 # Number of states closest to E = 0 in the maps
seed              = 2032                              # Seed of the disorder pattern
edge_depth        = 2                                 # Outer edges: sites within edge_depth of the boundary...
junction_distance = 8                                 # ... and more than junction_distance from the junction
energies_kwant    = np.linspace(-0.1, 0.1, 5)         # Energies for the kwant transmissions


#%% Functions

def state_weights(eigenstates, regions):
    """ Weight of each eigenstate (columns) on each region (boolean masks over sites)."""
    weight = np.sum(np.abs(eigenstates.reshape(lattice.Nsites, 2, -1)) ** 2, axis=1)
    return [weight[region].sum(axis=0) for region in regions]


def resolve_degeneracies(energy, eigenstates, region, tol=1e-8):
    """ Within each set of degenerate levels, rotate to the eigenbasis of the weight on region."""
    orbitals = np.repeat(region, 2)
    start = 0
    while start < len(energy):
        stop = start + 1
        while stop < len(energy) and energy[stop] - energy[start] < tol:
            stop += 1
        if stop - start > 1:
            block = eigenstates[:, start:stop]
            _, rotation = np.linalg.eigh(block[orbitals].conj().T @ block[orbitals])
            eigenstates[:, start:stop] = block @ rotation
        start = stop
    return eigenstates


#%% Main
lattice = Lattice_2d(Nx=Nx, Ny=Ny)
lattice.build_lattice()
x, y = lattice.x, lattice.y
outer = (x < edge_depth) | (x > Nx - 1 - edge_depth) | (y < edge_depth) | (y > Ny - 1 - edge_depth)
left_edges, right_edges = outer & (x < x0 - junction_distance), outer & (x > x0 + junction_distance)
junction = np.abs(x - x0) < 4
v = np.random.default_rng(seed).uniform(-0.5, 0.5, lattice.Nsites)
results = {}

for width in width_list:
    M = (lambda xx, yy, w=width: mass_junction(xx, -M0, M0, x0, w))
    flow = {name: [] for name in ['energy', 'w_left', 'w_right', 'w_junction', 'T_net', 'T_junction']}
    maps = {}
    for W in W_flow:
        syst = QWZ_Hamiltonian_Kwant(lattice, {'t': t, 'M': M, 'V': W * v}).finalized()
        check_site_order(syst)
        energy, eigenstates = spectrum(syst.hamiltonian_submatrix())
        eigenstates = resolve_degeneracies(energy, eigenstates, x < x0 - junction_distance)
        w_left, w_right, w_junction = state_weights(eigenstates, [left_edges, right_edges, junction])
        T_net = domain_transmission(QWZ_two_terminal_Kwant(Nx, Ny, {'t': t, 'M': M, 'M_left': -M0, 'M_right': M0,
                                                                   'V': W * v}), energies_kwant)
        fsyst = QWZ_scattering_Kwant(Nx, Ny, {'t': t, 'M': M, 'M_lead': lambda xx: M(xx, 0), 'V': W * v})
        T_junction = np.array([junction_valley_mixing(fsyst, energy, x0) for energy in energies_kwant])
        for name, value in zip(flow, [energy, w_left, w_right, w_junction, T_net, T_junction]):
            flow[name].append(value)

        if np.any(np.isclose(W, W_maps)):
            edge_states = np.where(w_left + w_right > 0.3)[0]
            chosen = np.sort(edge_states[np.argsort(np.abs(energy[edge_states]))[:n_maps]])
            psi2 = np.sum(np.abs(eigenstates[:, chosen].reshape(lattice.Nsites, 2, -1)) ** 2, axis=1)
            maps[f'W={W:g}'] = {'energy': energy[chosen], 'psi2': psi2.T, 'w_left': w_left[chosen],
                                'w_right': w_right[chosen]}
        loger_main.info(f'width = {width}, W = {W:.2f} done')

    results[f'width={width}/flow'] = {name: np.array(value) for name, value in flow.items()}
    for key, value in maps.items():
        results[f'width={width}/maps/{key}'] = value


#%% Saving data
data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
filepath = os.path.join(data_dir, '11_junction-loops-spectra.h5')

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
    store_my_data(parameters, 'W_flow', W_flow)
    store_my_data(parameters, 'W_maps', W_maps)
    store_my_data(parameters, 'seed', seed)
    store_my_data(parameters, 'edge_depth', edge_depth)
    store_my_data(parameters, 'junction_distance', junction_distance)
    store_my_data(parameters, 'energies_kwant', energies_kwant)

loger_main.info(f'Data saved in {filepath}')

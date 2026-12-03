"""
Simulation 8: toy model of the two chiral loops of the junction sample, to see how the transmission T between them
enters the OPDM and the information.

Each Chern domain is replaced by one chiral ring of L sites; the two rings meet at a node (the bottom corner of the
junction), where a particle leaving ring a enters ring b with amplitude S_ba,
    S = [[cos th, -sin th], [sin th, cos th]],    T = sin^2 th.
The rings are a network (Chalker-Coddington-like) model (modules/loop_network.py): one time step U moves every particle one site forward,
U|a, s> = |a, s+1>, and at the node U|a, L-1> = sum_b S_ba |b, 0>. The ground state fills the eigenstates of U
with quasienergy eps in (-pi, 0) (U psi = e^{-i eps} psi). Its eigenstates are known in closed form:
    psi(a, s) = v_a e^{i kappa s} / sqrt(L),   S v = e^{+-i th} v,   kappa = (2 pi n -+ th) / L,   eps = kappa + pi/L,
where the global phase pi/L puts eps = 0 and eps = pi exactly between two levels for every th (L even). Lattice
artifact: a filled quasienergy interval has two Fermi points (eps = 0 and pi), both right-moving, so each ring
carries two co-propagating chiral fermions instead of one (and C(d) = 0 at even distances d along a ring).

Part A (1D): segments A on ring 0 ending gap_A sites before the node, and B_L, B_R on rings 0, 1 starting gap_B
sites after it (all of length ell). Stored: |C|^2 between A and B_L, B_R, and the mutual informations I(A:B_L),
I(A:B_R), I(A:B_L u B_R), vs T, for long rings (L = 2000, open-network limit) and for L = 84 (the loops of the
40 x 24 sample).

Part B (2D): the rings placed on the edge sites of the 40 x 24 sample (left ring: bottom edge x = 18..0, left edge
y = 1..22, top edge x = 0..18, junction column x = 19 downwards; right ring: mirror image, junction column x = 20),
one fermionic mode per site, all other sites empty (product state, information only on single sites). Stored:
the quasi-1D information along x with whole columns as supersites, i_x[l, n] (as in Fig. 12(a)), and the mutual
information between a segment A of the top-left edge (x = 13..18, y = 23, just before the junction) and every
single site.

Output: data/13_loop-network-toy.h5 (figure: plotting/fig13-loop-network-toy.py)
"""

#%% Modules setup

# Math
import numpy as np

# Logging
import logging

# Modules
from modules.functions import *
from modules.info_lattice import GaussianState, entropy_from_occupations, strip_local_information
from modules.loop_network import filled_states, ring_sites
from modules.logging_config import setup_logging

setup_logging()
loger_main = logging.getLogger(__name__)


#%% Variables
L_list        = [84, 2000]                                       # Ring lengths (84: loops of the 40 x 24 sample)
T_list        = np.linspace(0, 1, 21)                            # Transmissions at the node (part A)
T_list_B      = np.linspace(0, 1, 11)                            # Transmissions at the node (part B, as the mixer of 12)
segments      = [(4, g, g) for g in [0, 4, 8, 12, 16]]           # (ell, gap_A, gap_B) of the segments of part A
segments     += [(1, 0, 0), (16, 0, 0), (6, 24, 0)]              # (6, 24, 0): A = x = 13..18 of the top edge
Nx, Ny        = 40, 24                                           # Sample of part B
A_top_left    = [(x, Ny - 1) for x in range(13, 19)]             # Segment A of the top-left edge (part B)


#%% Functions

def entropy(rho, idx):
    return entropy_from_occupations(np.linalg.eigvalsh(rho[np.ix_(idx, idx)])) if len(idx) else 0.


def mutual_information(rho, A, B):
    return entropy(rho, A) + entropy(rho, B) - entropy(rho, np.concatenate([A, B]))


#%% Part A: OPDM and mutual information between the legs of the node
part_A = {}
for L in L_list:
    out = {name: np.zeros((len(segments), len(T_list))) for name in
           ['C2_left', 'C2_right', 'I_left', 'I_right', 'I_both']}
    for k, T in enumerate(T_list):
        psi = filled_states(L, T)
        for j, (ell, gap_A, gap_B) in enumerate(segments):
            A = np.arange(L - gap_A - ell, L - gap_A)
            B_left = np.arange(gap_B, gap_B + ell)
            rows = np.concatenate([A, B_left, L + B_left])
            rho = psi[rows] @ psi[rows].conj().T
            iA, iL, iR = np.arange(ell), np.arange(ell, 2 * ell), np.arange(2 * ell, 3 * ell)
            out['C2_left'][j, k] = np.sum(np.abs(rho[np.ix_(iA, iL)]) ** 2)
            out['C2_right'][j, k] = np.sum(np.abs(rho[np.ix_(iA, iR)]) ** 2)
            out['I_left'][j, k] = mutual_information(rho, iA, iL)
            out['I_right'][j, k] = mutual_information(rho, iA, iR)
            out['I_both'][j, k] = mutual_information(rho, iA, np.concatenate([iL, iR]))
    part_A[f'L={L}'] = out
    for j, (ell, gap_A, gap_B) in enumerate(segments):
        r = out['I_right'][j] / (out['I_right'][j] + out['I_left'][j] + 1e-300)
        c = out['C2_right'][j] / (out['C2_right'][j] + out['C2_left'][j] + 1e-300)
        loger_main.info(f'L = {L}, ell = {ell}, gaps = {gap_A}, {gap_B}: at T = 0.25, 0.5, 0.75, 1, '
                        f'I_R / (I_L + I_R) = {r[5]:.3f}, {r[10]:.3f}, {r[15]:.3f}, {r[20]:.3f}, '
                        f'|C|^2 ratio = {c[5]:.3f}, {c[10]:.3f}, {c[15]:.3f}, {c[20]:.3f}, '
                        f'max |I_both / I_both(T=0) - 1| = {np.max(np.abs(out["I_both"][j] / out["I_both"][j, 0] - 1)):.1e}')

#%% Part B: the rings on the edges of the 40 x 24 sample
left, right = ring_sites(Nx, Ny)
L = len(left)
mode_sites = np.array([x + Nx * y for x, y in left + right])
A = np.array([mode_sites[left.index(site)] for site in A_top_left])
part_B = {'i_x': [], 'I_map': []}
for T in T_list_B:
    psi = filled_states(L, T)
    rho = np.zeros((Nx * Ny, Nx * Ny), dtype=complex)
    rho[np.ix_(mode_sites, mode_sites)] = psi @ psi.conj().T
    state = GaussianState(rho, norbs=1)
    grid = np.arange(Nx * Ny).reshape(Ny, Nx)                   # grid[y, x]: rows are the supersites' sites
    part_B['i_x'].append(strip_local_information(state, grid, norbs=1))
    I_map = np.zeros(Nx * Ny)
    for site in mode_sites:
        if site not in A:
            I_map[site] = mutual_information(rho, A, np.array([site]))
    part_B['I_map'].append(I_map)
    loger_main.info(f'Part B, T = {T:.2f}: I(l_x >= 20) = {np.sum(part_B["i_x"][-1][20:]):.4f}')
part_B = {name: np.array(value) for name, value in part_B.items()}
part_B['mode_sites'], part_B['A'] = mode_sites, A


#%% Saving data
data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
filepath = os.path.join(data_dir, '13_loop-network-toy.h5')

with h5py.File(filepath, 'w') as f:
    simulation = f.create_group('Simulation')
    for key, value in part_A.items():
        store_my_dict(simulation.create_group(f'part_A/{key}'), value)
    store_my_dict(simulation.create_group('part_B'), part_B)

    parameters = f.create_group('Parameters')
    store_my_data(parameters, 'L_list', L_list)
    store_my_data(parameters, 'T_list', T_list)
    store_my_data(parameters, 'T_list_B', T_list_B)
    store_my_data(parameters, 'segments', segments)
    store_my_data(parameters, 'Nx', Nx)
    store_my_data(parameters, 'Ny', Ny)
    store_my_data(parameters, 'A_top_left', A_top_left)

loger_main.info(f'Data saved in {filepath}')

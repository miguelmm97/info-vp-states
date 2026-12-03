"""
Toy model of the two chiral edge loops of the junction sample (see base-code/13_loop-network-toy.py).

Each Chern domain is one chiral ring of L sites; the two rings meet at a node (the bottom corner of the junction),
where a particle leaving ring a enters ring b with amplitude S_ba, S = [[cos th, -sin th], [sin th, cos th]],
T = sin^2 th. One time step U moves every particle one site forward, U|a, s> = |a, s+1>, and at the node
U|a, L-1> = sum_b S_ba |b, 0>. The ground state fills the eigenstates of U with quasienergy eps in (-pi, 0)
(U psi = e^{-i eps} psi), known in closed form:
    psi(a, s) = v_a e^{i kappa s} / sqrt(L),   S v = e^{+-i th} v,   kappa = (2 pi n -+ th) / L,   eps = kappa + pi/L,
where the global phase pi/L puts eps = 0 and eps = pi exactly between two levels for every th (L even). Lattice
artifact: a filled quasienergy interval has two Fermi points, both right-moving, so each ring carries two
co-propagating chiral fermions instead of one.
"""

#%% modules setup

# Math
import numpy as np


#%% Module

def filled_states(L, T, s=None):
    """
    Filled single-particle states of the two rings, shape (2 L, L); row a * L + s is site s of ring a. With s (array
    of ring positions) only those rows are returned, shape (2 len(s), L): rows a * len(s) + j for site s[j] of ring a.
    """
    theta = np.arcsin(np.sqrt(T))
    s = np.arange(L) if s is None else np.asarray(s)
    columns = []
    for sign, v in [(+1, np.array([1, -1j]) / np.sqrt(2)), (-1, np.array([1, 1j]) / np.sqrt(2))]:
        kappa = (2 * np.pi * np.arange(-L, L) - sign * theta) / L
        eps = kappa + np.pi / L
        kappa = kappa[(eps > -np.pi) & (eps < 0)]
        plane_waves = np.exp(1j * np.outer(s, kappa)) / np.sqrt(L)
        columns.append(np.vstack([v[0] * plane_waves, v[1] * plane_waves]))
    return np.hstack(columns)


def ring_sites(Nx, Ny):
    """
    (x, y) of the sites of the left and right rings on the edges of an Nx x Ny sample, in the direction of
    propagation, starting after the node. Left ring: bottom edge x = Nx/2 - 2 .. 0, left edge y = 1 .. Ny - 2, top
    edge x = 0 .. Nx/2 - 2, junction column x = Nx/2 - 1 downwards. Right ring: its mirror image (junction column
    x = Nx/2).
    """
    xj = Nx // 2 - 1
    left = ([(x, 0) for x in range(xj - 1, -1, -1)] + [(0, y) for y in range(1, Ny - 1)] +
            [(x, Ny - 1) for x in range(0, xj)] + [(xj, y) for y in range(Ny - 1, -1, -1)])
    right = [(Nx - 1 - x, y) for x, y in left]
    return left, right


def sample_opdm(Nx, Ny, T):
    """
    OPDM of the toy on the Nx x Ny sample, one fermionic mode per site (site i = x + Nx y): the two rings on the
    edges, all other sites empty.
    """
    left, right = ring_sites(Nx, Ny)
    mode_sites = np.array([x + Nx * y for x, y in left + right])
    psi = filled_states(len(left), T)
    rho = np.zeros((Nx * Ny, Nx * Ny), dtype=complex)
    rho[np.ix_(mode_sites, mode_sites)] = psi @ psi.conj().T
    return rho, mode_sites

import numpy as np
import pytest
import scipy.sparse as sp

from modules.lattice import Lattice_2d
from modules.qwz_model import QWZ_Hamiltonian_Kwant, mass_junction
from modules.opdm import spectrum, OPDM
from modules.info_lattice import (GaussianState, InfoLattice2d, entropy_from_occupations, strip_local_information,
                                  average_strip_information)


def ground_state_OPDM(Nx, Ny, M):
    lattice = Lattice_2d(Nx=Nx, Ny=Ny)
    lattice.build_lattice()
    energy, states = spectrum(QWZ_Hamiltonian_Kwant(lattice, {'t': 1., 'M': M}).finalized().hamiltonian_submatrix())
    return lattice, OPDM(energy, states)


def many_body_entropy(h, subsystem_modes):
    """ Entropy (bits) of a set of modes in the many-body ground state of the quadratic Hamiltonian c^dag h c."""
    n = h.shape[0]
    order = list(subsystem_modes) + [m for m in range(n) if m not in subsystem_modes]
    h = h[np.ix_(order, order)]
    # Jordan-Wigner annihilation operators
    I2, Z = sp.identity(2), sp.diags([1., -1.])
    a = sp.csr_matrix([[0., 1.], [0., 0.]])
    c = []
    for j in range(n):
        ops = [Z] * j + [a] + [I2] * (n - j - 1)
        op = ops[0]
        for o in ops[1:]:
            op = sp.kron(op, o, format='csr')
        c.append(op)
    H = sum(h[i, j] * (c[i].T.conj() @ c[j]) for i in range(n) for j in range(n))
    energy, states = np.linalg.eigh(H.toarray())
    psi = states[:, 0].reshape(2 ** len(subsystem_modes), -1)
    p = np.linalg.svd(psi, compute_uv=False) ** 2
    p = p[p > 1e-14]
    return -np.sum(p * np.log2(p))


def test_gaussian_entropy_matches_many_body():
    rng = np.random.default_rng(1)
    n = 8
    h = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    h = h + h.conj().T
    energy, states = np.linalg.eigh(h)
    rho = states[:, energy < 0] @ states[:, energy < 0].conj().T
    # <c_i^dag c_j> = (U U^dag)_{ji}: the Gaussian entropy only needs the spectrum, which is the same for rho^T
    state = GaussianState(rho, norbs=1)
    for modes in [[0, 1], [2, 5, 7], [1, 3, 4, 6, 7]]:
        assert np.isclose(state.entanglement_entropy(np.array(modes)), many_body_entropy(h, modes))


def test_complement_trick():
    lattice, rho = ground_state_OPDM(4, 4, -1.)
    state = GaussianState(rho)
    assert state.pure
    sites = lattice.site_grid(0, 0, 3, 4).ravel()
    n = np.linalg.eigvalsh(rho[np.ix_(np.repeat(2 * sites, 2) + np.tile([0, 1], len(sites)),
                                      np.repeat(2 * sites, 2) + np.tile([0, 1], len(sites)))])
    assert np.isclose(state.entanglement_entropy(sites), entropy_from_occupations(n))


def zenodo_local_information(i, lx, ly, nx, ny):
    """ Scalar inclusion-exclusion formula of the reproduction code of arXiv:2512.20793 (demo/lattice.py)."""
    return i[lx, ly, nx, ny] \
        - i[lx - 1, ly, nx, ny] - i[lx - 1, ly, nx + 1, ny] \
        - i[lx, ly - 1, nx, ny] - i[lx, ly - 1, nx, ny + 1] \
        + i[lx - 2, ly, nx + 1, ny] \
        + i[lx, ly - 2, nx, ny + 1] \
        + i[lx - 1, ly - 1, nx, ny] + i[lx - 1, ly - 1, nx + 1, ny + 1] \
        + i[lx - 1, ly - 1, nx + 1, ny] + i[lx - 1, ly - 1, nx, ny + 1] \
        - i[lx - 2, ly - 1, nx + 1, ny] - i[lx - 2, ly - 1, nx + 1, ny + 1] \
        - i[lx - 1, ly - 2, nx, ny + 1] - i[lx - 1, ly - 2, nx + 1, ny + 1] \
        + i[lx - 2, ly - 2, nx + 1, ny + 1]


@pytest.fixture(scope='module')
def info_lattice_topological():
    lattice, rho = ground_state_OPDM(6, 5, -1.)
    info = InfoLattice2d(lattice.site_grid())
    info.compute(GaussianState(rho))
    return lattice, rho, info


def test_inclusion_exclusion_matches_reference(info_lattice_topological):
    _, _, info = info_lattice_topological
    for lx in range(info.Nx):
        for ly in range(info.Ny):
            for nx in range(info.Nx - lx):
                for ny in range(info.Ny - ly):
                    assert np.isclose(info.i_local[lx, ly, nx, ny],
                                      zenodo_local_information(info.i_vn, lx, ly, nx, ny))


def test_decomposition_of_information(info_lattice_topological):
    lattice, rho, info = info_lattice_topological
    # Total information of a pure state: 2 bits per site
    assert np.isclose(info.total_information(), 2 * lattice.Nsites)
    # I(C) = sum of the local information of all rectangles inside C, Eq. (3)
    for (x0, y0, Lx, Ly) in [(0, 0, 3, 2), (1, 2, 4, 3), (2, 1, 2, 4)]:
        assert np.isclose(np.sum(info.info_in_subsystem(x0, y0, Lx, Ly)), info.i_vn[Lx - 1, Ly - 1, x0, y0])


def test_parallel_matches_serial(info_lattice_topological):
    lattice, rho, info = info_lattice_topological
    info_parallel = InfoLattice2d(lattice.site_grid())
    info_parallel.compute(GaussianState(rho), n_jobs=2)
    assert np.allclose(info.i_local, info_parallel.i_local)


def test_strip_matches_info_lattice(info_lattice_topological):
    lattice, rho, info = info_lattice_topological
    # Vertical strip of width 2 at x0 = 1: quasi-1D local information along y, Eq. (15) vs Eq. (17)
    x0, W = 1, 2
    i_strip = strip_local_information(GaussianState(rho), lattice.site_grid(x0, 0, W, lattice.Ny))
    for l in range(lattice.Ny):
        for n in range(lattice.Ny - l):
            from_lattice = sum(info.i_local[lx, l, x0 + nx, n] for lx in range(W) for nx in range(W - lx))
            assert np.isclose(i_strip[l, n], from_lattice)
    assert np.isclose(np.sum(i_strip), info.i_vn[W - 1, lattice.Ny - 1, x0, 0])


def test_chern_plus_and_minus_have_the_same_information():
    # H(-M) = -U H(M) U^dag with U = (-1)^(x+y): the entropies of all subsystems coincide
    lattice, rho_plus = ground_state_OPDM(5, 4, -1.)
    _, rho_minus = ground_state_OPDM(5, 4, 1.)
    info_plus, info_minus = InfoLattice2d(lattice.site_grid()), InfoLattice2d(lattice.site_grid())
    info_plus.compute(GaussianState(rho_plus))
    info_minus.compute(GaussianState(rho_minus))
    assert np.allclose(info_plus.i_local, info_minus.i_local)


def test_mass_junction():
    x = np.arange(10)
    assert np.allclose(mass_junction(x, -1, 1, 4.5, 0), np.where(x < 4.5, -1, 1))
    assert np.allclose(mass_junction(x, -1, 1, 4.5, 2.), np.tanh((x - 4.5) / 2.))

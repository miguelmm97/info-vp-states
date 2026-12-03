import numpy as np
import pytest

from modules.lattice import Lattice_2d
from modules.qwz_model import QWZ_Hamiltonian_Kwant, QWZ_bloch_Hamiltonian, check_site_order, anderson_disorder
from modules.opdm import spectrum, OPDM
from modules.topology import local_chern_marker, local_chern_marker_KPM, bulk_avg_marker, chern_number_FHS


@pytest.mark.parametrize('M, C', [(-1., 1), (1., -1), (3., 0), (-3., 0)])
def test_chern_number_FHS(M, C):
    assert np.isclose(chern_number_FHS(lambda kx, ky: QWZ_bloch_Hamiltonian(kx, ky, M), Nk=30), C)


@pytest.mark.parametrize('M, C', [(-1., 1), (1., -1), (3., 0)])
def test_local_marker_matches_chern_number(M, C):
    lattice = Lattice_2d(Nx=18, Ny=18)
    lattice.build_lattice()
    syst = QWZ_Hamiltonian_Kwant(lattice, {'t': 1., 'M': M}).finalized()
    check_site_order(syst)
    energy, states = spectrum(syst.hamiltonian_submatrix())
    marker = local_chern_marker(OPDM(energy, states), lattice.x, lattice.y)
    assert np.isclose(bulk_avg_marker(lattice.x, lattice.y, marker, 18, 18), C, atol=1e-3)
    assert np.isclose(np.sum(marker), 0, atol=1e-8)


def test_KPM_marker_matches_ED_in_the_bulk():
    lattice = Lattice_2d(Nx=16, Ny=16)
    lattice.build_lattice()
    syst = QWZ_Hamiltonian_Kwant(lattice, {'t': 1., 'M': -1.}).finalized()
    energy, states = spectrum(syst.hamiltonian_submatrix())
    marker = local_chern_marker(OPDM(energy, states), lattice.x, lattice.y)
    sites = np.array([lattice.site_index(x, y) for x in range(5, 11) for y in range(5, 11)])
    marker_KPM = local_chern_marker_KPM(syst.hamiltonian_submatrix(sparse=True), lattice.x, lattice.y, sites,
                                        num_moments=800)
    assert np.allclose(marker[sites], marker_KPM, atol=1e-3)


def test_anderson_disorder_is_an_onsite_potential():
    lattice = Lattice_2d(Nx=6, Ny=5)
    lattice.build_lattice()
    V = anderson_disorder(lattice.Nsites, 2., np.random.default_rng(1))
    assert np.all(np.abs(V) <= 1.)
    H0 = QWZ_Hamiltonian_Kwant(lattice, {'t': 1., 'M': -1.}).finalized().hamiltonian_submatrix()
    H = QWZ_Hamiltonian_Kwant(lattice, {'t': 1., 'M': -1., 'V': V}).finalized().hamiltonian_submatrix()
    assert np.allclose(H - H0, np.kron(np.diag(V), np.eye(2)))

"""
Spectrum and one-particle density matrix (OPDM) of non-interacting Hamiltonians.

Since the ground state is Gaussian, the OPDM rho_ij = <c_i^dagger c_j> (here stored as the projector onto the
occupied single-particle states, rho = sum_{E_n < Ef} |n><n|) contains all the information of the state.

Adapted from OPDM.py in https://github.com/miguelmm97/local-markers-2d-Z2.
"""

#%% modules setup

# Math
import numpy as np
import scipy.linalg as la

# Managing logging
import logging
import modules.logging_config  # noqa: F401 (registers the TRACE level as a side effect)

loger_opdm = logging.getLogger(__name__)


#%% Module

def spectrum(H):
    """
    Input:
    H -> np.ndarray: Hamiltonian matrix

    Output:
    energy -> np.ndarray: sorted eigenvalues of H
    eigenstates -> np.ndarray: corresponding eigenvectors of H (columns)
    """
    loger_opdm.trace('Calculating eigenstates...')
    # LAPACK's MRRR driver: same result as np.linalg.eigh, several times faster for the matrices used here
    energy, eigenstates = la.eigh(H, driver='evr')
    idx = energy.argsort()
    return energy[idx], eigenstates[:, idx]


def OPDM(energy, eigenstates, Ef=0., gap_tol=1e-10):
    """
    Input:
    energy -> np.ndarray: sorted eigenvalues of H
    eigenstates -> np.ndarray: corresponding eigenvectors of H
    Ef -> float: Fermi energy (all states with E < Ef are occupied)
    gap_tol -> float: warns if a state lies closer than this to the Fermi energy

    Output:
    rho -> np.ndarray: one-particle density matrix (projector onto the occupied states)
    """
    if np.any(np.abs(energy - Ef) < gap_tol):
        loger_opdm.warning('There are states at the Fermi energy: the ground state is degenerate.')
    occupied = energy < Ef
    U = eigenstates[:, occupied]
    loger_opdm.trace(f'Number of occupied states: {np.sum(occupied)} / {len(energy)}')
    return U @ U.conj().T


def orbital_indices(site_indices, norbs=2):
    """ Matrix indices of all orbitals of the given sites (orbitals of site i are norbs*i, ..., norbs*i + norbs - 1)."""
    site_indices = np.asarray(site_indices)
    return (norbs * site_indices[..., None] + np.arange(norbs)).reshape(*site_indices.shape[:-1], -1)


def reduced_OPDM(rho, site_indices, norbs=2):
    """
    Input:
    rho -> np.ndarray: one-particle density matrix
    site_indices -> np.ndarray: sites of the region A where the OPDM is restricted

    Output:
    rho_red -> np.ndarray: restricted one-particle density matrix in region A
    """
    idx = orbital_indices(site_indices, norbs)
    return rho[np.ix_(idx, idx)]


def local_DoS(state, Nsites, norbs=2):
    """
    Input:
    state -> np.ndarray: single-particle state
    Nsites -> int: number of sites

    Output:
    local_DoS -> np.ndarray: weight |psi(r)|^2 of the state on each site (summed over orbitals)
    """
    return np.sum(np.abs(state.reshape(Nsites, norbs)) ** 2, axis=1)

"""
Topological invariants of the QWZ model: local Chern marker in real space and Chern number in momentum space.

Local Chern marker (Bianco and Resta, PRB 84, 241106 (2011)):
    C(r) = -4 pi Im sum_alpha <r alpha| P X Q Y P |r alpha> = 4 pi Im sum_alpha <r alpha| P X P Y P |r alpha>,
with P the OPDM (projector onto the occupied states), Q = 1 - P, and X, Y the position operators. The second form
follows from Im <r|P X Y P|r> = 0. With open boundaries sum_r C(r) = 0 exactly (trace of a commutator), so the
bulk value C is compensated by the edges.

The marker can be computed from the full OPDM (exact diagonalization), or with the kernel polynomial method
(KPM) applying P to the local orbitals, which only needs sparse matrix-vector products (adapted from the KPM
local marker in https://github.com/miguelmm97/Amorphous-nanowires).

The structure follows marker.py in https://github.com/miguelmm97/local-markers-2d-Z2.
"""

#%% modules setup

# Math
from numpy import pi
import numpy as np
from scipy.sparse import identity
from scipy.sparse.linalg import eigsh

# Kwant
from kwant.kpm import jackson_kernel

# Managing logging
import logging
import modules.logging_config  # noqa: F401 (registers the TRACE level as a side effect)

loger_marker = logging.getLogger(__name__)


#%% Local marker (exact diagonalization)

def local_chern_marker(rho, x, y, norbs=2):
    """
    Input:
    rho -> np.ndarray: one-particle density matrix (projector onto the occupied states)
    x, y -> np.ndarray: coordinates of the lattice sites
    norbs -> int: number of orbitals per site

    Output:
    marker -> np.ndarray: local Chern marker at each site
    """
    loger_marker.trace('Calculating the local Chern marker...')
    X, Y = np.repeat(x, norbs), np.repeat(y, norbs)

    # Diagonal of P X P Y P: only P X P needs a full matrix product, the rest is an elementwise product
    PXP = (rho * X[None, :]) @ rho
    diag = np.sum(PXP * Y[None, :] * rho.T, axis=1)
    return 4 * pi * np.imag(diag).reshape(-1, norbs).sum(axis=1)


def bulk_avg_marker(x, y, local_marker, Nx, Ny, cutoff_x=0.25, cutoff_y=0.25):
    """ Average of the marker in the central region of the sample (a fraction cutoff away from each edge)."""
    bool_x = (x > (Nx - 1) * cutoff_x) & (x < (Nx - 1) * (1 - cutoff_x))
    bool_y = (y > (Ny - 1) * cutoff_y) & (y < (Ny - 1) * (1 - cutoff_y))
    return np.mean(local_marker[bool_x & bool_y])


#%% Local marker (kernel polynomial method)

def rescale_hamiltonian(H, eps=0.05, bounds=None):
    """
    Rescales the spectrum of H into [-1 + eps/2, 1 - eps/2] for the Chebyshev expansion.

    Output:
    H_rescaled -> scipy.sparse matrix: (H - b) / a
    (a, b) -> tuple: rescaling factors
    """
    if bounds is None:
        Emax = eigsh(H, k=1, which='LA', return_eigenvectors=False, tol=1e-4)[0]
        Emin = eigsh(H, k=1, which='SA', return_eigenvectors=False, tol=1e-4)[0]
    else:
        Emin, Emax = bounds
    a = (Emax - Emin) / (2 - eps)
    b = (Emax + Emin) / 2
    return (H - b * identity(H.shape[0], format='csr')) / a, (a, b)


def OPDM_KPM(vectors, H_rescaled, a, b, Ef=0., num_moments=500):
    """
    Applies the projector onto the occupied states, P = theta(Ef - H), to a block of vectors with a Chebyshev
    expansion and the Jackson kernel (see PRR 2, 013229 (2020)).

    Input:
    vectors -> np.ndarray: (dim, m) block of vectors
    H_rescaled, (a, b) -> output of rescale_hamiltonian
    Ef -> float: Fermi energy
    num_moments -> int: number of Chebyshev moments

    Output:
    P_vectors -> np.ndarray: (dim, m) block P @ vectors
    """
    phi_f = np.arccos((Ef - b) / a)
    g = jackson_kernel(np.ones(num_moments))
    m = np.arange(1, num_moments)
    coefs = -2 * g[1:] * np.sin(m * phi_f) / (m * pi)

    # Chebyshev recursion T_{m+1} = 2 H T_m - T_{m-1}
    P_vectors = (1 - phi_f / pi) * vectors
    T_prev, T_curr = vectors, H_rescaled @ vectors
    P_vectors = P_vectors + coefs[0] * T_curr
    for c in coefs[1:]:
        T_prev, T_curr = T_curr, 2 * (H_rescaled @ T_curr) - T_prev
        P_vectors = P_vectors + c * T_curr
    return P_vectors


def local_chern_marker_KPM(H, x, y, site_indices, norbs=2, Ef=0., num_moments=500, bounds=None, block_size=64):
    """
    Local Chern marker on a selection of sites, using the KPM for the projector:
        <r a| P X P Y P |r a> = (X P|r a>)^dagger P (Y P|r a>),
    so each orbital needs two applications of P. Orbitals are processed in blocks of vectors.

    Input:
    H -> scipy.sparse matrix: Hamiltonian
    x, y -> np.ndarray: coordinates of all lattice sites
    site_indices -> np.ndarray: sites where the marker is computed
    norbs -> int: number of orbitals per site
    Ef -> float: Fermi energy
    num_moments -> int: number of Chebyshev moments
    bounds -> tuple: (Emin, Emax) spectral bounds of H (computed with eigsh if None)
    block_size -> int: number of sites processed at the same time

    Output:
    marker -> np.ndarray: local Chern marker on the selected sites
    """
    H_rescaled, (a, b) = rescale_hamiltonian(H.tocsr(), bounds=bounds)
    X, Y = np.repeat(x, norbs), np.repeat(y, norbs)
    site_indices = np.asarray(site_indices)
    marker = np.zeros((len(site_indices),))

    for start in range(0, len(site_indices), block_size):
        loger_marker.trace(f'KPM marker: sites {start}/{len(site_indices)}')
        sites = site_indices[start: start + block_size]
        orbs = (norbs * sites[:, None] + np.arange(norbs)).ravel()
        local_states = np.zeros((H.shape[0], len(orbs)), dtype=np.complex128)
        local_states[orbs, np.arange(len(orbs))] = 1.

        P_psi = OPDM_KPM(local_states, H_rescaled, a, b, Ef=Ef, num_moments=num_moments)
        PYP_psi = OPDM_KPM(Y[:, None] * P_psi, H_rescaled, a, b, Ef=Ef, num_moments=num_moments)
        values = np.sum((X[:, None] * P_psi).conj() * PYP_psi, axis=0)
        marker[start: start + block_size] = 4 * pi * np.imag(values).reshape(-1, norbs).sum(axis=1)

    return marker


#%% Chern number in momentum space

def chern_number_FHS(bloch_hamiltonian, Nk=60, n_occ=1):
    """
    Chern number of the n_occ lowest bands with the Fukui-Hatsugai-Suzuki lattice method
    (J. Phys. Soc. Jpn. 74, 1674 (2005)).

    Sign convention: C = (1/2pi) int d^2k Omega, with Berry connection A = i <u|d_k u> and curvature
    Omega = d_kx A_y - d_ky A_x (as in Xiao, Chang and Niu, RMP 82, 1959 (2010)). This is the convention for
    which the bulk value of the Bianco-Resta marker above equals C. The plaquette phases of the FHS method
    are -Omega d^2k in this convention (FHS/TKNN use A = <u|d_k u>), hence the minus sign below.
    For the QWZ model: C = +1 for -2 < M < 0, C = -1 for 0 < M < 2, and C = 0 for |M| > 2.

    Input:
    bloch_hamiltonian -> function (kx, ky) -> np.ndarray: Bloch Hamiltonian
    Nk -> int: number of k points along each direction
    n_occ -> int: number of occupied bands

    Output:
    C -> float: Chern number (integer up to numerical precision)
    """
    ks = 2 * pi * np.arange(Nk) / Nk
    dim = bloch_hamiltonian(0., 0.).shape[0]
    U = np.zeros((Nk, Nk, dim, n_occ), dtype=np.complex128)
    for i, kx in enumerate(ks):
        for j, ky in enumerate(ks):
            U[i, j] = np.linalg.eigh(bloch_hamiltonian(kx, ky))[1][:, :n_occ]

    def link(U1, U2):
        overlap = np.linalg.det(np.einsum('ijab,ijac->ijbc', U1.conj(), U2))
        return overlap / np.abs(overlap)

    Ux = link(U, np.roll(U, -1, axis=0))
    Uy = link(U, np.roll(U, -1, axis=1))
    F = np.angle(Ux * np.roll(Uy, -1, axis=0) / (np.roll(Ux, -1, axis=1) * Uy))
    return - np.sum(F) / (2 * pi)

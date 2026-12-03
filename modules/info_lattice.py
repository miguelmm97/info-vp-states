"""
Two-dimensional information lattice for Gaussian (free-fermion) states.

Implements the inclusion-exclusion local information on rectangular subsystems of arXiv:2512.20793
("Higher-Dimensional Information Lattice: Quantum State Characterization through Inclusion-Exclusion Local
Information"), following the structure of the InformationLattice class in its reproduction code
(Zenodo, doi:10.5281/zenodo.18713641, demo/lattice.py), with the same array conventions:

    i_vn[lx, ly, nx, ny]    : von Neumann information I(C) = log2(dim C) - S(C) of the rectangle C^(lx ly)_(nx ny)
    i_local[lx, ly, nx, ny] : inclusion-exclusion local information, Eq. (10) of the paper,

where (nx, ny) is the bottom-left corner of the rectangle and (lx, ly) its scale, i.e. it contains (lx+1) x (ly+1)
sites. Information is measured in bits.

For a Gaussian state, the entropy of a subsystem A follows from the eigenvalues n_k of the OPDM restricted to A,
    S(A) = - sum_k [n_k log2 n_k + (1 - n_k) log2 (1 - n_k)],
and each site carries norbs fermionic modes, so log2(dim A) = norbs |A|. For a pure state S(A) = S(complement),
which is used to diagonalize the smallest of the two matrices.

The entropies of all rectangles with the same scale (lx, ly) form one job; jobs run in parallel processes with
joblib (threads do not help here because LAPACK holds the GIL/BLAS lock in this environment).
"""

#%% modules setup

# Math
import numpy as np

# Parallelisation
from joblib import Parallel, delayed

# Managing logging
import logging
import modules.logging_config  # noqa: F401 (registers the TRACE level as a side effect)

# Modules
from modules.opdm import orbital_indices

loger_info = logging.getLogger(__name__)


#%% Gaussian states

def entropy_from_occupations(n, tol=1e-14):
    """
    Input:
    n -> np.ndarray: eigenvalues of a restricted OPDM (last axis)
    tol -> float: occupations closer than tol to 0 or 1 do not contribute

    Output:
    S -> np.ndarray: von Neumann entropy in bits (sum over the last axis)
    """
    mixed = (n > tol) & (n < 1 - tol)
    n = np.clip(n, tol, 1 - tol)
    h = - n * np.log2(n) - (1 - n) * np.log2(1 - n)
    return np.sum(np.where(mixed, h, 0.), axis=-1)


class GaussianState:
    """
    Gaussian state described by its one-particle density matrix.

    Parameters
    ----------
    rho : np.ndarray
        One-particle density matrix (orbitals of site i in entries norbs*i, ..., norbs*i + norbs - 1).
    norbs : int
        Number of orbitals (fermionic modes) per site.
    """

    def __init__(self, rho, norbs=2):
        self.rho = rho
        self.norbs = norbs
        self.Nsites = rho.shape[0] // norbs

        # rho is a projector (pure state) iff Tr(rho - rho^2) = sum_k n_k (1 - n_k) = 0
        self.pure = np.abs(np.trace(rho).real - np.sum(np.abs(rho) ** 2)) < 1e-8
        loger_info.trace(f'Gaussian state: pure = {self.pure}')

    def entanglement_entropy(self, sites):
        """ Entropy (bits) of the subsystem formed by the given sites."""
        return self.entanglement_entropies(np.asarray(sites)[None, :])[0]

    def entanglement_entropies(self, sites_batch, max_memory=2e8):
        """
        Entropies of a batch of subsystems with the same number of sites.

        Input:
        sites_batch -> np.ndarray (nbatch, nsites): sites of each subsystem
        max_memory -> float: maximum memory (bytes) used by a stack of restricted OPDMs

        Output:
        S -> np.ndarray (nbatch, ): entropies in bits
        """
        sites_batch = np.atleast_2d(sites_batch)
        nbatch, nsites = sites_batch.shape

        # For pure states S(A) = S(A^c): diagonalize the smallest of the two restricted OPDMs
        if self.pure and nsites > self.Nsites / 2:
            mask = np.ones((nbatch, self.Nsites), dtype=bool)
            mask[np.arange(nbatch)[:, None], sites_batch] = False
            sites_batch = np.nonzero(mask)[1].reshape(nbatch, self.Nsites - nsites)
        if sites_batch.shape[1] == 0:
            return np.zeros((nbatch, ))

        # Restricted OPDMs stacked in chunks, diagonalized together
        idx = orbital_indices(sites_batch, self.norbs)
        dim = idx.shape[1]
        chunk = max(1, int(max_memory // (16 * dim ** 2)))
        S = np.zeros((nbatch, ))
        for start in range(0, nbatch, chunk):
            ii = idx[start: start + chunk]
            rho_red = self.rho[ii[:, :, None], ii[:, None, :]]
            S[start: start + chunk] = entropy_from_occupations(np.linalg.eigvalsh(rho_red))
        return S


#%% Information lattice

def rectangle_sites(site_grid, lx, ly):
    """ Sites of all rectangles of scale (lx, ly) in site_grid, as an array (npositions, (lx+1)(ly+1))."""
    Nx, Ny = site_grid.shape
    return np.array([site_grid[nx: nx + lx + 1, ny: ny + ly + 1].ravel()
                     for nx in range(Nx - lx) for ny in range(Ny - ly)])


def shape_entropies(state, site_grid, lx, ly):
    """ Entropies of all rectangles of scale (lx, ly), as an array S[nx, ny]."""
    Nx, Ny = site_grid.shape
    return state.entanglement_entropies(rectangle_sites(site_grid, lx, ly)).reshape(Nx - lx, Ny - ly)


class InfoLattice2d:
    """
    Information lattice for rectangular subsystems of a 2D square lattice.

    Parameters
    ----------
    site_grid : np.ndarray (Nx, Ny)
        site_grid[x, y] is the index (in the OPDM) of the site at (x, y). Lattice_2d.site_grid() gives the full
        sample, or a rectangular window of it (the information lattice of the reduced state in the window).
    norbs : int
        Number of orbitals (fermionic modes) per site.

    Attributes
    ----------
    i_vn : np.ndarray (Nx+2, Ny+2, Nx+1, Ny+1)
        Von Neumann information of each rectangle; the extra entries are zero and make the inclusion-exclusion
        formula well defined at the smallest scales (same trick as the reproduction code of the paper).
    i_local : np.ndarray (Nx, Ny, Nx, Ny)
        Inclusion-exclusion local information i_local[lx, ly, nx, ny] (zero for rectangles outside the sample).
    """

    def __init__(self, site_grid, norbs=2):
        self.site_grid = np.asarray(site_grid)
        self.Nx, self.Ny = self.site_grid.shape
        self.norbs = norbs
        self.i_vn = np.zeros((self.Nx + 2, self.Ny + 2, self.Nx + 1, self.Ny + 1))
        self.i_local = np.zeros((self.Nx, self.Ny, self.Nx, self.Ny))

    def compute(self, state, n_jobs=1):
        """ Computes the information lattice of state (a GaussianState, or any object with entanglement_entropies)."""
        self.compute_von_neumann_information(state, n_jobs=n_jobs)
        self.compute_local_information()

    def compute_von_neumann_information(self, state, n_jobs=1):
        """ Fills i_vn with I(C) = norbs |C| - S(C) for all rectangles C."""
        Nx, Ny = self.Nx, self.Ny
        N = getattr(state, 'Nsites', Nx * Ny)

        # Jobs: one per scale, ordered by decreasing cost (number of rectangles x matrix dimension^3)
        def cost(shape):
            size = (shape[0] + 1) * (shape[1] + 1)
            size = min(size, N - size) if getattr(state, 'pure', False) else size
            return (Nx - shape[0]) * (Ny - shape[1]) * (size ** 3 + 100)
        shapes = sorted([(lx, ly) for lx in range(Nx) for ly in range(Ny)], key=cost, reverse=True)

        loger_info.info(f'Information lattice of a {Nx}x{Ny} region: {len(shapes)} scales, n_jobs={n_jobs}')
        if n_jobs == 1:
            results = (shape_entropies(state, self.site_grid, lx, ly) for lx, ly in shapes)
        else:
            results = Parallel(n_jobs=n_jobs, backend='loky', batch_size=1, return_as='generator')(
                delayed(shape_entropies)(state, self.site_grid, lx, ly) for lx, ly in shapes)

        total_cost, done_cost, next_log = sum(cost(s) for s in shapes), 0, 0.1
        for (lx, ly), S in zip(shapes, results):
            self.i_vn[lx, ly, :Nx - lx, :Ny - ly] = self.norbs * (lx + 1) * (ly + 1) - S
            done_cost += cost((lx, ly))
            if done_cost / total_cost >= next_log:
                loger_info.info(f'Von Neumann information: {100 * done_cost / total_cost:.0f}% done')
                next_log += 0.1

    def compute_local_information(self):
        """
        Inclusion-exclusion local information, Eq. (10) of arXiv:2512.20793, i = Delta_y Delta_x I, evaluated for
        all positions of a given scale at once. Indices lx - 1, lx - 2 < 0 and nx + 1 = Nx - lx + 1 fall onto the
        zero padding of i_vn.
        """
        i = self.i_vn
        for lx in range(self.Nx):
            for ly in range(self.Ny):
                mx, my = self.Nx - lx, self.Ny - ly

                def I(dlx, dly, sx, sy):
                    return i[lx - dlx, ly - dly, sx: sx + mx, sy: sy + my]

                self.i_local[lx, ly, :mx, :my] = (
                    I(0, 0, 0, 0)
                    - I(1, 0, 0, 0) - I(1, 0, 1, 0) - I(0, 1, 0, 0) - I(0, 1, 0, 1)
                    + I(2, 0, 1, 0) + I(0, 2, 0, 1)
                    + I(1, 1, 0, 0) + I(1, 1, 1, 1) + I(1, 1, 1, 0) + I(1, 1, 0, 1)
                    - I(2, 1, 1, 0) - I(2, 1, 1, 1) - I(1, 2, 0, 1) - I(1, 2, 1, 1)
                    + I(2, 2, 1, 1)
                )

    # Reduced quantities (Sec. III B of the paper)
    def total_information(self):
        """ Sum of all local information, equal to the information of the whole region."""
        return np.sum(self.i_local)

    def info_per_multiscale(self):
        """ Information per multiscale I(lx, ly) = sum over positions of i_local, Eq. (14)."""
        return np.sum(self.i_local, axis=(2, 3))

    def quasi1d_info_per_scale(self, axis='x'):
        """ Quasi-1D information per scale I(l_x) (or I(l_y)), Eq. (16)."""
        return self.info_per_multiscale().sum(axis=1 if axis == 'x' else 0)

    def info_in_subsystem(self, x0, y0, Lx, Ly):
        """
        Information per multiscale inside the rectangle with bottom-left corner (x0, y0) and Lx x Ly sites,
        I(l)|_C = sum of the local information of the rectangles contained in C, Eq. (14).
        """
        out = np.zeros((Lx, Ly))
        for lx in range(Lx):
            for ly in range(Ly):
                out[lx, ly] = np.sum(self.i_local[lx, ly, x0: x0 + Lx - lx, y0: y0 + Ly - ly])
        return out

    def info_bulk_and_edge(self, zeta):
        """
        Splits the information per multiscale into the contribution of the rectangles at a distance >= zeta from
        all edges (bulk) and the rest (edge), as in Fig. 9 of the paper.
        """
        bulk = np.zeros((self.Nx, self.Ny))
        for lx in range(self.Nx):
            for ly in range(self.Ny):
                if (lx + 1 <= self.Nx - 2 * zeta) and (ly + 1 <= self.Ny - 2 * zeta):
                    bulk[lx, ly] = np.sum(self.i_local[lx, ly, zeta: self.Nx - lx - zeta, zeta: self.Ny - ly - zeta])
        return bulk, self.info_per_multiscale() - bulk

    def local_info_map(self, scales):
        """
        Real-space map of the local information on a set of scales: the local information of each rectangle is
        spread uniformly over its sites, so that the map adds up to the information on those scales.

        Input:
        scales -> list of (lx, ly)

        Output:
        info_map -> np.ndarray (Nx, Ny)
        """
        info_map = np.zeros((self.Nx, self.Ny))
        for lx, ly in scales:
            weights = self.i_local[lx, ly, :self.Nx - lx, :self.Ny - ly] / ((lx + 1) * (ly + 1))
            for dx in range(lx + 1):
                for dy in range(ly + 1):
                    info_map[dx: dx + self.Nx - lx, dy: dy + self.Ny - ly] += weights
        return info_map


#%% Quasi-1D information along strips (edges and interfaces)

def strip_local_information(state, site_grid, norbs=2, n_jobs=1):
    """
    Quasi-1D local information along a strip, coarse grained over its width (Eqs. (15)-(17) of the paper):
    each row of W sites across the strip is a supersite, and
        i^l_n = I^l_n - I^{l-1}_n - I^{l-1}_{n+1} + I^{l-2}_{n+1},
    with I^l_n the information of the W x (l+1) rectangle of the strip starting at row n.

    Input:
    state -> GaussianState
    site_grid -> np.ndarray (W, L): site indices of the strip, site_grid[w, n] with n running along the strip
    norbs -> int: orbitals per site
    n_jobs -> int: number of parallel processes

    Output:
    i_strip -> np.ndarray (L, L): i_strip[l, n] (zero for n >= L - l)
    """
    W, L = site_grid.shape

    def batch(l):
        return np.array([site_grid[:, n: n + l + 1].ravel() for n in range(L - l)])

    if n_jobs == 1:
        entropies = [state.entanglement_entropies(batch(l)) for l in range(L)]
    else:
        entropies = Parallel(n_jobs=n_jobs, backend='loky', batch_size=1)(
            delayed(state.entanglement_entropies)(batch(l)) for l in range(L))

    I = np.zeros((L + 2, L + 1))
    for l in range(L):
        I[l, :L - l] = norbs * W * (l + 1) - entropies[l]

    i_strip = np.zeros((L, L))
    for l in range(L):
        m = L - l
        i_strip[l, :m] = I[l, :m] - I[l - 1, :m] - I[l - 1, 1: m + 1] + I[l - 2, 1: m + 1]
    return i_strip


def average_strip_information(i_strip):
    """ Average quasi-1D local information at each scale, Eq. (25) of the paper: (1/N_l) sum_n i^l_n."""
    L = i_strip.shape[0]
    return np.array([np.mean(i_strip[l, :L - l]) for l in range(L)])

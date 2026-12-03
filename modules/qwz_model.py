"""
Qi-Wu-Zhang (QWZ) Chern insulator on the square lattice, built with kwant.

Bloch Hamiltonian:
    H(k) = t sin(kx) sigma_x + t sin(ky) sigma_y + [M + t cos(kx) + t cos(ky)] sigma_z,

which in real space has an onsite term M sigma_z and nearest-neighbour hoppings
    H[r + d, r] = (t / 2) (sigma_z + i d . sigma),    d = +-x, +-y.
Phases (t = 1): C = +1 for -2 < M < 0, C = -1 for 0 < M < 2 and C = 0 for |M| > 2 (convention in
topology.chern_number_FHS, consistent with the local Chern marker).

The mass M can be uniform or a function M(x, y) of position, which is how the junctions between C = +1
and C = -1 are built (see mass_junction). An onsite potential V_i sigma_0 can be added on top, e.g. Anderson
disorder (see anderson_disorder).

The structure follows Hamiltonian_Kwant.py in https://github.com/miguelmm97/local-HOTIs.
"""

#%% modules setup

# Math
from numpy import pi
import numpy as np

# Kwant
import kwant

# Managing logging
import logging
import modules.logging_config  # noqa: F401 (registers the TRACE level as a side effect)

# Modules
from modules.lattice import Lattice_2d_Kwant

loger_kwant = logging.getLogger(__name__)


#%% Module

# Pauli matrices (orbital degree of freedom)
sigma_0 = np.eye(2, dtype=np.complex128)
sigma_x = np.array([[0, 1], [1, 0]], dtype=np.complex128)
sigma_y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
sigma_z = np.array([[1, 0], [0, -1]], dtype=np.complex128)


def displacement2D_kwant(site1, site0):
    """
    Input:
    site1: kwant.builder.Site -> site towards which we hop
    site0: kwant.builder.Site -> site from which we hop

    Output:
    d: float -> distance between the two sites
    phi: float -> azimuthal angle of the vector going from site0 to site1
    """
    v = site1.pos - site0.pos
    return np.sqrt(v[0] ** 2 + v[1] ** 2), np.arctan2(v[1], v[0])


def hopping(t, phi):
    """
    Input:
    t: float -> hopping amplitude
    phi: float -> azimuthal angle of the hop (0, pi/2, pi or 3pi/2 for nearest neighbours)

    Output:
    np.ndarray (2x2) -> hopping matrix H[r + d, r] = (t/2) (sigma_z + i d.sigma) with d = (cos phi, sin phi)
    """
    cos, sin = np.cos(phi), np.sin(phi)
    return 0.5 * t * ((np.abs(cos) + np.abs(sin)) * sigma_z + 1j * (cos * sigma_x + sin * sigma_y))


def mass_junction(x, M_left, M_right, x0, width):
    """
    Mass profile of the junction, interpolating from M_left to M_right around x = x0:
        M(x) = (M_left + M_right) / 2 + (M_right - M_left) / 2 * tanh((x - x0) / width)
    width = 0 gives an abrupt (step-like) junction.

    For M_left = -M_right = -M0, the Dirac masses at (0, pi) and (pi, 0) are M0 tanh((x - x0)/width). The
    continuum Dirac problem is then exactly solvable (Pöschl-Teller), with interface bands
        E_n(ky)^2 = ky^2 + Delta_n^2,  Delta_n^2 = M0^2 - (M0 - n/width)^2,  n = 0, 1, ... < M0 * width,
    (v = t = 1). The n = 0 band is the chiral mode, and n >= 1 are the massive Volkov-Pankratov states.
    """
    x = np.asarray(x, dtype=np.float64)
    if width == 0:
        return np.where(x < x0, M_left, M_right).astype(np.float64)
    return 0.5 * (M_left + M_right) + 0.5 * (M_right - M_left) * np.tanh((x - x0) / width)


def mass_stripe(x, M0, xc, d, width):
    """
    Mass profile of a stripe of mass +M0 (C = -1) and width d, centered at xc, in a background of mass -M0 (C = +1):
        M(x) = -M0 + M0 [tanh((x - x1) / width) - tanh((x - x2) / width)],   x1,2 = xc -+ d / 2,
    i.e. two junctions of opposite orientation at x1 and x2 (abrupt for width = 0). When d is not much larger than
    width the stripe is not fully inverted (and for d << width not inverted at all).
    """
    x = np.asarray(x, dtype=np.float64)
    x1, x2 = xc - d / 2, xc + d / 2
    if width == 0:
        return np.where((x > x1) & (x < x2), M0, -M0).astype(np.float64)
    return -M0 + M0 * (np.tanh((x - x1) / width) - np.tanh((x - x2) / width))


def VP_gaps(M0, width, t=1.):
    """
    Gaps Delta_n of the interface bands of the continuum Dirac model with a tanh mass (see mass_junction).
    The n = 0 entry (Delta_0 = 0) is the chiral mode, n >= 1 the Volkov-Pankratov states.
    """
    if width == 0:
        return np.array([0.])
    n = np.arange(0, int(np.ceil(M0 * width / t)))
    return np.sqrt(M0 ** 2 - (M0 - n * t / width) ** 2)


def anderson_disorder(Nsites, W, rng=None):
    """
    Anderson onsite disorder: one random energy per site, independent and uniformly distributed in [-W/2, W/2],
    entering the Hamiltonian as V_i sigma_0 (the same on both orbitals).
    """
    rng = np.random.default_rng() if rng is None else rng
    return rng.uniform(-W / 2, W / 2, Nsites)


def onsite_mass(M, x, y):
    """ Evaluates the mass term, which can be a number or a function M(x, y)."""
    return M(x, y) if callable(M) else M


def QWZ_Hamiltonian_Kwant(lattice_tree, param_dict):
    """
    Input:
    lattice_tree: Lattice_2d -> lattice structure of the sample
    param_dict: dict -> parameters of the Hamiltonian:
                't': hopping amplitude, 'M': mass, either a float or a function M(x, y),
                'V' (optional): onsite potential, np.ndarray with one entry per site (lattice label)

    Output:
    syst: kwant.builder.Builder -> QWZ model kwant system
    """

    # Load parameters into the builder namespace
    try:
        t = param_dict['t']
        M = param_dict['M']
    except KeyError as err:
        raise KeyError(f'Parameter error: {err}')
    V = param_dict.get('V', None)

    # Create SiteFamily from the lattice
    latt = Lattice_2d_Kwant(norbs=2, lattice=lattice_tree, name='qwz_model')

    # Hopping and onsite functions
    def onsite_potential(site):
        onsite = onsite_mass(M, site.pos[0], site.pos[1]) * sigma_z
        return onsite if V is None else onsite + V[site.tag[0]] * sigma_0

    def hopp(site1, site0):
        d, phi = displacement2D_kwant(site1, site0)
        return hopping(t, phi)

    # Initialise kwant system
    loger_kwant.trace('Creating kwant system...')
    syst = kwant.Builder()
    syst[(latt(i) for i in range(latt.Nsites))] = onsite_potential

    # Populate hoppings
    for i in range(latt.Nsites):
        for n in lattice_tree.neighbours[i]:
            syst[(latt(n), latt(i))] = hopp

    return syst


def check_site_order(fsyst):
    """
    The rest of the code assumes that the orbitals of site i (lattice label) occupy the entries 2i, 2i+1
    of the Hamiltonian matrix. This checks that kwant kept that ordering when finalizing the system.
    """
    tags = np.array([site.tag[0] for site in fsyst.sites])
    if not np.array_equal(tags, np.arange(len(tags))):
        raise ValueError('The kwant site ordering does not match the lattice labelling.')


def QWZ_ribbon_Kwant(Nx, param_dict):
    """
    QWZ ribbon: finite along x (sites x = 0, ..., Nx-1) and infinite along y. Used to compute the band
    structure E(ky) of the junctions (kwant.physics.Bands on the finalized system).

    Input:
    Nx: int -> width of the ribbon
    param_dict: dict -> 't': hopping amplitude, 'M': mass, float or function M(x, y)

    Output:
    ribbon: kwant.builder.Builder -> translationally invariant (along y) kwant system
    """
    t, M = param_dict['t'], param_dict['M']
    lat = kwant.lattice.square(a=1, norbs=2)
    ribbon = kwant.Builder(kwant.TranslationalSymmetry((0, 1)))

    def onsite_potential(site):
        return onsite_mass(M, site.pos[0], site.pos[1]) * sigma_z

    ribbon[(lat(i, 0) for i in range(Nx))] = onsite_potential
    ribbon[kwant.builder.HoppingKind((1, 0), lat, lat)] = hopping(t, 0.)
    ribbon[kwant.builder.HoppingKind((0, 1), lat, lat)] = hopping(t, pi / 2)
    return ribbon


def QWZ_scattering_Kwant(Nx, Ly, param_dict):
    """
    QWZ scattering region of Nx x Ly sites (open along x) between two clean semi-infinite leads along y, attached at
    the bottom (lead 0) and at the top (lead 1). Used to compute the transmission between the junction channels with
    kwant.smatrix.

    Input:
    Nx, Ly: int -> width and height of the scattering region
    param_dict: dict -> 't': hopping amplitude, 'M': mass in the scattering region, float or function M(x, y),
                'M_lead': mass in the leads, float or function M(x) (default: M(x, 0)),
                'V' (optional): onsite potential in the scattering region, one entry per site with label x + Nx y

    Output:
    syst: kwant.system.FiniteSystem -> finalized system with the two leads
    """
    t, M = param_dict['t'], param_dict['M']
    M_lead = param_dict.get('M_lead', lambda x: onsite_mass(M, x, 0))
    V = param_dict.get('V', None)
    lat = kwant.lattice.square(a=1, norbs=2)

    def onsite_potential(site):
        x, y = site.tag
        onsite = onsite_mass(M, x, y) * sigma_z
        return onsite if V is None else onsite + V[x + Nx * y] * sigma_0

    def onsite_lead(site):
        return (M_lead(site.tag[0]) if callable(M_lead) else M_lead) * sigma_z

    syst = kwant.Builder()
    syst[(lat(x, y) for x in range(Nx) for y in range(Ly))] = onsite_potential
    syst[kwant.builder.HoppingKind((1, 0), lat, lat)] = hopping(t, 0.)
    syst[kwant.builder.HoppingKind((0, 1), lat, lat)] = hopping(t, pi / 2)

    lead = kwant.Builder(kwant.TranslationalSymmetry((0, -1)))
    lead[(lat(x, 0) for x in range(Nx))] = onsite_lead
    lead[kwant.builder.HoppingKind((1, 0), lat, lat)] = hopping(t, 0.)
    lead[kwant.builder.HoppingKind((0, 1), lat, lat)] = hopping(t, pi / 2)
    syst.attach_lead(lead)
    syst.attach_lead(lead.reversed())
    return syst.finalized()


def QWZ_two_terminal_Kwant(Nx, Ny, param_dict):
    """
    QWZ scattering region of Nx x Ny sites (open along y) between two clean semi-infinite leads along x: lead 0 on the
    left with mass M_left and lead 1 on the right with mass M_right. For a junction sample with M_left = -M0 (C = +1)
    and M_right = +M0 (C = -1) each lead carries one chiral mode in each direction (its top and bottom edges), and
    the transmission from lead 0 to lead 1 is the probability that a particle travelling along the edge of one domain
    ends up on the edge of the other one after passing the junction and its corners.

    Input:
    Nx, Ny: int -> width and height of the scattering region
    param_dict: dict -> 't': hopping amplitude, 'M': mass in the scattering region, float or function M(x, y),
                'M_left', 'M_right': masses of the leads,
                'V' (optional): onsite potential in the scattering region, one entry per site with label x + Nx y

    Output:
    syst: kwant.system.FiniteSystem -> finalized system with the two leads
    """
    t, M = param_dict['t'], param_dict['M']
    V = param_dict.get('V', None)
    lat = kwant.lattice.square(a=1, norbs=2)

    def onsite_potential(site):
        x, y = site.tag
        onsite = onsite_mass(M, x, y) * sigma_z
        return onsite if V is None else onsite + V[x + Nx * y] * sigma_0

    syst = kwant.Builder()
    syst[(lat(x, y) for x in range(Nx) for y in range(Ny))] = onsite_potential
    syst[kwant.builder.HoppingKind((1, 0), lat, lat)] = hopping(t, 0.)
    syst[kwant.builder.HoppingKind((0, 1), lat, lat)] = hopping(t, pi / 2)

    for direction, mass in [(-1, param_dict['M_left']), (1, param_dict['M_right'])]:
        lead = kwant.Builder(kwant.TranslationalSymmetry((direction, 0)))
        lead[(lat(0, y) for y in range(Ny))] = mass * sigma_z
        lead[kwant.builder.HoppingKind((1, 0), lat, lat)] = hopping(t, 0.)
        lead[kwant.builder.HoppingKind((0, 1), lat, lat)] = hopping(t, pi / 2)
        syst.attach_lead(lead)
    return syst.finalized()


def QWZ_bloch_Hamiltonian(kx, ky, M, t=1.):
    """ Bloch Hamiltonian of the uniform QWZ model (2x2 matrix)."""
    return t * np.sin(kx) * sigma_x + t * np.sin(ky) * sigma_y + (M + t * np.cos(kx) + t * np.cos(ky)) * sigma_z

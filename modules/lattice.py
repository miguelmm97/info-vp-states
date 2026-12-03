"""
Square lattice in a rectangular sample, and its promotion to a kwant SiteFamily.

Adapted (crystalline case only) from the AmorphousLattice_2d classes in
https://github.com/miguelmm97/local-HOTIs and https://github.com/miguelmm97/local-markers-2d-Z2.

Site labelling convention used throughout the project: site i sits at (x, y) = (i % Nx, i // Nx), i.e.
i = x + Nx * y.
"""

#%% modules setup

# Math
import numpy as np
from scipy.spatial import KDTree

# Kwant
import kwant
import tinyarray as ta

# Managing classes
from dataclasses import dataclass, field

# Managing logging
import logging
import modules.logging_config  # noqa: F401 (registers the TRACE level as a side effect)

loger_lattice = logging.getLogger(__name__)


#%% Module

@dataclass
class Lattice_2d:

    # Class fields set upon instantiation
    Nx:  int                                        # Number of lattice sites along x direction
    Ny:  int                                        # Number of lattice sites along y direction
    r:   float = 1.1                                # Cutoff distance to consider neighbours (1.1 -> nearest neighbours)

    # Class fields that can only be set internally
    x: np.ndarray = field(init=False)               # x position of the sites
    y: np.ndarray = field(init=False)               # y position of the sites
    coords: np.ndarray = field(init=False)          # Coordinates of the lattice sites (2, Nsites)
    Nsites: int = field(init=False)                 # Number of sites in the sample
    neighbours: list = field(init=False)            # Neighbours list for each site

    # Methods for building the lattice
    def build_lattice(self):
        self.generate_configuration()
        self.generate_neighbour_tree()

    def generate_configuration(self):
        loger_lattice.trace('Generating square lattice...')
        self.Nsites = int(self.Nx * self.Ny)
        list_sites = np.arange(0, self.Nsites)
        self.x = (list_sites % self.Nx).astype(np.float64)
        self.y = (list_sites // self.Nx).astype(np.float64)
        self.coords = np.array([self.x, self.y])

    def generate_neighbour_tree(self):
        loger_lattice.trace('Generating neighbour tree...')
        self.neighbours = KDTree(self.coords.T).query_ball_point(self.coords.T, self.r)
        for i in range(self.Nsites):
            self.neighbours[i].remove(i)

    # Indexing of sites and rectangular regions
    def site_index(self, x, y):
        return int(x + self.Nx * y)

    def site_grid(self, x0=0, y0=0, Lx=None, Ly=None):
        """
        Site indices of a rectangular window, as an array grid[nx, ny] = index of site (x0 + nx, y0 + ny).
        The full sample is returned by default. This is the input the information lattice works with.
        """
        Lx = self.Nx - x0 if Lx is None else Lx
        Ly = self.Ny - y0 if Ly is None else Ly
        xs, ys = np.arange(x0, x0 + Lx), np.arange(y0, y0 + Ly)
        return xs[:, None] + self.Nx * ys[None, :]

    def plot_lattice(self, ax, sitecolor='deepskyblue', linkcolor='blue', alpha_site=1, alpha_link=1):
        ax.scatter(self.x, self.y, color=sitecolor, s=50, alpha=alpha_site)
        for site in range(self.Nsites):
            for n in self.neighbours[site]:
                ax.plot([self.x[site], self.x[n]], [self.y[site], self.y[n]], color=linkcolor,
                        alpha=alpha_link, linewidth=1)


class Lattice_2d_Kwant(kwant.builder.SiteFamily):
    """
    kwant.builder.SiteFamily built from a Lattice_2d instance. Sites are labelled by the integer tag i of
    the Lattice_2d class, and their position is read from the lattice coordinates.
    """
    def __init__(self, norbs, lattice, name=''):
        canonical_repr = f'Lattice_2d_Kwant(Nx={lattice.Nx}, Ny={lattice.Ny}, name={name})'
        super().__init__(canonical_repr, name, norbs)
        loger_lattice.trace('Initialising lattice as a SiteFamily...')
        self.coords = np.array([lattice.x, lattice.y]).T
        self.Nsites = lattice.Nsites
        self.Nx = lattice.Nx
        self.Ny = lattice.Ny

    def pos(self, tag):
        return self.coords[tag[0], :]

    def normalize_tag(self, tag):
        return ta.array(tag)

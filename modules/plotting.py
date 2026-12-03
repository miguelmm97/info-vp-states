"""
Plotting helpers shared by the figure scripts: style, colormaps and the nested plot of the 2D information lattice.

The colormaps follow the figure scripts of https://github.com/miguelmm97/local-HOTIs, and plot_info_lattice is
adapted from utils/plotting.py of the reproduction code of arXiv:2512.20793 (doi:10.5281/zenodo.18713641).
"""

#%% modules setup

# Math
import numpy as np

# Plotting
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib import cm
from matplotlib.patches import Rectangle
import matplotlib.tri as mtri
import seaborn as sns

# Modules
from modules.colorbar_marker import get_continuous_cmap


#%% Style

fontsize = 10
fontsize_inset = 8

def set_style():
    plt.rc('text', usetex=True)
    plt.rc('font', family='serif', size=fontsize)
    plt.rc('text.latex', preamble=r'\usepackage{amsmath}')
    plt.rc('axes', linewidth=0.6, labelsize=fontsize)
    plt.rc('xtick', labelsize=fontsize, direction='in', top=True)
    plt.rc('ytick', labelsize=fontsize, direction='in', right=True)
    plt.rc('xtick.major', width=0.6, size=3)
    plt.rc('ytick.major', width=0.6, size=3)
    plt.rc('xtick.minor', width=0.4, size=1.5)
    plt.rc('ytick.minor', width=0.4, size=1.5)
    plt.rc('legend', fontsize=fontsize_inset, frameon=False, handlelength=1.6)
    plt.rc('lines', linewidth=1.)


# Palette (mako, as in local-HOTIs)
palette = sns.color_palette('mako_r', as_cmap=True)
colors_mako = palette(np.linspace(0.1, 1, 100))
main_color = colors_mako[50]

# Blue, red and teal of the figures of Hannukainen et al., PRL 129, 277601 (2022)
color_blue, color_red, color_teal = '#3f6cff', '#ff416d', '#00b5a1'

# Colors for the edges and the junction
color_C_plus = color_blue                                  # C = +1 side
color_C_minus = color_red                                  # C = -1 side
color_junction = 'k'
color_bulk = '0.6'


def marker_colormap():
    """ Diverging colormap for local markers in [-1, 1] (red: -1, white: 0, blue: +1), as in PRL 129, 277601."""
    return get_continuous_cmap([color_red, '#ffffff', color_blue], float_list=[0., 0.5, 1.])


def marker_norm(vmax=1.):
    return mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)


def info_colormap():
    """ Diverging colormap for the local information (blue: negative, white: zero, red: positive)."""
    return plt.get_cmap('RdBu_r')


def info_norm(vmax, linthresh=1e-3):
    """ Symmetric logarithmic norm resolving the decay of the local information over several decades."""
    return mcolors.SymLogNorm(linthresh=linthresh, linscale=0.5, vmin=-vmax, vmax=vmax, base=10)


def panel_label(ax, label, x=0.03, y=0.97, color='k', **kwargs):
    ax.text(x, y, label, transform=ax.transAxes, ha='left', va='top', color=color, **kwargs)


#%% Plots

def plot_marker_map(ax, x, y, marker, cmap=None, norm=None, s=12, lw=0.08, ec='0.35'):
    """ Local marker on the lattice sites (thin site borders, so that small maps are not dominated by them)."""
    cmap = marker_colormap() if cmap is None else cmap
    norm = marker_norm() if norm is None else norm
    sc = ax.scatter(x, y, c=marker, cmap=cmap, norm=norm, edgecolor=ec, linewidths=lw, s=s, zorder=2)
    ax.set_aspect('equal')
    return sc


def plot_marker_image(ax, marker, Nx, Ny, cmap=None, norm=None):
    """
    Local marker as a continuous color plot over the sample (the lattice is regular, so the sites are not drawn):
    the values on the sites (site i = x + Nx y) are bilinearly interpolated, with each site at the centre of a unit cell.
    """
    cmap = marker_colormap() if cmap is None else cmap
    norm = marker_norm() if norm is None else norm
    im = ax.imshow(np.reshape(marker, (Ny, Nx)), origin='lower', cmap=cmap, norm=norm, interpolation='bilinear',
                   extent=(-0.5, Nx - 0.5, -0.5, Ny - 0.5))
    ax.set_aspect('equal')
    return im


def plot_info_per_multiscale(ax, info_multiscale, norm, cmap=None):
    """ Information per multiscale I(lx, ly), with l_x horizontal and l_y vertical (as in Fig. 9 of the paper)."""
    cmap = info_colormap() if cmap is None else cmap
    im = ax.imshow(info_multiscale.T, origin='lower', cmap=cmap, norm=norm, interpolation='nearest')
    ax.set_xlabel(r'$\ell_x$')
    ax.set_ylabel(r'$\ell_y$')
    return im


def block_starts(Nx, Ny, gap):
    """ Bottom-left corners (in cell units) of the blocks of the nested plot: block lx has Nx - lx cells along x."""
    x_starts = np.concatenate(([0], np.cumsum(Nx - np.arange(Nx) + gap)))
    y_starts = np.concatenate(([0], np.cumsum(Ny - np.arange(Ny) + gap)))
    return x_starts, y_starts


def plot_info_lattice(ax, i_local, norm, cmap=None, gap=None, border_lw=0.3, tick_every=5, max_scale=None):
    """
    Nested plot of the full 2D information lattice (as in Figs. 3-5 of arXiv:2512.20793): each scale (lx, ly) is a
    block placed at (lx, ly), and inside the block the local information of all positions (nx, ny) at that scale,
    one cell per position. Blocks shrink with the scale, as the number of positions does. Adapted from
    plot_infolattice in the reproduction code of the paper, drawing all blocks in a single axes.

    Input:
    ax -> matplotlib axes
    i_local -> np.ndarray: i_local[lx, ly, nx, ny]
    norm -> matplotlib norm for the colors
    gap -> float: separation between blocks (in units of one cell)
    tick_every -> int: label every tick_every scales
    max_scale -> int: only blocks with lx, ly <= max_scale are drawn (the full lattice of a large sample is not
                 readable at figure size)

    Output:
    mesh -> last QuadMesh drawn (for the colorbar)
    """
    cmap = info_colormap() if cmap is None else cmap
    Nx, Ny = i_local.shape[0], i_local.shape[1]
    gap = max(1, Nx // 15) if gap is None else gap
    Lx = Nx if max_scale is None else min(Nx, max_scale + 1)
    Ly = Ny if max_scale is None else min(Ny, max_scale + 1)

    x_starts, y_starts = block_starts(Nx, Ny, gap)

    for lx in range(Lx):
        for ly in range(Ly):
            mx, my = Nx - lx, Ny - ly
            X, Y = x_starts[lx] + np.arange(mx + 1), y_starts[ly] + np.arange(my + 1)
            mesh = ax.pcolormesh(X, Y, i_local[lx, ly, :mx, :my].T, cmap=cmap, norm=norm, rasterized=True)
            ax.add_patch(Rectangle((X[0], Y[0]), mx, my, fill=False, lw=border_lw, ec='0.5'))

    ax.set_xlim(-gap, x_starts[Lx])
    ax.set_ylim(-gap, y_starts[Ly])
    ax.set_aspect('equal')
    ticks_x = np.arange(0, Lx, tick_every)
    ticks_y = np.arange(0, Ly, tick_every)
    ax.set_xticks(x_starts[ticks_x] + 0.5 * (Nx - ticks_x))
    ax.set_xticklabels([f'${t}$' for t in ticks_x])
    ax.set_yticks(y_starts[ticks_y] + 0.5 * (Ny - ticks_y))
    ax.set_yticklabels([f'${t}$' for t in ticks_y])
    ax.tick_params(direction='out', top=False, right=False)
    ax.set_xlabel(r'$\ell_x$ (block), $n_x$ (cell)')
    ax.set_ylabel(r'$\ell_y$ (block), $n_y$ (cell)')
    for spine in ax.spines.values():
        spine.set_visible(False)
    return mesh


def plot_info_lattice_1d(ax, i_chain, norm, cmap, cone=None, cone_color='k'):
    """
    Triangle plot of a 1D information lattice, drawn as a continuous surface: the local information i_chain[l, n] of
    the block of sites n .. n + l sits at the point (x, y) = (n + l/2, l), and the triangles between neighbouring
    points are colored with Gouraud shading of log10 i, so that the colors follow a logarithmic norm. Triangles with a
    corner below norm.vmin (zero or negligible information) are left blank.

    Input:
    ax -> matplotlib axes
    i_chain -> np.ndarray (L, L): i_chain[l, n] (entries with n >= L - l are ignored)
    norm -> matplotlib.colors.LogNorm
    cmap -> colormap
    cone -> (left_end, right_end) or None: draws the boundary (dashed) of the blocks that start at a site <= left_end
            and end at a site >= right_end

    Output:
    mappable -> ScalarMappable with norm and cmap (for the colorbar)
    """
    L = i_chain.shape[0]
    l, n = np.array([(l, n) for l in range(L) for n in range(L - l)]).T
    log_vmin, log_vmax = np.log10(norm.vmin), np.log10(norm.vmax)
    values = np.log10(np.clip(i_chain[l, n], 10 ** (log_vmin - 3), None))
    triangulation = mtri.Triangulation(n + l / 2, l.astype(float))
    triangulation.set_mask(np.any(values[triangulation.triangles] < log_vmin, axis=1))
    ax.tripcolor(triangulation, np.clip(values, log_vmin, log_vmax), shading='gouraud', cmap=cmap,
                 norm=mcolors.Normalize(log_vmin, log_vmax), rasterized=True)
    if cone is not None:
        xc = np.linspace(0, L - 1, 200)
        ax.plot(xc, np.maximum(2 * (xc - cone[0]), 2 * (cone[1] - xc)), color=cone_color, lw=0.7, ls='--')
    ax.set_xlim(0, L - 1)
    ax.set_ylim(0, L - 1)
    return cm.ScalarMappable(norm=norm, cmap=cmap)

"""
Supplementary figures: the complete nested 2D information lattice i^(lx ly)_(nx ny) of each junction (and of the uniform
phases for comparison), one figure per system (data: base-code/04_junctions.py and base-code/02_infolattice-uniform.py).

How to read it (Figs. 3-5 of arXiv:2512.20793):
    - The lattice is a grid of blocks. Block (lx, ly) collects all rectangles with (lx+1) x (ly+1) sites.
    - Inside a block, the cell (nx, ny) is the local information of the rectangle whose bottom-left corner is the site
      (nx, ny). A block is therefore a real-space map of where the information of that scale sits; it has
      (Nx - lx) x (Ny - ly) cells, so blocks shrink as the scale grows.
    - Bottom row: four blocks enlarged (marked A-D on the lattice).
    - Dashed box: blocks with l_y >= l_min, whose information is mapped back to real space in Fig. 3(c).
    - Dotted line (junctions): rectangles to its right are wider than one Chern domain (lx + 1 > Nx / 2).

The PDFs are rasterized at high resolution, so the lattice can be zoomed in.
"""

#%% Modules setup

# Math
import numpy as np

# Plotting
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle

# Modules
from modules.functions import *
from modules.plotting import (set_style, plot_info_lattice, block_starts, info_norm, info_colormap, panel_label,
                              fontsize_inset)


#%% Loading data
data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
fig_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figures')
file_list = ['04_junctions.h5', '02_infolattice-uniform.h5']
data_dict = load_my_data(file_list, data_dir)
junctions, uniform = data_dict[file_list[0]], data_dict[file_list[1]]

systems = []
for w in junctions['Parameters']['width_list']:
    title = (r'Abrupt junction $C=+1\,|\,C=-1$' if w == 0 else
             rf'Smooth junction $C=+1\,|\,C=-1$, $w={w:g}$') + rf', $N_x \times N_y = 40 \times 24$'
    systems.append((title, junctions['Simulation'][f'width={w}']['i_local'], True, f'junction-w{w:g}'))
for M, C in [(-1., '+1'), (3., '0')]:
    title = rf'Uniform phase, $M={M:g}$, $C={C}$, $N_x \times N_y = 30 \times 30$'
    systems.append((title, uniform['Simulation'][f'M={M}']['i_local'], False, f'uniform-C{C}'))


#%% Figures
set_style()
norm, cmap = info_norm(1., linthresh=1e-4), info_colormap()
gap = 2
l_min = 6
zoom_blocks = [(0, 0), (2, 2), (0, 10), (10, 0)]
zoom_names = ['A', 'B', 'C', 'D']
zoom_colors = ['#1b9e77', '#d95f02', '#7570b3', '#e7298a']
zoom_text = {(0, 0): 'single sites', (2, 2): r'$3\times 3$ squares', (0, 10): r'vertical $1\times 11$ bars',
             (10, 0): r'horizontal $11\times 1$ bars'}

for title, i_local, is_junction, name in systems:
    Nx, Ny = i_local.shape[:2]
    x_starts, y_starts = block_starts(Nx, Ny, gap)

    fig = plt.figure(figsize=(10.5, 7.6))
    gs = GridSpec(2, 4, figure=fig, height_ratios=[2.3, 1], hspace=0.28, wspace=0.3, left=0.06, right=0.9,
                  top=0.94, bottom=0.07)

    # Full nested lattice
    ax = fig.add_subplot(gs[0, :])
    mesh = plot_info_lattice(ax, i_local, norm, cmap, gap=gap, border_lw=0.25, tick_every=5)
    ax.set_title(title, fontsize=11, pad=6)
    ax.add_patch(Rectangle((-gap / 2, y_starts[l_min] - gap / 2), x_starts[Nx], y_starts[Ny] - y_starts[l_min],
                           fill=False, ls='--', lw=0.9, ec='k'))
    ax.text(x_starts[Nx] - gap, y_starts[Ny] - gap, rf'dashed: $\ell_y \geq {l_min}$ (Fig. 3(c))',
            ha='right', va='top', fontsize=fontsize_inset, bbox=dict(facecolor='white', edgecolor='none', pad=1))
    if is_junction:
        x_line = x_starts[Nx // 2] - gap / 2
        ax.plot([x_line, x_line], [-gap, y_starts[Ny]], ls=':', lw=1, color='k')
        ax.text(x_line + gap, y_starts[l_min] - 2 * gap, r'$\ell_x + 1 > N_x/2$: wider than one Chern domain',
                ha='left', va='top', fontsize=fontsize_inset, bbox=dict(facecolor='white', edgecolor='none', pad=1))
    for (lx, ly), label, color in zip(zoom_blocks, zoom_names, zoom_colors):
        ax.add_patch(Rectangle((x_starts[lx] - 0.5, y_starts[ly] - 0.5), Nx - lx + 1, Ny - ly + 1, fill=False,
                               lw=1.4, ec=color, zorder=5))
        ax.text(x_starts[lx] + (Nx - lx) / 2, y_starts[ly] + (Ny - ly) / 2, label, ha='center', va='center',
                color=color, fontsize=9, fontweight='bold', zorder=6,
                bbox=dict(facecolor='white', edgecolor='none', pad=0.5, alpha=0.8))
    panel_label(ax, '(a)', x=-0.04, y=1.03)

    cax = fig.add_axes([0.915, 0.45, 0.01, 0.42])
    cbar = fig.colorbar(mesh, cax=cax, extend='max')
    cbar.set_ticks([-1e-2, -1e-4, 0, 1e-4, 1e-2, 1])
    cbar.set_ticklabels(['$-10^{-2}$', '$-10^{-4}$', '$0$', '$10^{-4}$', '$10^{-2}$', '$1$'])
    cbar.ax.tick_params(labelsize=fontsize_inset)
    cbar.set_label(r'$i^{(\ell_x\,\ell_y)}_{(n_x\,n_y)}$ (bits)')

    # Enlarged blocks
    for k, ((lx, ly), label, color) in enumerate(zip(zoom_blocks, zoom_names, zoom_colors)):
        axz = fig.add_subplot(gs[1, k])
        mx, my = Nx - lx, Ny - ly
        axz.pcolormesh(np.arange(mx + 1) - 0.5, np.arange(my + 1) - 0.5, i_local[lx, ly, :mx, :my].T, cmap=cmap,
                       norm=norm, rasterized=True)
        axz.set_aspect('equal')
        axz.set_xlim(-0.5, mx - 0.5)
        axz.set_ylim(-0.5, my - 0.5)
        axz.set_xticks([0, mx - 1])
        axz.set_yticks([0, my - 1])
        axz.set_xlabel('$n_x$', labelpad=-7)
        axz.set_ylabel('$n_y$', labelpad=-9)
        for spine in axz.spines.values():
            spine.set(color=color, linewidth=1.4)
        axz.set_title(rf'{label}: $(\ell_x, \ell_y) = ({lx}, {ly})$, ' + zoom_text[(lx, ly)], fontsize=8, pad=3,
                      color=color)
        panel_label(axz, f'({"bcde"[k]})', x=-0.2, y=1.12)

    fig.savefig(os.path.join(fig_dir, f'figS2-infolattice-full-{name}.pdf'), dpi=600)
    plt.close(fig)
    print(f'{name} done')

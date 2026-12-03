"""
Figure 3: junctions between C = +1 and C = -1 QWZ insulators (data: base-code/04_junctions.py).

One row per junction (abrupt, and two smooth tanh profiles of increasing width):
    (a) local Chern marker on the Nx x Ny sample. Inset: mass profile M(x). Dashed boxes: strips used in the last
        column (left edge: C = +1, right edge: C = -1, and junction).
    (b) information per multiscale I(l_x, l_y) of the full 2D information lattice of the same sample (the full
        lattice is in figS2-infolattice-full-*). Dotted: l_x = Nx / 2, the width of one domain.
    (c) average quasi-1D local information along the strips, on a sample of height Ny_strip (no corners in the
        strips). Lines: alpha / l^2 (one chiral mode, c = 1) and 2 alpha / l^2 (two co-propagating chiral modes at
        the junction, c = 2), alpha = 1 / (6 ln 2). Inset: compensated l^2 i^l / alpha, with the bulk-only
        reference strip (gray) and, for the smooth junctions, the abrupt junction (dotted).
"""

#%% Modules setup

# Math
import numpy as np

# Plotting
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

# Modules
from modules.functions import *
from modules.plotting import (set_style, plot_marker_image, marker_colormap, marker_norm, plot_info_per_multiscale,
                              info_norm, info_colormap, panel_label, fontsize_inset, color_C_plus, color_C_minus,
                              color_junction, color_bulk)


#%% Loading data
data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
fig_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figures')
file_list = ['04_junctions.h5']
data_dict = load_my_data(file_list, data_dir)[file_list[0]]

params = data_dict['Parameters']
Nx, Ny, x0, M0 = params['Nx'], params['Ny'], params['x0'], params['M0']
width_list = params['width_list']
Ny_strip_list = params['Ny_strip_list']
strips = {name: params[f'strip_{name}'] for name in ['left', 'right', 'junction']}
x, y = data_dict['Simulation']['x'], data_dict['Simulation']['y']
sim = {w: data_dict['Simulation'][f'width={w}'] for w in width_list}
reference = data_dict['Simulation']['reference']
alpha = 1 / (6 * np.log(2))

Ny_strip = max(Ny_strip_list)                                 # Sample used for the strips in column (c)

for w in width_list:
    print(f'width = {w}: total information {np.sum(sim[w]["i_local"]):.8f} (2 Nx Ny = {2 * Nx * Ny})')

assert np.all(x == np.arange(Nx * Ny) % Nx) and np.all(y == np.arange(Nx * Ny) // Nx)

#%% Figure
set_style()
cmap_marker, norm_marker = marker_colormap(), marker_norm()
norm_info, cmap_info = info_norm(1., linthresh=1e-4), info_colormap()
strip_colors = {'left': color_C_plus, 'right': color_C_minus, 'junction': color_junction}
strip_labels = {'left': r'edge, $C=+1$', 'right': r'edge, $C=-1$', 'junction': 'junction'}
row_titles = {0.: 'abrupt junction', 3.: r'smooth, $w = 3$', 6.: r'smoother, $w = 6$'}
column_titles = ['local Chern marker', 'information per multiscale', 'information along the strips']

top, bottom = 0.95, 0.1
fig = plt.figure(figsize=(7.2, 5.6))
gs = GridSpec(4, 3, figure=fig, width_ratios=[1.12, 1.12, 1], height_ratios=[1, 1, 1, 0.05], wspace=0.3,
              hspace=0.42, left=0.075, right=0.985, top=top, bottom=bottom)
ell = np.arange(1, 200)

for row, w in enumerate(width_list):
    data = sim[w]
    letter = 'abcdefghi'[3 * row: 3 * row + 3]

    # (a) Local Chern marker, with the strips and the mass profile
    ax = fig.add_subplot(gs[row, 0])
    sc = plot_marker_image(ax, data['marker'], Nx, Ny, cmap=cmap_marker, norm=norm_marker)
    for name, (x_start, W) in strips.items():
        # White underlay so that the dashed box is visible on top of sites of the same color
        for ls, lw, ec in [('-', 1.6, 'w'), ('--', 0.9, strip_colors[name])]:
            ax.add_patch(Rectangle((x_start - 0.5, Ny // 4 - 0.5), W, Ny // 2, fill=False, ls=ls, lw=lw, ec=ec,
                                   zorder=3))
    ax.set_xlim(-0.5, Nx - 0.5)
    ax.set_ylim(-0.5, Ny - 0.5)
    ax.set_xticks([0, Nx - 1])
    ax.set_yticks([0, Ny - 1])
    ax.set_xlabel('$x$', labelpad=-7)
    ax.set_ylabel(row_titles[w] + '\n\n$y$', labelpad=-8)
    panel_label(ax, f'({letter[0]})', x=-0.17, y=1.14)
    if row == 0:
        ax.set_title(column_titles[0], fontsize=9, pad=5)

    # Inset: mass profile, in the C = +1 bulk above the strips (where the marker is uniform)
    ax_M = ax.inset_axes([1.5, Ny // 4 + Ny // 2 + 0.5, 11.5, 4.2], transform=ax.transData)
    ax_M.axhline(0, color='0.7', lw=0.4)
    ax_M.plot(np.arange(Nx), data['mass'], color='k', lw=0.8)
    ax_M.set_xlim(-1, Nx)
    ax_M.set_ylim(-1.6, 1.6)
    ax_M.set_xticks([])
    ax_M.set_yticks([])
    ax_M.text(0.04, 0.92, '$M(x)$', transform=ax_M.transAxes, ha='left', va='top', fontsize=fontsize_inset - 2)
    for spine in ax_M.spines.values():
        spine.set_linewidth(0.4)

    # (b) Information per multiscale of the full information lattice
    ax = fig.add_subplot(gs[row, 1])
    im = plot_info_per_multiscale(ax, np.sum(data['i_local'], axis=(2, 3)), norm_info, cmap_info)
    ax.axvline(Nx / 2 - 0.5, color='0.4', lw=0.6, ls=':')
    ax.set_xticks([0, 10, 20, 30])
    ax.set_yticks([0, 10, 20])
    ax.set_xlabel(r'$\ell_x$', labelpad=0)
    ax.set_ylabel(r'$\ell_y$', labelpad=0)
    panel_label(ax, f'({letter[1]})', x=-0.17, y=1.14)
    if row == 0:
        ax.set_title(column_titles[1], fontsize=9, pad=5)

    # (c) Decay of the information along the strips
    ax = fig.add_subplot(gs[row, 2])
    ax.loglog(ell, alpha / ell ** 2, ls='--', color='0.4', lw=0.7)
    ax.loglog(ell, 2 * alpha / ell ** 2, ls='-.', color='0.4', lw=0.7)
    for name in ['left', 'right', 'junction']:
        i_strip = data[f'i_{name}_Ny={Ny_strip}']
        l = np.arange(len(i_strip))
        ls = (0, (2, 1.5)) if name == 'right' else '-'
        ax.loglog(l[1:], i_strip[1:], color=strip_colors[name], lw=1, ls=ls)
    ax.set_xlim(1, Ny_strip // 2)
    ax.set_ylim(1e-4, 50)
    ax.set_yticks([1e-4, 1e-2, 1])
    ax.set_xlabel(r'$\ell_y$', labelpad=0)
    ax.set_ylabel(r'$\bar{i}^{\ell_y}$', labelpad=0)
    panel_label(ax, f'({letter[2]})', x=-0.25, y=1.12)
    if row == 0:
        ax.set_title(column_titles[2], fontsize=9, pad=5)

    # Inset: compensated decay
    ax_in = ax.inset_axes([0.5, 0.55, 0.47, 0.42])
    ax_in.axhline(1, color='0.4', lw=0.6, ls='--')
    ax_in.axhline(2, color='0.4', lw=0.6, ls='-.')
    i_bulk = reference[f'i_bulk_Ny={Ny_strip}']
    l = np.arange(len(i_bulk))
    ax_in.plot(l[1:], (l ** 2 * i_bulk / alpha)[1:], color=color_bulk, lw=0.8)
    if w != 0.:
        i_abrupt = sim[0.][f'i_junction_Ny={Ny_strip}']
        ax_in.plot(l[1:], (l ** 2 * i_abrupt / alpha)[1:], color='k', lw=0.8, ls=':')
    for name in ['left', 'junction']:
        i_strip = data[f'i_{name}_Ny={Ny_strip}']
        ax_in.plot(l[1:], (l ** 2 * i_strip / alpha)[1:], color=strip_colors[name], lw=0.9)
    ax_in.set_xscale('log')
    ax_in.set_xlim(1, Ny_strip // 2)
    ax_in.set_ylim(0, 4)
    ax_in.set_yticks([0, 2, 4])
    ax_in.set_xticks([1, 10])
    ax_in.set_xticklabels(['$1$', '$10$'])
    ax_in.minorticks_off()
    ax_in.tick_params(labelsize=fontsize_inset - 2, pad=1, length=2)
    ax_in.set_ylabel(r'$\ell_y^2\, \bar{i}^{\ell_y}/\alpha$', fontsize=fontsize_inset - 2, labelpad=0)

# Colorbars
cax = fig.add_subplot(gs[3, 0])
cbar = fig.colorbar(sc, cax=cax, orientation='horizontal', ticks=[-1, 0, 1], extend='both')
cbar.ax.tick_params(labelsize=fontsize_inset, pad=1, length=2)
cbar.set_label(r'$C(\mathbf{r})$', fontsize=fontsize_inset, labelpad=1)

cax = fig.add_subplot(gs[3, 1])
cbar = fig.colorbar(im, cax=cax, orientation='horizontal', extend='max')
cbar.set_ticks([-1e-2, -1e-4, 0, 1e-4, 1e-2, 1])
cbar.set_ticklabels(['$-10^{-2}$', '', '$0$', '', '$10^{-2}$', '$1$'])
cbar.ax.tick_params(labelsize=fontsize_inset, pad=1, length=2)
cbar.set_label(r'$I(\ell_x, \ell_y)$', fontsize=fontsize_inset, labelpad=1)

# Legend of the strips
ax_leg = fig.add_subplot(gs[3, 2])
ax_leg.axis('off')
handles = [Line2D([], [], color=strip_colors['left'], lw=1, label=strip_labels['left']),
           Line2D([], [], color=strip_colors['right'], lw=1, ls=(0, (2, 1.5)), label=strip_labels['right']),
           Line2D([], [], color=strip_colors['junction'], lw=1, label=strip_labels['junction']),
           Line2D([], [], color='k', lw=0.8, ls=':', label='abrupt junction'),
           Line2D([], [], color=color_bulk, lw=0.8, label='bulk only'),
           Line2D([], [], color='0.4', lw=0.7, ls='--', label=r'$\alpha/\ell_y^2$'),
           Line2D([], [], color='0.4', lw=0.7, ls='-.', label=r'$2\alpha/\ell_y^2$')]
ax_leg.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 2.2), ncol=2, fontsize=fontsize_inset - 1,
              handlelength=1.6, columnspacing=0.8, labelspacing=0.15, borderaxespad=0)

fig.savefig(os.path.join(fig_dir, 'fig3-junctions.pdf'))
plt.show()

"""
Figure 13: toy model of the two chiral loops joined at a node with transmission T (data:
base-code/13_loop-network-toy.py).

(a) How the information that a segment A (4 sites, before the node) shares with the two outgoing edges is split
    between them: I(A:B_R) / [I(A:B_L) + I(A:B_R)], with B_L (same loop) and B_R (other loop) of 4 sites after the
    node. A and B sit at the same distance (gap) from the node, gap = 0, 4, 8, 12, 16 (dark to light). Dashed:
    long loops (L = 2000, open-network limit), on the diagonal T. Solid: loops of the 40 x 24 sample (L = 84).
(b) Information per horizontal scale I(l_x) (as in Fig. 12(a)) for T = 0, 0.5, 1 (dark to light): the toy placed on
    the edges of the 40 x 24 sample (solid) and the QWZ junction with the staggered-mass mixer of
    base-code/12_junction-transmission-info.py (dashed).
(c) Information between the domains, I_cross = sum_{l_x >= 22} I(l_x) (minus its T = 0 value for QWZ, which has a
    small bulk tail), normalized to its value at T = 1, vs T: toy (line) and QWZ mixer (symbols, T = kwant T_net).
    Unnormalized, toy / QWZ = 1.92-1.93 for every T (the toy carries two chiral fermions per loop, QWZ one).
(d)-(f) Mutual information between the segment A of the top-left edge (box; x = 13..18, y = 23) and each edge site,
        toy on the 40 x 24 sample, node at the bottom end of the junction, T = 0, 0.5, 1. Log color scale, saturated
        below 3e-4 and above 3e-2 (the sites next to A, up to 0.93). White: exactly zero; gray: no mode (the toy has
        nothing in the bulk).
"""

#%% Modules setup

# Math
import numpy as np

# Plotting
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

# Modules
from modules.functions import *
from modules.plotting import set_style, panel_label, fontsize_inset


#%% Loading data
data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
fig_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figures')
file_list = ['13_loop-network-toy.h5', '12_junction-transmission-info.h5']
data_dict = load_my_data(file_list, data_dir)
toy, qwz = data_dict[file_list[0]], data_dict[file_list[1]]

params = toy['Parameters']
T_list, T_list_B, segments, Nx, Ny = (params['T_list'], params['T_list_B'], params['segments'], params['Nx'],
                                      params['Ny'])
part_A, part_B = toy['Simulation']['part_A'], toy['Simulation']['part_B']
mixer = qwz['Simulation']['mixer']
T_mixer = np.mean(mixer['T_net'], axis=-1)
gap_family = [j for j, (ell, gap_A, gap_B) in enumerate(segments) if ell == 4 and gap_A == gap_B]
T_shown = [0., 0.5, 1.]
l_cross = 22


#%% Figure
set_style()
families = {'84': plt.get_cmap('Greens'), '2000': plt.get_cmap('Purples'), 'qwz': plt.get_cmap('Greys')}
cmap_info = plt.get_cmap('magma_r')
norm_info = LogNorm(vmin=3e-4, vmax=3e-2)
cmap_background = ListedColormap(['0.88', 'white'])           # no mode (bulk), mode with zero mutual information

fig_w, fig_h = 7.2, 4.2
fig = plt.figure(figsize=(fig_w, fig_h))


def add_axes(x, y, w, h):
    """ Axes with top-left corner at (x, y) inches from the top-left corner of the figure, size w x h inches."""
    return fig.add_axes([x / fig_w, 1 - (y + h) / fig_h, w / fig_w, h / fig_h])


# (a) Split of the information at the node
w_top, h_top, gap_top = 1.82, 1.95, 0.58
ax = add_axes(0.55, 0.22, w_top, h_top)
ax.plot([0, 1], [0, 1], color='0.7', lw=0.6, ls=':')
shades = np.linspace(0.95, 0.4, len(gap_family))
for L, ls in [(2000, '--'), (84, '-')]:
    data = part_A[f'L={L}']
    for j, shade in zip(gap_family, shades):
        ratio = data['I_right'][j] / np.maximum(data['I_right'][j] + data['I_left'][j], 1e-300)
        ax.plot(T_list, ratio, color=families[str(L)](shade), ls=ls, lw=1)
handles = [Line2D([], [], color=families['84'](0.75), lw=1.2, label='$L=84$ (sample)'),
           Line2D([], [], color=families['2000'](0.75), lw=1.2, ls='--', label='$L=2000$')]
ax.legend(handles=handles, loc='upper left', fontsize=fontsize_inset - 1, handlelength=1.8, labelspacing=0.2,
          title='gap $=0\\to16$\n(dark to light)', title_fontsize=fontsize_inset - 1.5, alignment='left',
          bbox_to_anchor=(0, 0.9), borderaxespad=0.2)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_xlabel('$T$', labelpad=0)
ax.set_xticks([0, 0.5, 1])
ax.set_yticks([0, 0.5, 1])
ax.set_ylabel(r'$I(A{:}B_R)\,/\,[I(A{:}B_L)+I(A{:}B_R)]$', labelpad=1, fontsize=fontsize_inset + 1)
ax.set_title('split at the node', fontsize=10, pad=3)
panel_label(ax, '(a)', x=0.03, y=0.97)

# (b) Information per horizontal scale, toy vs QWZ
ax = add_axes(0.55 + w_top + gap_top, 0.22, w_top, h_top)
l = np.arange(Nx)
shades = np.linspace(0.95, 0.45, len(T_shown))
for T, shade in zip(T_shown, shades):
    k_toy = np.argmin(np.abs(T_list_B - T))
    k_qwz = np.argmin(np.abs(T_mixer - T))
    ax.semilogy(l, np.sum(part_B['i_x'][k_toy], axis=-1), color=families['84'](shade), lw=1)
    ax.semilogy(l, np.sum(mixer['i_x'][k_qwz], axis=-1), color=families['qwz'](shade), lw=1, ls='--')
handles = [Line2D([], [], color=families['84'](0.75), lw=1.2, label='toy'),
           Line2D([], [], color=families['qwz'](0.75), lw=1.2, ls='--', label='QWZ (mixer)')]
ax.legend(handles=handles, loc='upper right', fontsize=fontsize_inset - 1, handlelength=1.8, labelspacing=0.2,
          title='$T=0, 0.5, 1$\n(dark to light)', title_fontsize=fontsize_inset - 1.5, alignment='left',
          borderaxespad=0.2)
ax.set_xlim(0, Nx - 1)
ax.set_ylim(1e-4, 2e3)
ax.set_xlabel(r'$\ell_x$', labelpad=0)
ax.set_ylabel(r'$I(\ell_x)$ (bits)', labelpad=1)
ax.set_title('per horizontal scale', fontsize=10, pad=3)
panel_label(ax, '(b)', x=0.03, y=0.12)

# (c) Information between the domains vs T, toy and QWZ, normalized to T = 1
ax = add_axes(0.55 + 2 * (w_top + gap_top), 0.22, w_top, h_top)
I_cross_toy = np.sum(part_B['i_x'][:, l_cross:], axis=(1, 2))
I_cross_qwz = np.sum(mixer['i_x'][:, l_cross:], axis=(1, 2))
I_cross_qwz = I_cross_qwz - I_cross_qwz[0]
ax.plot([0, 1], [0, 1], color='0.7', lw=0.6, ls=':')
ax.plot(T_list_B, I_cross_toy / I_cross_toy[-1], color=families['84'](0.75), lw=1.2, label='toy')
ax.plot(T_mixer, I_cross_qwz / I_cross_qwz[-1], color='k', marker='o', ms=2.8, lw=0, label='QWZ (mixer)')
ax.legend(loc='upper left', fontsize=fontsize_inset - 1, handlelength=1.4, labelspacing=0.2, borderaxespad=0.2,
          bbox_to_anchor=(0, 0.9))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_xlabel('$T$', labelpad=0)
ax.set_xticks([0, 0.5, 1])
ax.set_yticks([0, 0.5, 1])
ax.set_ylabel(r'$I_{\rm cross}(T)\,/\,I_{\rm cross}(1)$', labelpad=1)
ax.set_title(rf'between domains, $\ell_x\geq{l_cross}$', fontsize=10, pad=3)
panel_label(ax, '(c)', x=0.03, y=0.97)

# (c)-(e) Mutual information between the top-left segment A and each site
modes = np.zeros(Nx * Ny, dtype=bool)
modes[part_B['mode_sites']] = True
A_sites = part_B['A']
w_map, gap_map = 1.8, 0.3
for col, T in enumerate(T_shown):
    k = np.argmin(np.abs(T_list_B - T))
    info = part_B['I_map'][k].copy()
    zero = modes & (np.abs(info) < 1e-12)
    info[~modes | zero] = np.nan
    info[A_sites] = np.nan
    ax = add_axes(0.55 + col * (w_map + gap_map), 2.92, w_map, w_map * Ny / Nx)
    extent = (-0.5, Nx - 0.5, -0.5, Ny - 0.5)
    ax.imshow(zero.reshape(Ny, Nx).astype(float), origin='lower', cmap=cmap_background, vmin=0, vmax=1,
              extent=extent, interpolation='nearest')
    im = ax.imshow(np.ma.masked_invalid(info.reshape(Ny, Nx)), origin='lower', cmap=cmap_info, norm=norm_info,
                   extent=extent, interpolation='nearest')
    xA, yA = A_sites % Nx, A_sites // Nx
    ax.add_patch(Rectangle((xA.min() - 0.5, yA.min() - 0.5), xA.max() - xA.min() + 1, 1, fill=False, lw=0.8,
                           ec=families['84'](0.8)))
    ax.set_title(f'$T={T:g}$', fontsize=fontsize_inset + 1, pad=2)
    ax.set_xticks([0, Nx - 1])
    ax.set_yticks([0, Ny - 1])
    ax.set_xlabel('$x$', labelpad=-7)
    if col == 0:
        ax.set_ylabel('$y$', labelpad=-8)
    panel_label(ax, f'({"def"[col]})', x=0.06, y=0.88, bbox=dict(facecolor='white', edgecolor='none', pad=0.5))
cax = add_axes(0.55 + 3 * w_map + 2 * gap_map + 0.12, 2.92, 0.08, w_map * Ny / Nx)
cbar = fig.colorbar(im, cax=cax, extend='both')
cbar.ax.tick_params(labelsize=fontsize_inset - 1, pad=1, length=2)
cbar.ax.set_title(r'$I(A{:}j)$', fontsize=fontsize_inset, pad=4)

fig.savefig(os.path.join(fig_dir, 'fig13-loop-network-toy.pdf'))
plt.show()

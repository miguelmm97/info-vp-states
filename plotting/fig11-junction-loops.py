"""
Figure 11: the edge states of the junction sample as two chiral loops, and their hybridization with disorder
(40 x 24, M0 = 1; data: base-code/11_junction-loops-spectra.py).

(a), (b) In-gap spectrum vs disorder strength (one disorder pattern scaled by W), abrupt and w = 6 junctions. Color:
         fraction of the outer-edge weight on the C = +1 (left, blue) vs the C = -1 (right, red) domain; gray: states
         with little weight on the outer edges (junction or disorder states). Clean: every level is doubly degenerate,
         one state per loop. With disorder the pairs split and their states are shared by both domains.
(c) Transmission between the loops, T_net (kwant: C = +1 lead | sample | C = -1 lead, same disordered sample), vs W.
    One curve per energy E = -0.1, -0.05, 0, 0.05, 0.1 (dark to light); gray solid: abrupt, orange dashed: w = 6.
(d)-(o) |psi|^2 (summed over the two orbitals) of the two states just below E = 0, i.e. the two members of the pair
        at E = -0.035 in the clean sample, for W = 0, 1, 3. (d)-(i): abrupt junction, (j)-(o): w = 6. All maps share
        the same linear color scale (saturated above 0.03: only the disorder hot spot near (36, 16) at W = 3).
        Titles: energy, and how the outer-edge weight of the state is split between the left and right domains.
"""

#%% Modules setup

# Math
import numpy as np

# Plotting
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D

# Modules
from modules.functions import *
from modules.plotting import set_style, panel_label, fontsize_inset, color_blue, color_red


#%% Loading data
data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
fig_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figures')
file_list = ['11_junction-loops-spectra.h5']
data_dict = load_my_data(file_list, data_dir)
data = data_dict[file_list[0]]

params = data['Parameters']
width_list, W_flow, W_maps = params['width_list'], params['W_flow'], params['W_maps']
energies_kwant = params['energies_kwant']
Nx, Ny, x0 = params['Nx'], params['Ny'], params['x0']
flow = {w: data['Simulation'][f'width={w}']['flow'] for w in width_list}
maps = {w: data['Simulation'][f'width={w}']['maps'] for w in width_list}
E_max = 0.45
psi2_max = 0.03


#%% Figure
set_style()
cmap_domains = LinearSegmentedColormap.from_list('domains', [color_red, '#9b4dca', color_blue])
cmap_psi = plt.get_cmap('magma_r')
norm_psi = Normalize(vmin=0, vmax=psi2_max)
titles = {0.: 'abrupt junction', 6.: r'smooth junction, $w=6$'}
colors_width = {0.: 'k', 6.: '#f08c00'}
families = {0.: plt.get_cmap('Greys'), 6.: plt.get_cmap('Oranges')}
linestyles = {0.: '-', 6.: '--'}
labels_width = {0.: 'abrupt', 6.: r'$w=6$'}

# Layout in inches (from the top-left corner), converted to figure fractions
fig_w, fig_h = 7.2, 9.0
left, right, gap_top, gap_maps = 0.5, 0.1, 0.42, 0.3
w_top = (fig_w - left - right - 2 * gap_top) / 3
h_top = 1.65
w_map = 1.75
h_map = w_map * Ny / Nx
fig = plt.figure(figsize=(fig_w, fig_h))


def add_axes(x, y, w, h):
    """ Axes with top-left corner at (x, y) inches from the top-left corner of the figure, size w x h inches."""
    return fig.add_axes([x / fig_w, 1 - (y + h) / fig_h, w / fig_w, h / fig_h])


y_top = 0.22
y_cbar_domains = y_top + h_top + 0.5
h_block = 2 * h_map + 0.38
y_blocks = [y_cbar_domains + 0.75, y_cbar_domains + 0.75 + h_block + 0.62]

# (a), (b) Spectral flow
for i, w in enumerate(width_list):
    ax = add_axes(left + i * (w_top + gap_top), y_top, w_top, h_top)
    E, wl, wr = flow[w]['energy'], flow[w]['w_left'], flow[w]['w_right']
    W_grid = np.repeat(W_flow[:, None], E.shape[1], axis=1)
    window = np.abs(E) < E_max
    edge = window & (wl + wr > 0.3)
    other = window & ~edge
    ax.scatter(W_grid[other], E[other], color='0.8', s=0.6, lw=0, rasterized=True)
    sc = ax.scatter(W_grid[edge], E[edge], c=(wl / np.maximum(wl + wr, 1e-12))[edge], cmap=cmap_domains, vmin=0,
                    vmax=1, s=1.6, lw=0, rasterized=True)
    ax.axhline(0, color='0.5', lw=0.5, ls=':')
    ax.set_xlim(0, W_flow[-1])
    ax.set_ylim(-E_max, E_max)
    ax.set_xlabel('$W$', labelpad=0)
    if i == 0:
        ax.set_ylabel('$E$', labelpad=0)
    else:
        ax.set_yticklabels([])
    ax.set_title(titles[w], fontsize=10, pad=3, color=colors_width[w])
    panel_label(ax, f'({"ab"[i]})', x=0.03, y=0.97, bbox=dict(facecolor='white', edgecolor='none', pad=0.5))
cax = add_axes(left + w_top + 0.5 * gap_top - 0.9, y_cbar_domains, 1.8, 0.08)
cbar = fig.colorbar(sc, cax=cax, orientation='horizontal', ticks=[0, 0.5, 1])
cbar.ax.set_xticklabels(['$C=-1$', 'both', '$C=+1$'])
cbar.ax.tick_params(labelsize=fontsize_inset - 1, pad=1, length=2)
cbar.ax.set_title('outer-edge weight on', fontsize=fontsize_inset - 1, pad=2)

# (c) Transmission between the loops: one curve per energy, one family per junction
ax = add_axes(left + 2 * (w_top + gap_top), y_top, w_top, h_top)
shades = np.linspace(0.95, 0.4, len(energies_kwant))
for w in width_list:
    for k, shade in enumerate(shades):
        ax.plot(W_flow, flow[w]['T_net'][:, k], color=families[w](shade), ls=linestyles[w], lw=1)
ax.set_xlim(0, W_flow[-1])
ax.set_ylim(0, 1)
ax.set_xlabel('$W$', labelpad=0)
ax.set_ylabel('$T$', labelpad=1)
handles = [Line2D([], [], color=families[w](0.75), ls=linestyles[w], lw=1.2, label=labels_width[w])
           for w in width_list]
ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(0, 0.9), fontsize=fontsize_inset - 1, handlelength=1.8, labelspacing=0.2,
          borderaxespad=0.3, title=rf'$E={energies_kwant[0]:g}\to{energies_kwant[-1]:g}$' + '\n(dark to light)',
          title_fontsize=fontsize_inset - 1.5, alignment='left')
ax.set_title('loop-to-loop transmission', fontsize=10, pad=3)
panel_label(ax, '(c)', x=0.03, y=0.97)

# (d)-(o) Maps of the two states just below E = 0, same color scale for all
letters = iter('defghijklmno')
for block, w in enumerate(width_list):
    for row in range(2):
        for col, W in enumerate(W_maps):
            states = maps[w][f'W={W:g}']
            n = np.where(states['energy'] < 0)[0][-2:][::-1][row]
            ax = add_axes(left + col * (w_map + gap_maps), y_blocks[block] + row * (h_map + 0.38), w_map, h_map)
            im = ax.imshow(states['psi2'][n].reshape(Ny, Nx), origin='lower', cmap=cmap_psi, norm=norm_psi,
                           extent=(-0.5, Nx - 0.5, -0.5, Ny - 0.5), interpolation='nearest')
            wl, wr = states['w_left'][n], states['w_right'][n]
            ax.set_title(rf'$W={W:g}$, $E={states["energy"][n]:+.3f}$, ' +
                         rf'L/R: {wl / (wl + wr):.2f}/{wr / (wl + wr):.2f}', fontsize=fontsize_inset, pad=2)
            ax.set_xticks([0, Nx - 1])
            ax.set_yticks([0, Ny - 1])
            if row == 1:
                ax.set_xlabel('$x$', labelpad=-7)
            if col == 0:
                ax.set_ylabel('$y$', labelpad=-8)
            if row == 0 and col == 0:
                ax.text(-0.12, 1.22, titles[w], transform=ax.transAxes, fontsize=10, color=colors_width[w],
                        ha='left', va='bottom')
            panel_label(ax, f'({next(letters)})', x=0.03, y=0.95,
                        bbox=dict(facecolor='white', edgecolor='none', pad=0.5))
cax = add_axes(left + 3 * w_map + 2 * gap_maps + 0.2, y_blocks[0] + 0.5 * h_map, 0.08,
               y_blocks[1] + 1.5 * h_map + 0.38 - y_blocks[0] - 0.5 * h_map)
cbar = fig.colorbar(im, cax=cax, orientation='vertical', extend='max', ticks=[0, 0.01, 0.02, 0.03])
cbar.ax.tick_params(labelsize=fontsize_inset - 1, pad=1, length=2)
cbar.ax.set_title(r'$|\psi|^2$', fontsize=fontsize_inset, pad=12)

fig.savefig(os.path.join(fig_dir, 'fig11-junction-loops.pdf'))
plt.show()

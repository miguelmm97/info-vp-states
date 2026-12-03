"""
Figure 16: 1D information lattice of the edge chain (site x of the chain: rows 0, 1, 22, 23 of column x, as in
Fig. 14) for the disordered QWZ junction sample of Fig. 11: 40 x 24, abrupt and w = 6 junctions, one disorder pattern
scaled by W, Fermi level E = 0 (data: base-code/16_junction-edge-chain.py). T is the transmission between the two
edge loops at E = 0 for the same sample (kwant, data/11_junction-loops-spectra.h5).

(a)-(f) Information lattice, abrupt (top) and w = 6 (bottom), W = 0, 1, 3 (the samples of the maps of Fig. 11). The
        local information of the block of columns n .. n + l sits at x = n + l/2, height l, and is interpolated
        smoothly between neighbouring blocks. Dashed: blocks from a column <= 17 to a column >= 22 (crossing the
        junction). White: below 1e-6.
(g) Information per scale I(l) = sum_n i(l, n), abrupt (solid) and w = 6 (dashed), W = 0, 1, 3 (dark to light).
(h) Information in the blocks inside the dashed lines, minus its value at W = 0 (0.007 bits abrupt, 0.033 bits w = 6),
    vs T, for W = 0 ... 3 in steps of 0.1 (dark to light), joined in order of W. Open: the Fermi level lies inside a
    split pair of edge levels. Grey line: the same for the clean abrupt junction with the staggered-mass mixer of
    Fig. 14, where T is set by hand (data/14_edge-chain-infolattice.h5).
"""

#%% Modules setup

# Math
import numpy as np

# Plotting
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D

# Modules
from modules.functions import *
from modules.plotting import set_style, panel_label, fontsize_inset, plot_info_lattice_1d


#%% Loading data
data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
fig_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figures')
file_list = ['16_junction-edge-chain.h5', '11_junction-loops-spectra.h5', '14_edge-chain-infolattice.h5']
data = load_my_data(file_list, data_dir)
chain, spectra, mixer = data[file_list[0]], data[file_list[1]], data[file_list[2]]

params = chain['Parameters']
W_list, Nx, width_list = params['W_list'], params['Nx'], params['width_list']
i_chain = {w: chain['Simulation'][f'width={w}']['i_chain'] for w in width_list}
levels = {w: chain['Simulation'][f'width={w}']['levels'] for w in width_list}

# Transmission at E = 0 for the same samples
W_flow = spectra['Parameters']['W_flow']
energies_kwant = spectra['Parameters']['energies_kwant']
index_W = [int(np.argmin(np.abs(W_flow - W))) for W in W_list]
index_E = int(np.argmin(np.abs(energies_kwant)))
T = {w: spectra['Simulation'][f'width={w}']['flow']['T_net'][index_W, index_E] for w in width_list}

W_shown = [0., 1., 3.]
left_end, right_end = 17, 22


def crossing_information(i):
    """ Information in the blocks from a column <= left_end to a column >= right_end, for each sample (first axis)."""
    return np.array([sum(i[k, l, n] for l in range(Nx) for n in range(Nx - l) if n <= left_end and n + l >= right_end)
                     for k in range(i.shape[0])])


def fermi_inside_pair(levels):
    """ True if the gap at E = 0 is smaller than the mean of its two neighbouring gaps (E_F inside a split pair)."""
    at_fermi = levels[..., 3] - levels[..., 2]
    neighbours = 0.5 * (levels[..., 2] - levels[..., 1] + levels[..., 4] - levels[..., 3])
    return at_fermi < neighbours


#%% Figure
set_style()
families = {0.: plt.get_cmap('Greys'), 6.: plt.get_cmap('Oranges')}
linestyles = {0.: '-', 6.: '--'}
markers = {0.: 'o', 6.: 's'}
labels = {0.: 'abrupt', 6.: '$w=6$'}
cmap_info = plt.get_cmap('magma_r').copy()
cmap_info.set_under('white')
cmap_info.set_bad('white')
norm_info = LogNorm(vmin=1e-6, vmax=1)

fig_w, fig_h = 7.2, 6.85
fig = plt.figure(figsize=(fig_w, fig_h))


def add_axes(x, y, w, h):
    """ Axes with top-left corner at (x, y) inches from the top-left corner of the figure, size w x h inches."""
    return fig.add_axes([x / fig_w, 1 - (y + h) / fig_h, w / fig_w, h / fig_h])


# (a)-(f) Lattices
w_lat, h_lat, gap_lat, left = 1.85, 1.45, 0.22, 0.55
letters = iter('abcdef')
for row, w in enumerate(width_list):
    for col, W in enumerate(W_shown):
        k = int(np.argmin(np.abs(W_list - W)))
        ax = add_axes(left + col * (w_lat + gap_lat), 0.25 + row * (h_lat + 0.55), w_lat, h_lat)
        im = plot_info_lattice_1d(ax, i_chain[w][k], norm_info, cmap_info, cone=(left_end, right_end),
                                  cone_color=families[w](0.6))
        ax.set_xticks([0, 19.5, 39])
        ax.set_xticklabels(['$0$', 'junction', '$39$'])
        ax.set_yticks([0, 20, 39])
        if col == 0:
            ax.set_ylabel(r'$\ell$', labelpad=0)
        else:
            ax.set_yticklabels([])
        if row == 1:
            ax.set_xlabel(r'$n+\ell/2$', labelpad=0)
        ax.set_title(f'{labels[w]}, $W={W:g}$, $T={T[w][k]:.2f}$', fontsize=fontsize_inset + 1, pad=2)
        panel_label(ax, f'({next(letters)})', x=0.04, y=0.95)
cax = add_axes(left + 3 * w_lat + 2 * gap_lat + 0.12, 0.25, 0.08, 2 * h_lat + 0.55)
cbar = fig.colorbar(im, cax=cax, extend='both')
cbar.ax.tick_params(labelsize=fontsize_inset - 1, pad=1, length=2)
cbar.ax.set_title(r'$i(\ell, n)$', fontsize=fontsize_inset, pad=4)

# (g) Information per scale
y_bottom = 0.25 + 2 * h_lat + 0.55 + 0.75
ax = add_axes(left, y_bottom, 3.0, 2.0)
shades = np.linspace(0.95, 0.45, len(W_shown))
for w in width_list:
    for W, shade in zip(W_shown, shades):
        k = int(np.argmin(np.abs(W_list - W)))
        ax.semilogy(np.arange(Nx), np.sum(i_chain[w][k], axis=-1), color=families[w](shade), ls=linestyles[w], lw=1)
handles = [Line2D([], [], color=families[w](0.75), ls=linestyles[w], lw=1.2, label=labels[w]) for w in width_list]
ax.legend(handles=handles, loc='upper right', fontsize=fontsize_inset - 1, handlelength=1.8, labelspacing=0.2,
          title='$W=0, 1, 3$\n(dark to light)', title_fontsize=fontsize_inset - 1.5, alignment='left',
          borderaxespad=0.2)
ax.set_xlim(0, Nx - 1)
ax.set_ylim(1e-4, 5e2)
ax.set_xlabel(r'$\ell$', labelpad=0)
ax.set_ylabel(r'$I(\ell)=\sum_n i(\ell, n)$ (bits)', labelpad=1)
ax.set_title('per scale', fontsize=10, pad=3)
panel_label(ax, '(g)', x=0.03, y=0.12)

# (h) Information in the blocks crossing the junction vs T
ax = add_axes(left + 3.0 + 0.85, y_bottom, 2.0, 2.0)
crossing_mixer = crossing_information(mixer['Simulation']['i_chain_qwz'])
ax.plot(mixer['Parameters']['T_list'], crossing_mixer - crossing_mixer[0], color='0.65', lw=0.9, zorder=0)
shades = np.linspace(0.95, 0.35, len(W_list))
for w in width_list:
    crossing = crossing_information(i_chain[w])
    crossing = crossing - crossing[0]
    inside = fermi_inside_pair(levels[w])
    ax.plot(T[w], crossing, color=families[w](0.5), lw=0.5, zorder=1)
    for k, shade in enumerate(shades):
        ax.plot(T[w][k], crossing[k], marker=markers[w], ms=3, ls='', mec=families[w](shade), mew=0.7,
                mfc='white' if inside[k] else families[w](shade), zorder=2)
handles = [Line2D([], [], color=families[w](0.75), marker=markers[w], ms=3, ls='', label=labels[w])
           for w in width_list]
handles.append(Line2D([], [], color='0.4', marker='o', ms=3, ls='', mfc='white', mew=0.7, label=r'$E_F$ in pair'))
handles.append(Line2D([], [], color='0.65', lw=0.9, label='staggered mass'))
ax.legend(handles=handles, loc='upper left', fontsize=fontsize_inset - 1, handlelength=1, labelspacing=0.2,
          borderaxespad=0.2, bbox_to_anchor=(0, 0.9), title='$W=0\\ldots 3$\n(dark to light)',
          title_fontsize=fontsize_inset - 1.5, alignment='left')
ax.set_xlim(0, 1)
ax.set_ylim(0, 0.28)
ax.set_xticks([0, 0.5, 1])
ax.set_xlabel('$T$ at $E=0$', labelpad=0)
ax.set_ylabel(r'inside dashed lines $-\,(W=0)$ (bits)', labelpad=1)
ax.set_title('crossing the junction', fontsize=10, pad=3)
panel_label(ax, '(h)', x=0.03, y=0.97)

fig.savefig(os.path.join(fig_dir, 'fig16-junction-edge-chain.pdf'), dpi=400)
plt.show()

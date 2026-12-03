"""
Figure 14: 1D information lattice of the chain made of the top and bottom edges of the 40 x 24 junction sample (site x
of the chain: rows 0, 1, 22, 23 of column x), vs the transmission T between the two edge loops (data:
base-code/14_edge-chain-infolattice.py).

(a)-(c) Toy (two chiral rings joined at the bottom corner, modules/loop_network.py), T = 0, 0.5, 1.
(d)-(f) QWZ abrupt junction with the staggered-mass mixer (T = sin^2(12 V0)), T = 0, 0.5, 1.
        The local information of the block of columns n .. n + l sits at x = n + l/2, height l, and is interpolated
        smoothly between neighbouring blocks. Dashed: blocks from a column <= 17 to a column >= 22, i.e. crossing the
        junction with at least two columns to spare on each side (the QWZ junction channels overlap columns 19-20).
        White: below 1e-6.
(g) Information per scale I(l) = sum_n i(l, n), toy (solid) and QWZ (dashed), T = 0, 0.5, 1 (dark to light).
(h) Information in the blocks inside the dashed lines, minus its T = 0 value (0 for the toy, 0.007 bits for QWZ),
    normalized to T = 1, vs T. Unnormalized, toy / QWZ = 1.95 at every T.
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
file_list = ['14_edge-chain-infolattice.h5']
data = load_my_data(file_list, data_dir)[file_list[0]]

params = data['Parameters']
T_list, Nx = params['T_list'], params['Nx']
i_chain = {'toy': data['Simulation']['i_chain_toy'], 'qwz': data['Simulation']['i_chain_qwz']}
T_shown = [0., 0.5, 1.]
left_end, right_end = 17, 22


def crossing_information(i):
    """ Information in the blocks from a column <= left_end to a column >= right_end, for each T (first axis)."""
    return np.array([sum(i[k, l, n] for l in range(Nx) for n in range(Nx - l) if n <= left_end and n + l >= right_end)
                     for k in range(i.shape[0])])


#%% Figure
set_style()
families = {'toy': plt.get_cmap('Greens'), 'qwz': plt.get_cmap('Greys')}
linestyles = {'toy': '-', 'qwz': '--'}
labels = {'toy': 'toy', 'qwz': 'QWZ (mixer)'}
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
for row, model in enumerate(['toy', 'qwz']):
    for col, T in enumerate(T_shown):
        k = np.argmin(np.abs(T_list - T))
        ax = add_axes(left + col * (w_lat + gap_lat), 0.25 + row * (h_lat + 0.55), w_lat, h_lat)
        im = plot_info_lattice_1d(ax, i_chain[model][k], norm_info, cmap_info, cone=(left_end, right_end),
                                  cone_color=families['toy'](0.8) if model == 'toy' else '0.35')
        ax.set_xticks([0, 19.5, 39])
        ax.set_xticklabels(['$0$', 'junction', '$39$'])
        ax.set_yticks([0, 20, 39])
        if col == 0:
            ax.set_ylabel(r'$\ell$', labelpad=0)
        else:
            ax.set_yticklabels([])
        if row == 1:
            ax.set_xlabel(r'$n+\ell/2$', labelpad=0)
        ax.set_title(f'{labels[model]}, $T={T:g}$', fontsize=fontsize_inset + 1, pad=2)
        panel_label(ax, f'({next(letters)})', x=0.04, y=0.95)
cax = add_axes(left + 3 * w_lat + 2 * gap_lat + 0.12, 0.25, 0.08, 2 * h_lat + 0.55)
cbar = fig.colorbar(im, cax=cax, extend='both')
cbar.ax.tick_params(labelsize=fontsize_inset - 1, pad=1, length=2)
cbar.ax.set_title(r'$i(\ell, n)$', fontsize=fontsize_inset, pad=4)

# (g) Information per scale
y_bottom = 0.25 + 2 * h_lat + 0.55 + 0.75
ax = add_axes(left, y_bottom, 3.0, 2.0)
shades = np.linspace(0.95, 0.45, len(T_shown))
for model in ['toy', 'qwz']:
    for T, shade in zip(T_shown, shades):
        k = np.argmin(np.abs(T_list - T))
        ax.semilogy(np.arange(Nx), np.sum(i_chain[model][k], axis=-1), color=families[model](shade),
                    ls=linestyles[model], lw=1)
handles = [Line2D([], [], color=families[model](0.75), ls=linestyles[model], lw=1.2, label=labels[model])
           for model in ['toy', 'qwz']]
ax.legend(handles=handles, loc='upper right', fontsize=fontsize_inset - 1, handlelength=1.8, labelspacing=0.2,
          title='$T=0, 0.5, 1$\n(dark to light)', title_fontsize=fontsize_inset - 1.5, alignment='left',
          borderaxespad=0.2)
ax.set_xlim(0, Nx - 1)
ax.set_ylim(1e-4, 5e2)
ax.set_xlabel(r'$\ell$', labelpad=0)
ax.set_ylabel(r'$I(\ell)=\sum_n i(\ell, n)$ (bits)', labelpad=1)
ax.set_title('per scale', fontsize=10, pad=3)
panel_label(ax, '(g)', x=0.03, y=0.12)

# (h) Information in the blocks crossing the junction vs T
ax = add_axes(left + 3.0 + 0.85, y_bottom, 2.0, 2.0)
ax.plot([0, 1], [0, 1], color='0.7', lw=0.6, ls=':')
for model, style in [('toy', dict(lw=1.2)), ('qwz', dict(lw=0, marker='o', ms=2.8))]:
    crossing = crossing_information(i_chain[model])
    crossing = crossing - crossing[0]
    ax.plot(T_list, crossing / crossing[-1], color=families[model](0.75) if model == 'toy' else 'k',
            label=labels[model], **style)
ax.legend(loc='upper left', fontsize=fontsize_inset - 1, handlelength=1.4, labelspacing=0.2, borderaxespad=0.2,
          bbox_to_anchor=(0, 0.9))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_xticks([0, 0.5, 1])
ax.set_yticks([0, 0.5, 1])
ax.set_xlabel('$T$', labelpad=0)
ax.set_ylabel(r'inside dashed lines, $/\,(T=1)$', labelpad=1)
ax.set_title('crossing the junction', fontsize=10, pad=3)
panel_label(ax, '(h)', x=0.03, y=0.97)

fig.savefig(os.path.join(fig_dir, 'fig14-edge-chain-infolattice.pdf'), dpi=400)
plt.show()

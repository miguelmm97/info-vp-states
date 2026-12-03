"""
Figure 15: information lattice of the edge chain (top and bottom edges of the 40 x 24 sample, as in Fig. 14) for the
toy with longer and longer loops: extra sites are added to the outer side edges only, so the chain, the junction and
the corner are unchanged (data: base-code/15_toy-loop-length.py, side_edges).

(a)-(i) Information lattice for loop lengths L = 84 (the loops of the 40 x 24 sample), 484, 4084 (rows) and T = 0,
        0.5, 1 (columns). The local information of the block of columns n .. n + l sits at x = n + l/2, height l, and is
        interpolated smoothly between neighbouring blocks. Dashed: blocks from a column <= 17 to a column >= 22 (crossing the junction with
        two columns to spare on each side). White: below 1e-6.
(j) Information in the blocks inside the dashed lines vs T, for L = 84 ... 4084 (dark to light).
(k) The same, normalized to its value at T = 1. Dotted: T.
"""

#%% Modules setup

# Math
import numpy as np

# Plotting
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

# Modules
from modules.functions import *
from modules.plotting import set_style, panel_label, fontsize_inset, plot_info_lattice_1d


#%% Loading data
data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
fig_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figures')
file_list = ['15_toy-loop-length.h5']
data = load_my_data(file_list, data_dir)[file_list[0]]

params = data['Parameters']
T_list, Nx, extra_list = params['T_list'], params['Nx'], params['extra_list']
i_chain = {84 + extra: data['Simulation']['side_edges'][f'extra={extra}'] for extra in extra_list}
L_shown = [84, 484, 4084]
T_shown = [0., 0.5, 1.]
left_end, right_end = 17, 22


def crossing_information(i):
    """ Information in the blocks from a column <= left_end to a column >= right_end, for each T (first axis)."""
    return np.array([sum(i[k, l, n] for l in range(Nx) for n in range(Nx - l) if n <= left_end and n + l >= right_end)
                     for k in range(i.shape[0])])


#%% Figure
set_style()
family = plt.get_cmap('Greens')
cmap_info = plt.get_cmap('magma_r').copy()
cmap_info.set_under('white')
cmap_info.set_bad('white')
norm_info = LogNorm(vmin=1e-6, vmax=1)

fig_w, fig_h = 7.2, 7.55
fig = plt.figure(figsize=(fig_w, fig_h))


def add_axes(x, y, w, h):
    """ Axes with top-left corner at (x, y) inches from the top-left corner of the figure, size w x h inches."""
    return fig.add_axes([x / fig_w, 1 - (y + h) / fig_h, w / fig_w, h / fig_h])


# (a)-(i) Lattices
w_lat, h_lat, gap_x, gap_y, left, top = 1.8, 1.25, 0.2, 0.2, 0.85, 0.3
letters = iter('abcdefghi')
for row, L in enumerate(L_shown):
    for col, T in enumerate(T_shown):
        k = np.argmin(np.abs(T_list - T))
        ax = add_axes(left + col * (w_lat + gap_x), top + row * (h_lat + gap_y), w_lat, h_lat)
        im = plot_info_lattice_1d(ax, i_chain[L][k], norm_info, cmap_info, cone=(left_end, right_end),
                                  cone_color=family(0.8))
        ax.set_xticks([0, 19.5, 39])
        ax.set_yticks([0, 20, 39])
        if row == len(L_shown) - 1:
            ax.set_xticklabels(['$0$', 'junction', '$39$'])
            ax.set_xlabel(r'$n+\ell/2$', labelpad=0)
        else:
            ax.set_xticklabels([])
        if col == 0:
            ax.set_ylabel(r'$\ell$', labelpad=0)
            ax.text(-0.32, 0.5, f'$L={L}$' + (' (sample)' if L == 84 else ''), transform=ax.transAxes, rotation=90,
                    ha='center', va='center', fontsize=fontsize_inset + 1)
        else:
            ax.set_yticklabels([])
        if row == 0:
            ax.set_title(f'$T={T:g}$', fontsize=10, pad=3)
        panel_label(ax, f'({next(letters)})', x=0.04, y=0.95)
cax = add_axes(left + 3 * w_lat + 2 * gap_x + 0.12, top, 0.08, 3 * h_lat + 2 * gap_y)
cbar = fig.colorbar(im, cax=cax, extend='both')
cbar.ax.tick_params(labelsize=fontsize_inset - 1, pad=1, length=2)
cbar.ax.set_title(r'$i(\ell, n)$', fontsize=fontsize_inset, pad=4)

# (j), (k) Information crossing the junction vs T
y_bottom = top + 3 * h_lat + 2 * gap_y + 0.8
shades = np.linspace(0.95, 0.4, len(i_chain))
crossing = {L: crossing_information(i) for L, i in i_chain.items()}
for col, (normalized, letter) in enumerate([(False, 'j'), (True, 'k')]):
    ax = add_axes(left + col * 3.25, y_bottom, 2.45, 2.0)
    if normalized:
        ax.plot([0, 1], [0, 1], color='0.6', lw=0.7, ls=':')
    for (L, values), shade in zip(crossing.items(), shades):
        ax.plot(T_list, values / values[-1] if normalized else values, color=family(shade), lw=1.1, label=f'$L={L}$')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1 if normalized else 0.4)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xlabel('$T$', labelpad=0)
    ax.set_ylabel(r'crossing information $/\,(T=1)$' if normalized else 'crossing information (bits)', labelpad=1)
    if not normalized:
        ax.legend(loc='upper left', fontsize=fontsize_inset - 1.5, handlelength=1.4, labelspacing=0.1,
                  borderaxespad=0.2, bbox_to_anchor=(0, 0.9), title='loop length', title_fontsize=fontsize_inset - 1.5)
    panel_label(ax, f'({letter})', x=0.03, y=0.97)

fig.savefig(os.path.join(fig_dir, 'fig15-toy-loop-length.pdf'), dpi=400)
plt.show()

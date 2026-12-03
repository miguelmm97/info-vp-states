"""
Figure 2: 2D information lattice of the QWZ ground state in the uniform phases C = +1, -1, 0
(data: base-code/02_infolattice-uniform.py).

Main panels: information per multiscale I(l_x, l_y) (sum of the local information over all positions), as in
Fig. 9(a,b) of arXiv:2512.20793. Insets: average quasi-1D local information along the left edge, inside a strip of
width W_edge covering the central half of the edge, for samples of increasing height (Fig. 10 of the paper). The
chiral edge gives i^l -> alpha / l^2 with alpha = c / (6 ln 2), c = 1; the trivial edge decays exponentially.
"""

#%% Modules setup

# Math
import numpy as np

# Plotting
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# Modules
from modules.functions import *
from modules.plotting import (set_style, plot_info_per_multiscale, info_norm, info_colormap, panel_label,
                              colors_mako, fontsize_inset)


#%% Loading data
data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
fig_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figures')
file_list = ['02_infolattice-uniform.h5']
data_dict = load_my_data(file_list, data_dir)[file_list[0]]

Nx, Ny = data_dict['Parameters']['Nx'], data_dict['Parameters']['Ny']
M_list = data_dict['Parameters']['M_list']
Ny_edge_list = data_dict['Parameters']['Ny_edge_list']
W_edge = data_dict['Parameters']['W_edge']
sim = {M: data_dict['Simulation'][f'M={M}'] for M in M_list}
chern = {-1.: '+1', 1.: '-1', 3.: '0'}
alpha = 1 / (6 * np.log(2))

# Checks: total information = 2 bits per site (pure state), and C = +1 and C = -1 have identical lattices
for M in M_list:
    print(f'M = {M}: total information {np.sum(sim[M]["i_local"]):.8f} (2 Nx Ny = {2 * Nx * Ny})')
print('Max |i(C=+1) - i(C=-1)| =', np.max(np.abs(sim[-1.]['i_local'] - sim[1.]['i_local'])))


#%% Figure
set_style()
vmax, linthresh = 1., 1e-4
norm, cmap = info_norm(vmax, linthresh=linthresh), info_colormap()
colors_edge = [colors_mako[25], colors_mako[55], colors_mako[85]]
labels = ['(a)', '(b)', '(c)']

fig = plt.figure(figsize=(7, 2.75))
gs = GridSpec(1, 3, figure=fig, wspace=0.08, left=0.065, right=0.875, top=0.9, bottom=0.15)

for i, M in enumerate(M_list):
    ax = fig.add_subplot(gs[0, i])
    info_multiscale = np.sum(sim[M]['i_local'], axis=(2, 3))
    im = plot_info_per_multiscale(ax, info_multiscale, norm, cmap)
    ax.set_xticks([0, 10, 20])
    ax.set_yticks([0, 10, 20] if i == 0 else [])
    if i > 0:
        ax.set_ylabel('')
    ax.set_title(f'$M={M:g}$, $C={chern[M]}$', fontsize=10, pad=4)
    panel_label(ax, labels[i], x=0.03, y=0.97)

    # Inset: information along the edge
    ax_in = ax.inset_axes([0.47, 0.44, 0.5, 0.5])
    ell = np.arange(1, 200)
    for j, Ny_edge in enumerate(Ny_edge_list):
        i_edge = sim[M][f'i_edge_Ny={Ny_edge}']
        l = np.arange(len(i_edge))
        keep = (l > 0) & (i_edge > 1e-14)
        style = dict(lw=1.2, ls='-') if j == len(Ny_edge_list) - 1 else dict(lw=0, marker='os'[j], ms=2.2, mew=0)
        ax_in.loglog(l[keep], i_edge[keep], color=colors_edge[j], label=f'${Ny_edge}$', **style)
    if chern[M] != '0':
        ax_in.loglog(ell, alpha / ell ** 2, ls='--', color='k', lw=0.7, zorder=0)
        ax_in.text(0.95, 0.9, r'$\frac{1}{6\ln 2}\ell^{-2}$', transform=ax_in.transAxes, ha='right', va='top',
                   fontsize=fontsize_inset)
    ax_in.set_xlim(1, 50)
    ax_in.set_ylim(1e-8, 10)
    ax_in.set_yticks([1e-8, 1e-4, 1])
    ax_in.set_xticks([1, 10])
    ax_in.tick_params(labelsize=fontsize_inset - 1, pad=1)
    ax_in.minorticks_off()
    ax_in.set_xlabel(r'$\ell_y$', fontsize=fontsize_inset, labelpad=0)
    ax_in.set_ylabel(r'$\bar{i}^{\ell_y}_{\rm edge}$', fontsize=fontsize_inset, labelpad=0)
    ax_in.patch.set_alpha(0.85)
    if i == 0:
        ax_in.legend(title='$N_y$', fontsize=fontsize_inset - 1, title_fontsize=fontsize_inset - 1, loc='lower left',
                     handlelength=1, borderaxespad=0.2, labelspacing=0.2)

# Colorbar
cax = fig.add_axes([0.89, 0.15, 0.012, 0.75])
cbar = fig.colorbar(im, cax=cax, extend='max')
cbar.set_ticks([-1, -1e-2, -1e-4, 0, 1e-4, 1e-2, 1])
cbar.set_ticklabels(['$-1$', '$-10^{-2}$', '$-10^{-4}$', '$0$', '$10^{-4}$', '$10^{-2}$', '$1$'])
cbar.ax.tick_params(labelsize=fontsize_inset)
cbar.set_label(r'$I(\ell_x, \ell_y)$', labelpad=0)

fig.savefig(os.path.join(fig_dir, 'fig2-infolattice-uniform.pdf'))
plt.show()

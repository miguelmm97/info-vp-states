"""
Figure 1: local Chern marker of the QWZ model in the three uniform phases (data: base-code/01_marker-uniform.py).
Top: marker over the whole sample (C_k: Chern number in momentum space). Bottom: marker along the central row,
showing the bulk plateau at C and the compensation at the edges; the boxes give the average over the dashed region
and the sum over the whole sample (zero with open boundaries).
"""

#%% Modules setup

# Math
import numpy as np

# Plotting
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

# Modules
from modules.functions import *
from modules.plotting import set_style, plot_marker_image, marker_colormap, marker_norm, panel_label, main_color


#%% Loading data
data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
fig_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figures')
file_list = ['01_marker-uniform.h5']
data_dict = load_my_data(file_list, data_dir)[file_list[0]]

Nx, Ny = data_dict['Parameters']['Nx'], data_dict['Parameters']['Ny']
M_list = data_dict['Parameters']['M_list']
cutoff = data_dict['Parameters']['cutoff_bulk']
x, y = data_dict['Simulation']['x'], data_dict['Simulation']['y']
sim = {M: data_dict['Simulation'][f'M={M}'] for M in M_list}

assert np.all(x == np.arange(Nx * Ny) % Nx) and np.all(y == np.arange(Nx * Ny) // Nx)

#%% Figure
set_style()
cmap, norm = marker_colormap(), marker_norm()
labels = ['(a)', '(b)', '(c)']
labels_cut = ['(d)', '(e)', '(f)']

fig = plt.figure(figsize=(7, 4.4))
gs = GridSpec(2, 3, figure=fig, height_ratios=[1.6, 1], hspace=0.22, wspace=0.12,
              left=0.07, right=0.9, top=0.93, bottom=0.09)

for i, M in enumerate(M_list):
    marker = sim[M]['marker']
    C = int(np.round(sim[M]['C_FHS']))

    # Marker over the sample (dashed: region used for the bulk average)
    ax = fig.add_subplot(gs[0, i])
    sc = plot_marker_image(ax, marker, Nx, Ny, cmap=cmap, norm=norm)
    bulk_box = plt.Rectangle(((Nx - 1) * cutoff, (Ny - 1) * cutoff), (Nx - 1) * (1 - 2 * cutoff),
                             (Ny - 1) * (1 - 2 * cutoff), fill=False, ls='--', lw=0.8, ec='k', zorder=3)
    ax.add_patch(bulk_box)
    ax.set_xlim(-0.5, Nx - 0.5)
    ax.set_ylim(-0.5, Ny - 0.5)
    ax.set_xticks([0, Nx - 1])
    ax.set_yticks([0, Ny - 1] if i == 0 else [])
    ax.set_xlabel('$x$', labelpad=-8)
    if i == 0:
        ax.set_ylabel('$y$', labelpad=-10)
    C_label = f'{C:+d}' if C != 0 else '0'
    ax.set_title(f'$M={M:g}$: ' + r'$C_{\mathbf{k}}=' + C_label + '$', fontsize=10, pad=4)
    panel_label(ax, labels[i], x=-0.02, y=1.09)

    # Cut along the central row
    row = (y == Ny // 2)
    ax_cut = fig.add_subplot(gs[1, i])
    ax_cut.axhline(0, color='0.6', lw=0.5)
    ax_cut.axhline(C, color='0.6', lw=0.5, ls='--')
    ax_cut.plot(x[row], marker[row], marker='o', ms=2.5, color=main_color, lw=0.8)
    ax_cut.set_xlim(-0.5, Nx - 0.5)
    ax_cut.set_ylim(-7.5, 7.5)
    ax_cut.set_xticks([0, Nx - 1])
    ax_cut.set_yticks([-6, 0, 6] if i == 0 else [])
    ax_cut.set_xlabel('$x$', labelpad=-8)
    if i == 0:
        ax_cut.set_ylabel(f'$C(x, y={Ny // 2})$', labelpad=2)
    avg_bulk = f'{sim[M]["avg_bulk"]:+.4f}'.replace('-0.0000', '0.0000').replace('+0.0000', '0.0000')
    exponent = int(np.ceil(np.log10(abs(sim[M]['total']))))
    txt = (r'$\bar{C}_{\rm bulk} = ' + avg_bulk + '$\n' +
           r'$|\sum_{\mathbf{r}} C(\mathbf{r})| < 10^{' + str(exponent) + '}$')
    ax_cut.text(0.5, 0.06 if C >= 0 else 0.94, txt, transform=ax_cut.transAxes, ha='center',
                va='bottom' if C >= 0 else 'top', fontsize=8, multialignment='center')
    panel_label(ax_cut, labels_cut[i], x=0.03, y=0.95)

# Colorbar
cax = fig.add_axes([0.915, 0.47, 0.012, 0.42])
cbar = fig.colorbar(sc, cax=cax, extend='both', ticks=[-1, 0, 1])
cbar.set_label('$C(\\mathbf{r})$', labelpad=-2)

fig.savefig(os.path.join(fig_dir, 'fig1-marker-uniform.pdf'))
plt.show()

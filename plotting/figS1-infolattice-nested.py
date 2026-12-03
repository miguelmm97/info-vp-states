"""
Supplementary figure: nested 2D information lattice i^(lx ly)_(nx ny) of the uniform phases (C = +1, -1, 0) and of
the three junctions (data: base-code/02_infolattice-uniform.py and base-code/04_junctions.py), at the smallest scales
lx, ly <= max_scale. Block (lx, ly) holds the local information of all rectangles of that scale, one cell per
bottom-left corner (nx, ny), so each block is a real-space map of where the information of that scale sits.
"""

#%% Modules setup

# Math
import numpy as np

# Plotting
import matplotlib.pyplot as plt

# Modules
from modules.functions import *
from modules.plotting import set_style, plot_info_lattice, info_norm, info_colormap, panel_label, fontsize_inset


#%% Loading data
data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
fig_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figures')
file_list = ['02_infolattice-uniform.h5', '04_junctions.h5']
data_dict = load_my_data([f for f in file_list if os.path.exists(os.path.join(data_dir, f))], data_dir)

systems = []
if file_list[0] in data_dict:
    uniform = data_dict[file_list[0]]
    chern = {-1.: '+1', 1.: '-1', 3.: '0'}
    for M in uniform['Parameters']['M_list']:
        systems.append((f'uniform, $M={M:g}$, $C={chern[M]}$', uniform['Simulation'][f'M={M}']['i_local']))
if file_list[1] in data_dict:
    junctions = data_dict[file_list[1]]
    for w in junctions['Parameters']['width_list']:
        title = 'abrupt junction' if w == 0 else f'junction, $w={w:g}$'
        systems.append((title, junctions['Simulation'][f'width={w}']['i_local']))


#%% Figure
set_style()
max_scale = 5
norm, cmap = info_norm(1., linthresh=1e-4), info_colormap()
ncols = 3
nrows = int(np.ceil(len(systems) / ncols))
fig, axes = plt.subplots(nrows, ncols, figsize=(7.2, 2.1 * nrows + 0.3), squeeze=False)
for k, (title, i_local) in enumerate(systems):
    ax = axes[k // ncols, k % ncols]
    mesh = plot_info_lattice(ax, i_local, norm, cmap, max_scale=max_scale, tick_every=1)
    ax.set_title(title, fontsize=9, pad=3, x=0.55)
    ax.xaxis.label.set_size(fontsize_inset)
    ax.yaxis.label.set_size(fontsize_inset)
    ax.tick_params(labelsize=fontsize_inset)
    panel_label(ax, f'({"abcdef"[k]})', x=-0.14, y=1.14)
for k in range(len(systems), nrows * ncols):
    axes[k // ncols, k % ncols].axis('off')

fig.subplots_adjust(left=0.07, right=0.86, top=0.93, bottom=0.08, wspace=0.35, hspace=0.3)
cax = fig.add_axes([0.885, 0.25, 0.012, 0.5])
cbar = fig.colorbar(mesh, cax=cax, extend='max')
cbar.set_ticks([-1e-2, -1e-4, 0, 1e-4, 1e-2, 1])
cbar.set_ticklabels(['$-10^{-2}$', '$-10^{-4}$', '$0$', '$10^{-4}$', '$10^{-2}$', '$1$'])
cbar.ax.tick_params(labelsize=fontsize_inset)
cbar.set_label(r'$i^{(\ell_x\,\ell_y)}_{(n_x\,n_y)}$')

fig.savefig(os.path.join(fig_dir, 'figS1-infolattice-nested.pdf'), dpi=400)
plt.show()

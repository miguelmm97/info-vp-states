"""
Figure 8: clean C = -1 stripe in a C = +1 background (M0 = 0.8; data: base-code/08_stripe-spectra.py and, for the
marker, the W = 0 sample of base-code/09_stripes-disorder.py).

(a) Hybridization gaps at E = 0 of the stripe vs its width d, for the pair of counter-propagating junction modes
    at ky ~ 0 (solid) and at ky ~ pi (dashed). They decay as exp(-A), A = sum over the inverted sites of
    |ln|M(x) + cos ky||: 0.59 d and 1.61 d for the abrupt stripe (see base-code/08_stripe-spectra.py). Below the dotted
    line (1 / l_max, l_max = 32 the length of the strips of Fig. 9) a pair looks gapless at the scales we can reach.
(b)-(d) Bands of the d = 8 stripe (ribbon), colored by where the states sit, for the three junction widths. Smooth
        junctions add VP bands, shared by both junctions of the stripe.
(e) Mass profiles M(x) of the d = 8 stripes: for w = 6 the stripe is barely inverted.
(f)-(h) Local Chern marker of the same d = 8 stripes (middle rows of the 40 x 64 sample), with the strip of Fig. 9.
"""

#%% Modules setup

# Math
import numpy as np

# Plotting
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

# Modules
from modules.functions import *
from modules.plotting import (set_style, plot_marker_image, marker_colormap, marker_norm, panel_label,
                              fontsize_inset, color_blue, color_red, color_teal)


#%% Loading data
data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
fig_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figures')
file_list = ['08_stripe-spectra.h5', '09_stripes-disorder.h5']
data_dict = load_my_data(file_list, data_dir)
spectra, disorder = data_dict[file_list[0]], data_dict[file_list[1]]

width_list, d_list = spectra['Parameters']['width_list'], spectra['Parameters']['d_list']
Nx_ribbon, xc, M0 = spectra['Parameters']['Nx'], spectra['Parameters']['xc'], spectra['Parameters']['M0']
ky = spectra['Simulation']['ky']
gaps = {(w, v): spectra['Simulation'][f'width={w}'][f'gaps_{v}'] for w in width_list for v in ['0', 'pi']}
d_show = 8
bands = {w: spectra['Simulation'][f'width={w}'][f'd={d_show}'] for w in width_list}

Nx, Ny = disorder['Parameters']['Nx'], disorder['Parameters']['Ny']
clean = {w: disorder['Simulation']['W=0.0'][f'width={w}'][f'd={d_show}'] for w in width_list}
strip = disorder['Parameters'][f'strip_d={d_show}']
l_max = Ny // 2


#%% Figure
set_style()
colors_width = {0.: 'k', 3.: color_teal, 6.: '#f08c00'}
titles = {0.: 'abrupt', 3.: r'$w=3$', 6.: r'$w=6$'}
cmap_marker, norm_marker = marker_colormap(), marker_norm()

fig = plt.figure(figsize=(7.2, 4.6))
gs = GridSpec(3, 4, figure=fig, width_ratios=[1.15, 1, 1, 1], height_ratios=[1, 0.85, 0.05], wspace=0.4,
              hspace=0.45, left=0.075, right=0.99, top=0.95, bottom=0.07)

# (a) Hybridization gap vs stripe width
ax = fig.add_subplot(gs[0, 0])
for w in width_list:
    ax.semilogy(d_list, gaps[(w, '0')], color=colors_width[w], marker='o', ms=3, lw=1)
    ax.semilogy(d_list, gaps[(w, 'pi')], color=colors_width[w], marker='o', ms=3, lw=1, ls='--', mfc='white')
ax.axhline(1 / l_max, color='0.4', lw=0.7, ls=':')
ax.text(16, 1.4 / l_max, r'$1/\ell_{\max}$', ha='right', va='bottom', fontsize=fontsize_inset)
handles_a = [Line2D([], [], color=colors_width[w], lw=1, label=titles[w]) for w in width_list]
handles_a += [Line2D([], [], color='k', lw=1, marker='o', ms=3, label=r'$k_y\approx0$'),
              Line2D([], [], color='k', lw=1, ls='--', marker='o', ms=3, mfc='white', label=r'$k_y\approx\pi$')]
ax.set_xlabel('stripe width $d$', labelpad=0)
ax.set_ylabel(r'gap at $E=0$', labelpad=1)
ax.set_xticks([2, 4, 8, 12, 16])
ax.set_ylim(1e-12, 30)
ax.legend(handles=handles_a, loc='lower left', fontsize=fontsize_inset - 1, handlelength=1.8, labelspacing=0.2,
          borderaxespad=0.2)
panel_label(ax, '(a)', x=0.03, y=0.97)

# (b)-(d) Bands of the d = 8 stripes
for i, w in enumerate(width_list):
    ax = fig.add_subplot(gs[0, i + 1])
    E, xm, xs = bands[w]['energy'], bands[w]['x_mean'], bands[w]['x_spread']
    edges = ((xm < 3) | (xm > Nx_ribbon - 4)) & (xs < 3)
    stripe = (np.abs(xm - xc) < d_show / 2 + 4) & (xs < d_show / 2 + 4)
    K = np.repeat(ky[:, None], E.shape[1], axis=1)
    for group, color, s in [(~(edges | stripe), '0.8', 0.3), (stripe, color_red, 0.8), (edges, color_blue, 0.35)]:
        ax.scatter(K[group] / np.pi, E[group], color=color, s=s, lw=0, rasterized=True)
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1.1, 1.1)
    ax.set_xticks([-1, 0, 1])
    ax.set_xlabel(r'$k_y/\pi$', labelpad=0)
    if i == 0:
        ax.set_ylabel('$E$', labelpad=0)
    else:
        ax.set_yticklabels([])
    ax.set_title(titles[w] + rf', $d={d_show}$', fontsize=10, pad=3)
    panel_label(ax, f'({"bcd"[i]})', x=0.03, y=0.97, bbox=dict(facecolor='white', edgecolor='none', pad=0.5))
handles = [Line2D([], [], color=c, marker='o', ms=3, lw=0, label=n) for n, c in
           [('bulk', '0.8'), ('outer edges', color_blue), ('stripe', color_red)]]
fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.62, 0.535), ncol=3, fontsize=fontsize_inset,
           handletextpad=0.1, columnspacing=1.2, frameon=False)

# (e) Mass profiles
ax = fig.add_subplot(gs[1, 0])
ax.axhline(0, color='0.7', lw=0.5)
for w in width_list:
    ax.plot(np.arange(Nx), clean[w]['mass'], color=colors_width[w], lw=1, label=titles[w])
ax.set_xlim(0, Nx - 1)
ax.set_ylim(-1.05 * M0, 1.05 * M0)
ax.set_yticks([-M0, 0, M0])
ax.set_yticklabels([rf'$-{M0:g}$', '$0$', rf'${M0:g}$'])
ax.set_xlabel('$x$', labelpad=0)
ax.set_ylabel(rf'$M(x)$, $d={d_show}$', labelpad=0)
ax.text(xc + 5, 0.6 * M0, '$C=-1$', ha='left', va='center', fontsize=fontsize_inset - 1, color=color_red)
ax.text(1, -0.35 * M0, '$C=+1$', ha='left', va='center', fontsize=fontsize_inset - 1, color=color_blue)
panel_label(ax, '(e)', x=0.03, y=0.97)

# (f)-(h) Local Chern marker, middle rows of the sample
y_min, y_max = Ny // 4 - 4, 3 * Ny // 4 + 3
for i, w in enumerate(width_list):
    ax = fig.add_subplot(gs[1, i + 1])
    im = plot_marker_image(ax, clean[w]['marker'], Nx, Ny, cmap=cmap_marker, norm=norm_marker)
    x_start, W = strip
    for ls, lw, ec in [('-', 1.6, 'w'), ('--', 0.9, 'k')]:
        ax.add_patch(Rectangle((x_start - 0.5, Ny // 4 - 0.5), W, Ny // 2, fill=False, ls=ls, lw=lw, ec=ec,
                               zorder=3))
    ax.set_xlim(-0.5, Nx - 0.5)
    ax.set_ylim(y_min - 0.5, y_max + 0.5)
    ax.set_xticks([0, Nx - 1])
    ax.set_yticks([y_min, y_max])
    ax.set_xlabel('$x$', labelpad=-7)
    if i == 0:
        ax.set_ylabel('$y$', labelpad=-10)
    panel_label(ax, f'({"fgh"[i]})', x=0.03, y=0.97, bbox=dict(facecolor='white', edgecolor='none', pad=0.5))

cax = fig.add_subplot(gs[2, 2])
cbar = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=[-1, 0, 1], extend='both')
cbar.ax.tick_params(labelsize=fontsize_inset, pad=1, length=2)
cbar.set_label(r'$C(\mathbf{r})$', fontsize=fontsize_inset, labelpad=1)

fig.savefig(os.path.join(fig_dir, 'fig8-stripes-clean.pdf'))
plt.show()

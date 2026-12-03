"""
Figure 4: Volkov-Pankratov (VP) states at the junctions and their signature in the information lattice
(data: base-code/03_junction-spectra.py and base-code/04_junctions.py).

(a)-(c) Band structure of a ribbon (finite along x, infinite along y) with the junction profiles of Fig. 3. States
        are colored by where they sit: bulk (gray), outer edges (blue) and junction (red). Dotted lines: VP gaps of the continuum Dirac model with a tanh mass, Delta_n^2 = M0^2 - (M0 - n/w)^2.
        Each interface band is doubly degenerate (Dirac cones at (pi, 0) and (0, pi)).
(d) Compensated quasi-1D information l^2 i^l / alpha along the junction strip for the three junctions: all approach
    2 (two chiral modes), but the smooth junctions carry extra information at intermediate scales.
(e) Extra information of the w = 6 junction with respect to the abrupt one, i_{w=6} - i_abrupt (circles), and
    information along a strip of the same width in the bulk of a uniform sample (squares). The extra information
    decays as exp(-2 Delta_VP l), with Delta_VP the lowest VP gap (dashed), more slowly than the bulk information
    (dotted: exp(-2 kappa_bulk l)). kappa_bulk = ln 2 is the decay rate of the bulk OPDM (cosh kappa_bulk = 5/4, the
    closest complex-momentum singularity of the bulk), not the bulk gap. Not shown: for w = 3 the extra information
    does not follow its VP gap (rate 0.93 vs 2 Delta_VP = 1.44, close to the bulk), and for l > 13 the extra
    information of w = 6 saturates at ~3e-7 (small difference in the chiral-mode contribution).
"""

#%% Modules setup

# Math
import numpy as np

# Plotting
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# Modules
from modules.functions import *
from modules.plotting import (set_style, panel_label, fontsize_inset, color_bulk, color_blue, color_red,
                              color_teal)
from matplotlib.lines import Line2D


#%% Loading data
data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
fig_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figures')
file_list = ['03_junction-spectra.h5', '04_junctions.h5']
data_dict = load_my_data(file_list, data_dir)
spectra, junctions = data_dict[file_list[0]], data_dict[file_list[1]]

ky = spectra['Simulation']['ky']
Nx, x0, M0 = spectra['Parameters']['Nx'], spectra['Parameters']['x0'], spectra['Parameters']['M0']
width_list = spectra['Parameters']['width_list']
bands = {w: spectra['Simulation'][f'width={w}'] for w in width_list}
Ny_strip = max(junctions['Parameters']['Ny_strip_list'])
i_junction = {w: junctions['Simulation'][f'width={w}'][f'i_junction_Ny={Ny_strip}'] for w in width_list}
i_bulk = junctions['Simulation']['reference'][f'i_bulk_Ny={Ny_strip}']
alpha = 1 / (6 * np.log(2))
kappa_bulk = np.log(2)


#%% Figure
set_style()
colors_width = {0.: 'k', 3.: color_teal, 6.: '#f08c00'}
titles = {0.: 'abrupt', 3.: r'$w=3$', 6.: r'$w=6$'}
band_colors = {'bulk': '0.8', 'edges': color_blue, 'junction': color_red}

fig = plt.figure(figsize=(7, 4.9))
gs = GridSpec(2, 6, figure=fig, height_ratios=[1, 1], wspace=1.2, hspace=0.42, left=0.08, right=0.98,
              top=0.94, bottom=0.09)

# (a)-(c) Band structures
for i, w in enumerate(width_list):
    ax = fig.add_subplot(gs[0, 2 * i: 2 * i + 2])
    E, xm, xs = bands[w]['energy'], bands[w]['x_mean'], bands[w]['x_spread']
    # Edge states: within a few sites of the outer edges. Junction states: centred at x0, with a spread that grows
    # with the width of the junction (VP states extend over ~w). Everything else is drawn as bulk.
    left = (xm < 3) & (xs < 3)
    right = (xm > Nx - 4) & (xs < 3)
    junction = (np.abs(xm - x0) < 3) & (xs < 3 + 0.6 * w)
    groups = {'bulk': ~(left | right | junction), 'edges': left | right, 'junction': junction}
    K = np.repeat(ky[:, None], E.shape[1], axis=1)
    for name in ['bulk', 'edges', 'junction']:
        ax.scatter(K[groups[name]] / np.pi, E[groups[name]], lw=0, rasterized=True, color=band_colors[name],
                   s=0.3 if name == 'bulk' else 0.7)
    for gap in bands[w]['gaps_continuum'][1:]:
        ax.axhline(gap, color='0.3', lw=0.5, ls=':')
        ax.axhline(-gap, color='0.3', lw=0.5, ls=':')
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1.5, 1.5)
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([-1, 0, 1] if i == 0 else [])
    ax.set_xlabel(r'$k_y/\pi$', labelpad=0)
    if i == 0:
        ax.set_ylabel('$E$', labelpad=0)
    ax.set_title(titles[w], fontsize=10, pad=3)
    panel_label(ax, f'({"abc"[i]})', x=0.03, y=0.97, bbox=dict(facecolor='white', edgecolor='none', pad=0.5))
    if i == 0:
        handles = [Line2D([], [], color=band_colors[name], marker='o', ms=3, lw=0, label=name)
                   for name in ['bulk', 'edges', 'junction']]
        fig.legend(handles=handles, loc='center', bbox_to_anchor=(0.53, 0.485), ncol=3, fontsize=fontsize_inset,
                   handletextpad=0.1, columnspacing=1.5)
    gaps = bands[w]['gaps_lattice'][1:]
    text = r'$\Delta_{\rm VP}=' + f'{gaps[0]:.2f}$' if len(gaps) > 0 else 'no VP states'
    ax.text(0.97, 0.03, text, transform=ax.transAxes, ha='right', va='bottom', fontsize=fontsize_inset,
            bbox=dict(facecolor='white', edgecolor='none', pad=0.5))

# (d) Compensated information along the junction: the VP states add information at intermediate scales
ax = fig.add_subplot(gs[1, 0:3])
l = np.arange(len(i_bulk))
ax.axhline(2, color='0.4', lw=0.6, ls='-.')
ax.fill_between(l[1:], (l ** 2 * i_junction[0.] / alpha)[1:], (l ** 2 * i_junction[6.] / alpha)[1:],
                color=colors_width[6.], alpha=0.18, lw=0)
for w in width_list:
    ax.plot(l[1:], (l ** 2 * i_junction[w] / alpha)[1:], color=colors_width[w], lw=1.1, marker='o', ms=2.2,
            label=titles[w])
ax.annotate('extra information\nfrom the VP states', xy=(4.5, 3.1), xytext=(5.6, 3.9), fontsize=fontsize_inset,
            ha='left', va='center', arrowprops=dict(arrowstyle='->', lw=0.6))
ax.annotate(r'all $\to 2$: only the two' + '\n' + 'chiral modes are left', xy=(10, 2.04), xytext=(7.6, 2.9),
            fontsize=fontsize_inset, ha='left', va='center', arrowprops=dict(arrowstyle='->', lw=0.6))
ax.set_xlim(1.5, 12)
ax.set_xticks([2, 4, 6, 8, 10, 12])
ax.set_ylim(1.5, 6)
ax.set_xlabel(r'$\ell_y$', labelpad=0)
ax.set_ylabel(r'$\ell_y^2\,\bar{i}^{\ell_y}_{\rm junction}/\alpha$')
ax.legend(loc='upper right', fontsize=fontsize_inset)
panel_label(ax, '(d)', x=0.03, y=0.97)

# (e) Extra information of the w = 6 junction: it decays with the VP gap, more slowly than the bulk information
ax = fig.add_subplot(gs[1, 3:6])
ref, l_max = 6, 14
excess = i_junction[6.] - i_junction[0.]
Delta_VP = bands[6.]['gaps_lattice'][1]
l_fit = l[2:l_max + 1]
ax.semilogy(l_fit, excess[ref] * np.exp(-2 * Delta_VP * (l_fit - ref)), color=colors_width[6.], lw=0.8, ls='--',
            label=r'$\propto e^{-2\Delta_{\rm VP}\ell_y}$')
ax.semilogy(l_fit, i_bulk[ref] * np.exp(-2 * kappa_bulk * (l_fit - ref)), color=color_bulk, lw=0.8, ls=':',
            label=r'$\propto e^{-2\kappa_{\rm bulk}\ell_y}$')
keep = (l > 0) & (l <= l_max)
ax.semilogy(l[keep & (excess > 0)], excess[keep & (excess > 0)], color=colors_width[6.], lw=0, marker='o', ms=3,
            label=r'$\bar{i}^{\ell_y}_{w=6} - \bar{i}^{\ell_y}_{\rm abrupt}$')
ax.semilogy(l[keep], i_bulk[keep], color=color_bulk, lw=0, marker='s', ms=2.6, label=r'$\bar{i}^{\ell_y}_{\rm bulk}$')
ax.text(10.2, 3e-5, rf'$2\Delta_{{\rm VP}} = {2 * Delta_VP:.2f}$', color=colors_width[6.], fontsize=fontsize_inset,
        ha='left', va='bottom')
ax.text(2.8, 3e-6, r'$2\kappa_{\rm bulk} = 2\ln 2 = 1.39$', color='0.45', fontsize=fontsize_inset, ha='left',
        va='top')
ax.set_xlim(0.5, l_max + 0.5)
ax.set_xticks([2, 4, 6, 8, 10, 12, 14])
ax.set_ylim(1e-8, 3)
ax.set_yticks([1e-8, 1e-6, 1e-4, 1e-2, 1])
ax.set_xlabel(r'$\ell_y$', labelpad=0)
ax.set_ylabel(r'information per scale')
ax.legend(loc='upper right', fontsize=fontsize_inset, labelspacing=0.25, borderaxespad=0.3)
panel_label(ax, '(e)', x=0.03, y=0.97)

fig.savefig(os.path.join(fig_dir, 'fig4-VP-states.pdf'))
plt.show()

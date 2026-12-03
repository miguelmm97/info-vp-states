"""
Figure 6: VP states and Anderson disorder at the junction (data: base-code/05_junctions-disorder.py and, for the
clean VP gaps, base-code/03_junction-spectra.py). All quantities are averaged over disorder realizations, and the
same realizations are used for the three junctions.

(a)-(c) Density of states per row projected on the junction region (|x - x0| < 8) for increasing disorder W. In
        the clean junction only the two chiral modes live inside the VP gap (dotted lines: +-Delta_VP); disorder
        pulls states into it, earlier and more for the smoother junctions.
(d) Compensated information along the junction, l^2 i / alpha, for the abrupt junction (thin) and the w = 6
    junction (thick). The abrupt junction keeps the value 2 of the two co-propagating chiral modes; the smooth one
    acquires extra information at large scales as W grows.
(e) Change of the information along the junction caused by the disorder at a fixed scale, <i>_W - i_{W=0}, for
    the three junctions: the smoother the junction, the larger the change.
(f) Extra information of the w = 6 junction with respect to the abrupt one, <i_{w=6} - i_abrupt>. Clean: decays as
    exp(-2 Delta_VP l) (dashed). With disorder it decays more slowly and extends to larger scales.
"""

#%% Modules setup

# Math
import numpy as np

# Plotting
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# Modules
from modules.functions import *
from modules.plotting import set_style, panel_label, fontsize_inset, color_teal


#%% Loading data
data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
fig_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figures')
file_list = ['05_junctions-disorder.h5', '03_junction-spectra.h5']
data_dict = load_my_data(file_list, data_dir)
disorder, spectra = data_dict[file_list[0]], data_dict[file_list[1]]

params = disorder['Parameters']
width_list, W_list = params['width_list'], params['W_list']
bins = params['energy_bins']
energy = 0.5 * (bins[1:] + bins[:-1])
sim = {W: disorder['Simulation'][f'W={W}'] for W in W_list}
gaps_VP = {w: spectra['Simulation'][f'width={w}']['gaps_lattice'][1:] for w in width_list}
alpha = 1 / (6 * np.log(2))


def mean_and_error(samples):
    """ Average over disorder realizations (first axis) and its standard error."""
    samples = np.atleast_2d(samples)
    error = np.std(samples, axis=0) / np.sqrt(len(samples)) if len(samples) > 1 else np.zeros(samples.shape[1])
    return np.mean(samples, axis=0), error


i_junction = {(W, w): mean_and_error(sim[W][f'width={w}']['i_junction']) for W in W_list for w in width_list}
l = np.arange(len(i_junction[(0., 0.)][0]))


#%% Figure
set_style()
colors_W = {0.: 'k', 1.: '#b4a7d6', 2.: '#8e6cc9', 3.: '#4b1f8f'}
labels_W = {W: rf'$W={W:g}$' for W in W_list}
colors_width = {0.: 'k', 3.: color_teal, 6.: '#f08c00'}
titles = {0.: 'abrupt', 3.: r'$w=3$', 6.: r'$w=6$'}

fig = plt.figure(figsize=(7, 5.0))
gs = GridSpec(2, 3, figure=fig, wspace=0.38, hspace=0.42, left=0.08, right=0.985, top=0.94, bottom=0.09)

# (a)-(c) Density of states at the junction
for i, w in enumerate(width_list):
    ax = fig.add_subplot(gs[0, i])
    for W in W_list:
        dos, _ = mean_and_error(sim[W][f'width={w}']['dos_junction'])
        ax.plot(energy, dos, color=colors_W[W], lw=0.9 if W > 0 else 0.7, ls='-' if W > 0 else ':',
                label=labels_W[W])
    for gap in gaps_VP[w][:1]:
        for sign in [-1, 1]:
            ax.axvline(sign * gap, color=colors_width[w], lw=0.7, ls='--')
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(0, 8)
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([0, 2, 4, 6, 8] if i == 0 else [0, 2, 4, 6, 8])
    if i > 0:
        ax.set_yticklabels([])
    ax.set_xlabel('$E$', labelpad=0)
    if i == 0:
        ax.set_ylabel(r'DOS at the junction', labelpad=2)
        ax.legend(loc='upper center', fontsize=fontsize_inset - 1, ncol=1, handlelength=1.4, labelspacing=0.15,
                  borderaxespad=0.3)
    ax.set_title(titles[w] + (' (no VP states)' if len(gaps_VP[w]) == 0 else ''), fontsize=10, pad=3)
    if len(gaps_VP[w]) > 0:
        ax.text(0.5, 0.6, r'$\pm\Delta_{\rm VP}$', transform=ax.transAxes, ha='center', va='top',
                fontsize=fontsize_inset, color=colors_width[w])
    panel_label(ax, f'({"abc"[i]})', x=0.03, y=0.97)

# (d) Compensated information along the junction
ax = fig.add_subplot(gs[1, 0])
ax.axhline(2, color='0.4', lw=0.6, ls='-.')
for W in W_list:
    for w, lw, ms in [(0., 0.7, 0), (6., 1.2, 2)]:
        mean, error = i_junction[(W, w)]
        ls = ':' if W == 0 else '-'
        ax.plot(l[1:], (l ** 2 * mean / alpha)[1:], color=colors_W[W], lw=lw, ls=ls, marker='o', ms=ms)
        ax.fill_between(l[1:], (l ** 2 * (mean - error) / alpha)[1:], (l ** 2 * (mean + error) / alpha)[1:],
                        color=colors_W[W], alpha=0.2, lw=0)
ax.text(19.5, 2.82, r'$w=6$', fontsize=fontsize_inset, ha='right', va='bottom')
ax.text(19.5, 1.9, 'abrupt', fontsize=fontsize_inset, ha='right', va='top')
ax.set_xlim(2, 20)
ax.set_ylim(1.5, 4.5)
ax.set_xticks([5, 10, 15, 20])
ax.set_xlabel(r'$\ell_y$', labelpad=0)
ax.set_ylabel(r'$\ell_y^2\,\langle\bar{i}^{\ell_y}_{\rm junction}\rangle/\alpha$')
panel_label(ax, '(d)', x=0.03, y=0.97, bbox=dict(facecolor='white', edgecolor='none', pad=0.5))

# (e) Change of the junction information caused by the disorder, at fixed scales
ax = fig.add_subplot(gs[1, 1])
W_dis = [W for W in W_list if W > 0]
for w in width_list:
    for l0, marker, ls in [(4, 'o', '-'), (10, 's', '--')]:
        clean = i_junction[(0., w)][0][l0]
        change = np.array([i_junction[(W, w)][0][l0] - clean for W in W_dis])
        error = np.array([i_junction[(W, w)][1][l0] for W in W_dis])
        ax.errorbar(W_dis, change, yerr=error, color=colors_width[w], marker=marker, ms=3, lw=0.9, ls=ls,
                    capsize=1.5, elinewidth=0.6, label=titles[w] if l0 == 4 else None)
ax.set_yscale('log')
ax.set_xlim(0.7, 3.3)
ax.set_xticks([1, 2, 3])
ax.set_ylim(2e-6, 0.1)
ax.set_xlabel('$W$', labelpad=0)
ax.set_ylabel(r'$\langle\bar{i}^{\ell_y}\rangle_W - \bar{i}^{\ell_y}_{W=0}$ (junction)')
ax.text(1.0, 6e-3, r'$\ell_y=4$', fontsize=fontsize_inset, ha='left')
ax.text(1.45, 2.5e-4, r'$\ell_y=10$', fontsize=fontsize_inset, ha='left')
ax.legend(loc='lower right', fontsize=fontsize_inset - 1, handlelength=1.4, labelspacing=0.2, borderaxespad=0.2)
panel_label(ax, '(e)', x=0.03, y=0.97)

# (f) Extra information of the w = 6 junction with respect to the abrupt one
ax = fig.add_subplot(gs[1, 2])
Delta_VP, ref = gaps_VP[6.][0], 4
excess = {W: mean_and_error(sim[W]['width=6.0']['i_junction'] - sim[W]['width=0.0']['i_junction']) for W in W_list}
l_fit = np.arange(2, 21)
ax.semilogy(l_fit, excess[0.][0][ref] * np.exp(-2 * Delta_VP * (l_fit - ref)), color='0.4', lw=0.7, ls='--',
            label=r'$\propto e^{-2\Delta_{\rm VP}\ell_y}$')
for W in W_list:
    mean, error = excess[W]
    keep = (l >= 1) & (l <= 20) & (mean > 0)
    ax.errorbar(l[keep], mean[keep], yerr=error[keep], color=colors_W[W], marker='o', ms=2.2, lw=0.8,
                ls=':' if W == 0 else '-', capsize=1, elinewidth=0.5, label=labels_W[W])
ax.set_xlim(0, 20.5)
ax.set_ylim(1e-7, 1)
ax.set_yticks([1e-6, 1e-4, 1e-2, 1])
ax.set_xlabel(r'$\ell_y$', labelpad=0)
ax.set_ylabel(r'$\langle\bar{i}^{\ell_y}_{w=6}-\bar{i}^{\ell_y}_{\rm abrupt}\rangle$')
ax.legend(loc='upper right', fontsize=fontsize_inset - 1, handlelength=1.4, labelspacing=0.2, borderaxespad=0.2)
panel_label(ax, '(f)', x=0.03, y=0.97, bbox=dict(facecolor='white', edgecolor='none', pad=0.5))

fig.savefig(os.path.join(fig_dir, 'fig6-VP-disorder.pdf'))
plt.show()

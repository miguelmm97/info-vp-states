"""
Figure 9: information along a C = -1 stripe in a C = +1 background with Anderson disorder, Fermi level at E = 0
(M0 = 0.8; data: base-code/09_stripes-disorder.py, clean gaps from base-code/08_stripe-spectra.py).

Rows: junction width (abrupt, w = 3, w = 6). Columns 1-3: stripe width d = 4, 8, 12. Each panel shows the compensated
information l^2 <i> / alpha along a strip covering the whole stripe, for increasing disorder W. Gray line: clean
abrupt d = 12 stripe, whose hybridization gaps (< 6e-4) are invisible at these scales, i.e. the reference for 4
decoupled channels including the finite-size uptick of the L = 32 strip. Dotted vertical lines: hybridization
lengths 1 / Delta of the clean stripe (Delta_0 and Delta_pi, the gaps of the ky ~ 0 and ky ~ pi pairs) that fall
inside the window. Inset: mass profile M(x).
Last column: effective number of channels at large scales, N_eff = 4 <l^2 i>_{20-28} / <l^2 i>_{20-28, ref}.
"""

#%% Modules setup

# Math
import numpy as np

# Plotting
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

# Modules
from modules.functions import *
from modules.plotting import set_style, panel_label, fontsize_inset


#%% Loading data
data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
fig_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figures')
file_list = ['09_stripes-disorder.h5', '08_stripe-spectra.h5']
data_dict = load_my_data(file_list, data_dir)
disorder, spectra = data_dict[file_list[0]], data_dict[file_list[1]]

params = disorder['Parameters']
width_list, d_list, W_list = params['width_list'], params['d_list'], params['W_list']
Nx, xc, M0 = params['Nx'], params['xc'], params['M0']
sim = {W: disorder['Simulation'][f'W={W}'] for W in W_list}
alpha = 1 / (6 * np.log(2))
l_large = (20, 28)

d_spectra = list(spectra['Parameters']['d_list'])
gaps = {(w, d): [spectra['Simulation'][f'width={w}'][f'gaps_{v}'][d_spectra.index(d)] for v in ['0', 'pi']]
        for w in width_list for d in d_list}

for W in W_list:
    marker = sim[W]['reference']['bulk_marker']
    print(f'W = {W}: bulk marker of the background {np.mean(marker):.3f} (min {np.min(marker):.3f})')


def mean_and_error(samples):
    """ Average over disorder realizations (first axis) and its standard error."""
    samples = np.atleast_2d(samples)
    error = np.std(samples, axis=0) / np.sqrt(len(samples)) if len(samples) > 1 else np.zeros(samples.shape[1])
    return np.mean(samples, axis=0), error


def compensated_samples(W, w, d):
    """ l^2 i / alpha for each realization (rows)."""
    samples = sim[W][f'width={w}'][f'd={d}']['i_stripe']
    l = np.arange(samples.shape[1])
    return l, l ** 2 * samples / alpha


def large_scales(W, w, d):
    """ l^2 i / alpha averaged over l_large, for each realization."""
    l, samples = compensated_samples(W, w, d)
    k = (l >= l_large[0]) & (l <= l_large[1])
    return np.mean(samples[:, k], axis=1)


l_ref, reference = compensated_samples(0., 0., 12)
reference_large = large_scales(0., 0., 12)[0]
print(f'Reference (clean abrupt d = 12) at l = {l_large[0]}-{l_large[1]}: {reference_large:.2f}')


#%% Figure
set_style()
colors_W = {0.: 'k', 1.: '#b4a7d6', 2.: '#8e6cc9', 3.: '#4b1f8f'}
labels_W = {W: (rf'$W={W:g}$' if W > 0 else 'clean') for W in W_list}
colors_d = {4: '#a1d99b', 8: '#41ab5d', 12: '#00441b'}
titles = {0.: 'abrupt', 3.: r'$w=3$', 6.: r'$w=6$'}
color_ref = '0.6'

fig = plt.figure(figsize=(7.2, 6.6))
gs = GridSpec(3, 4, figure=fig, width_ratios=[1, 1, 1, 1.05], wspace=0.12, hspace=0.3, left=0.085, right=0.935,
              top=0.915, bottom=0.07)
letters = iter('abcdefghijkl')

for row, w in enumerate(width_list):
    for col, d in enumerate(d_list):
        ax = fig.add_subplot(gs[row, col])
        ax.plot(l_ref[2:], reference[0, 2:], color=color_ref, lw=1.6, zorder=1)
        for W in W_list:
            l, samples = compensated_samples(W, w, d)
            mean, error = mean_and_error(samples)
            keep = l >= 2
            ax.plot(l[keep], mean[keep], color=colors_W[W], lw=1.1, ls=':' if W == 0 else '-', zorder=3)
            ax.fill_between(l[keep], (mean - error)[keep], (mean + error)[keep], color=colors_W[W], alpha=0.2, lw=0,
                            zorder=2)
        ax.axvspan(*l_large, color='0.92', lw=0, zorder=0)

        # Hybridization lengths of the clean stripe inside the window (merged when the two valleys coincide)
        lengths = sorted(1 / g for g in gaps[(w, d)] if 2 <= 1 / g <= l[-1])
        if len(lengths) == 2 and lengths[1] / lengths[0] < 1.3:
            lengths = [np.mean(lengths)]
        for length in lengths:
            ax.axvline(length, ymax=0.6, color='0.3', lw=0.8, ls=(0, (1, 1.5)), zorder=1)
            if length > 4:
                ax.text(length + 0.6, 0.15, r'$1/\Delta$', ha='left', va='bottom', fontsize=fontsize_inset - 1,
                        color='0.3')

        ax.set_xlim(2, l[-1])
        ax.set_ylim(0, 8)
        ax.set_xticks([10, 20, 30])
        if col > 0:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel(titles[w] + '\n' + r'$\ell_y^2\,\langle\bar{i}^{\ell_y}_{\rm stripe}\rangle/\alpha$')
        if row == len(width_list) - 1:
            ax.set_xlabel(r'$\ell_y$', labelpad=0)
        else:
            ax.set_xticklabels([])
        if row == 0:
            ax.set_title(rf'$d={d}$', fontsize=10, pad=3)
        panel_label(ax, f'({next(letters)})', x=0.03, y=0.97, bbox=dict(facecolor='white', edgecolor='none', pad=0.5))

        # Inset: mass profile
        ax_M = ax.inset_axes([0.55, 0.7, 0.42, 0.26])
        ax_M.axhline(0, color='0.7', lw=0.4)
        ax_M.plot(np.arange(Nx), sim[0.][f'width={w}'][f'd={d}']['mass'], color='k', lw=0.8)
        ax_M.set_xlim(-1, Nx)
        ax_M.set_ylim(-1.3 * M0, 1.3 * M0)
        ax_M.set_xticks([])
        ax_M.set_yticks([])
        ax_M.text(0.04, 0.95, '$M(x)$', transform=ax_M.transAxes, ha='left', va='top', fontsize=fontsize_inset - 2)
        for spine in ax_M.spines.values():
            spine.set_linewidth(0.4)

    # Last column: effective number of channels at large scales vs W
    ax = fig.add_subplot(gs[row, 3])
    for n in [2, 4]:
        ax.axhline(n, color='0.4', lw=0.6, ls='--')
    for d in d_list:
        values, errors = [], []
        for W in W_list:
            mean, error = mean_and_error(4 * large_scales(W, w, d)[:, None] / reference_large)
            values.append(mean[0])
            errors.append(error[0])
        ax.errorbar(W_list, values, yerr=errors, color=colors_d[d], marker='o', ms=3, lw=1, capsize=1.5,
                    elinewidth=0.6, label=rf'$d={d}$')
    ax.set_xlim(-0.2, W_list[-1] + 0.2)
    ax.set_xticks(W_list)
    ax.set_ylim(0, 6)
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position('right')
    ax.set_ylabel(r'$N_{\rm eff}=4\,\langle\bar{i}\rangle/\bar{i}_{\rm ref}$', labelpad=2)
    if row == len(width_list) - 1:
        ax.set_xlabel('$W$', labelpad=0)
    else:
        ax.set_xticklabels([])
    if row == 0:
        ax.set_title(rf'channels at $\ell_y={l_large[0]}$-${l_large[1]}$', fontsize=10, pad=3)
        ax.legend(loc='lower right', fontsize=fontsize_inset - 1, handlelength=1.4, labelspacing=0.15,
                  borderaxespad=0.3)
    panel_label(ax, f'({next(letters)})', x=0.03, y=0.97)

handles = [Line2D([], [], color=colors_W[W], lw=1.1, ls=':' if W == 0 else '-', label=labels_W[W]) for W in W_list]
handles.append(Line2D([], [], color=color_ref, lw=1.6, label=r'4 decoupled channels (clean abrupt, $d=12$)'))
fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 1.0), ncol=5, fontsize=fontsize_inset,
           handlelength=1.6, columnspacing=1.2, frameon=False)

fig.savefig(os.path.join(fig_dir, 'fig9-stripes-disorder.pdf'))
plt.show()

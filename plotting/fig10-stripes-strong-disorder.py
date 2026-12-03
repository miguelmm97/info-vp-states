"""
Figure 10: hybridized stripes at stronger disorder, Fermi level at E = 0 (M0 = 0.8; data:
base-code/10_stripes-strong-disorder.py; reference and W <= 3 cross-check from base-code/09_stripes-disorder.py; clean
gaps from base-code/08_stripe-spectra.py).

(a)-(d) Compensated information l^2 <i> / alpha along the stripe for W = 0-6, for the abrupt stripes with d = 4, 6
        (ky ~ 0 pair gapped) and the w = 6 stripes with d = 8, 10 (both pairs gapped). Gray: 4 decoupled channels
        (clean abrupt d = 12 stripe of Fig. 9). Dotted vertical lines: 1 / Delta of the clean stripe.
(e) Effective number of channels at l = 20-28, N_eff = 4 <l^2 i> / <l^2 i>_ref, vs W. Open symbols: the same
    stripes in Fig. 9 (independent realizations). Gray crosses: the same quantity for the uniform C = +1 background
    with the same disorder, along the strip of the abrupt d = 4 stripe (information coming from the bulk alone).
(f) Bulk Chern marker of the background vs W.
(g) Density of states at |E| < 0.1 projected on the stripe.
"""

#%% Modules setup

# Math
import numpy as np

# Plotting
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D

# Modules
from modules.functions import *
from modules.plotting import set_style, panel_label, fontsize_inset


#%% Loading data
data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
fig_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figures')
file_list = ['10_stripes-strong-disorder.h5', '09_stripes-disorder.h5', '08_stripe-spectra.h5']
data_dict = load_my_data(file_list, data_dir)
strong, weak, spectra = (data_dict[file] for file in file_list)

params = strong['Parameters']
stripes = [(float(w), int(d)) for w, d in params['stripes']]
W_list, d_list = params['W_list'], params['d_list']
sim = {W: strong['Simulation'][f'W={W}'] for W in W_list}
sim_weak = {W: weak['Simulation'][f'W={W}'] for W in weak['Parameters']['W_list']}
bins = params['energy_bins']
near_zero = np.abs(0.5 * (bins[1:] + bins[:-1])) < 0.1
alpha = 1 / (6 * np.log(2))
l_large = (20, 28)

d_spectra = list(spectra['Parameters']['d_list'])
gaps = {(w, d): [spectra['Simulation'][f'width={w}'][f'gaps_{v}'][d_spectra.index(d)] for v in ['0', 'pi']]
        for w, d in stripes}


def mean_and_error(samples):
    """ Average over disorder realizations (first axis) and its standard error."""
    samples = np.atleast_2d(samples)
    error = np.std(samples, axis=0) / np.sqrt(len(samples)) if len(samples) > 1 else np.zeros(samples.shape[1])
    return np.mean(samples, axis=0), error


def compensated(samples):
    """ l^2 i / alpha for each realization (rows)."""
    l = np.arange(samples.shape[1])
    return l, l ** 2 * samples / alpha


def large_scales(samples):
    """ l^2 i / alpha averaged over l_large, for each realization."""
    l, comp = compensated(samples)
    k = (l >= l_large[0]) & (l <= l_large[1])
    return np.mean(comp[:, k], axis=1)


l_ref, reference = compensated(sim_weak[0.]['width=0.0']['d=12']['i_stripe'])
reference_large = large_scales(sim_weak[0.]['width=0.0']['d=12']['i_stripe'])[0]


def channels(samples):
    """ N_eff = 4 <l^2 i>_large / <l^2 i>_large,ref: mean and standard error over realizations."""
    mean, error = mean_and_error(4 * large_scales(samples)[:, None] / reference_large)
    return mean[0], error[0]


for W in W_list:
    marker = sim[W]['reference']['bulk_marker']
    line = ', '.join(f'{"abrupt" if w == 0 else f"w={w:g}"} d={d}: {channels(sim[W][f"width={w}"][f"d={d}"]["i_stripe"])[0]:.2f}'
                     for w, d in stripes)
    print(f'W = {W:g}: bulk marker {np.mean(marker):.3f} (min {np.min(marker):.3f}) | N_eff {line} | background '
          f'{channels(sim[W]["reference"][f"i_strip_d={d_list[0]}"])[0]:.2f}')


#%% Figure
set_style()
colors_W = {0.: 'k', 1.: '#b4a7d6', 2.: '#8e6cc9', 3.: '#4b1f8f', 4.: '#d6336c', 5.: '#f76707', 6.: '#fab005'}
labels_W = {W: (rf'$W={W:g}$' if W > 0 else 'clean') for W in colors_W}
colors_stripe = {(0., 4): 'k', (0., 6): '0.55', (6., 8): '#f08c00', (6., 10): '#ffc078'}
labels_stripe = {(w, d): ('abrupt' if w == 0 else rf'$w={w:g}$') + rf', $d={d}$' for w, d in stripes}
color_ref = '0.6'

fig = plt.figure(figsize=(7.2, 5.4))
gs = GridSpec(2, 1, figure=fig, height_ratios=[1, 1], hspace=0.5, left=0.08, right=0.985, top=0.9, bottom=0.085)
gs_top = GridSpecFromSubplotSpec(1, 4, subplot_spec=gs[0], wspace=0.08)
gs_bottom = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[1], wspace=0.38)
letters = iter('abcdefg')

# (a)-(d) Information along the stripes
for i, (w, d) in enumerate(stripes):
    ax = fig.add_subplot(gs_top[i])
    ax.plot(l_ref[2:], reference[0, 2:], color=color_ref, lw=1.6, zorder=1)
    for W in W_list:
        l, comp = compensated(sim[W][f'width={w}'][f'd={d}']['i_stripe'])
        mean, error = mean_and_error(comp)
        keep = l >= 2
        ax.plot(l[keep], mean[keep], color=colors_W[W], lw=1.1, ls=':' if W == 0 else '-', zorder=3)
        ax.fill_between(l[keep], (mean - error)[keep], (mean + error)[keep], color=colors_W[W], alpha=0.2, lw=0,
                        zorder=2)
    ax.axvspan(*l_large, color='0.92', lw=0, zorder=0)
    for length in sorted(1 / g for g in gaps[(w, d)] if 2 <= 1 / g <= l[-1]):
        ax.axvline(length, ymax=0.6, color='0.3', lw=0.8, ls=(0, (1, 1.5)), zorder=1)
    ax.set_xlim(2, l[-1])
    ax.set_ylim(0, 8)
    ax.set_xticks([10, 20, 30])
    ax.set_xlabel(r'$\ell_y$', labelpad=0)
    if i == 0:
        ax.set_ylabel(r'$\ell_y^2\,\langle\bar{i}^{\ell_y}_{\rm stripe}\rangle/\alpha$')
    else:
        ax.set_yticklabels([])
    ax.set_title(labels_stripe[(w, d)], fontsize=10, pad=3)
    panel_label(ax, f'({next(letters)})', x=0.03, y=0.97, bbox=dict(facecolor='white', edgecolor='none', pad=0.5))

handles = [Line2D([], [], color=colors_W[W], lw=1.1, ls=':' if W == 0 else '-', label=labels_W[W]) for W in W_list]
handles.append(Line2D([], [], color=color_ref, lw=1.6, label='4 decoupled channels'))
fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 1.0), ncol=len(handles),
           fontsize=fontsize_inset, handlelength=1.6, columnspacing=1.0, frameon=False)

# (e) Effective number of channels at large scales
ax = fig.add_subplot(gs_bottom[0])
for n in [2, 4]:
    ax.axhline(n, color='0.4', lw=0.6, ls='--')
top = 6
for w, d in stripes:
    values = np.array([channels(sim[W][f'width={w}'][f'd={d}']['i_stripe']) for W in W_list])
    top = max(top, 1.08 * np.max(values[:, 0] + values[:, 1]))
    ax.errorbar(W_list, values[:, 0], yerr=values[:, 1], color=colors_stripe[(w, d)], marker='o', ms=3, lw=1,
                capsize=1.5, elinewidth=0.6)
    if f'width={w}' in sim_weak[0.] and f'd={d}' in sim_weak[0.][f'width={w}']:
        W_weak = [W for W in sim_weak if W > 0]
        values = np.array([channels(sim_weak[W][f'width={w}'][f'd={d}']['i_stripe']) for W in W_weak])
        ax.errorbar(W_weak, values[:, 0], yerr=values[:, 1], color=colors_stripe[(w, d)], marker='o', ms=3,
                    mfc='white', lw=0, capsize=1.5, elinewidth=0.6)
background = np.array([channels(sim[W]['reference'][f'i_strip_d={d_list[0]}']) for W in W_list])
ax.errorbar(W_list, background[:, 0], yerr=background[:, 1], color='0.5', marker='x', ms=3.5, lw=0.8, ls='--',
            capsize=1.5, elinewidth=0.6)
top = max(top, 1.08 * np.max(background[:, 0] + background[:, 1]))
ax.set_xlim(-0.3, W_list[-1] + 0.3)
ax.set_xticks(np.arange(0, W_list[-1] + 1))
ax.set_ylim(0, top)
ax.set_xlabel('$W$', labelpad=0)
ax.set_ylabel(rf'$N_{{\rm eff}}$ at $\ell_y={l_large[0]}$-${l_large[1]}$', labelpad=1)
panel_label(ax, f'({next(letters)})', x=0.03, y=0.97)
handles = [Line2D([], [], color=colors_stripe[stripe], marker='o', ms=3, lw=1, label=labels_stripe[stripe])
           for stripe in stripes]
handles += [Line2D([], [], color='0.4', marker='o', ms=3, mfc='white', lw=0, label='same stripes, Fig. 9'),
            Line2D([], [], color='0.5', marker='x', ms=3.5, lw=0.8, ls='--', label='background only')]
fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.505), ncol=len(handles),
           fontsize=fontsize_inset - 0.5, handlelength=1.6, columnspacing=0.9, handletextpad=0.4, frameon=False)

# (f) Bulk marker of the background
ax = fig.add_subplot(gs_bottom[1])
ax.axhline(1, color='0.4', lw=0.6, ls='--')
ax.axhline(0, color='0.7', lw=0.5)
values = np.array([[v[0] for v in mean_and_error(sim[W]['reference']['bulk_marker'][:, None])] for W in W_list])
ax.errorbar(W_list, values[:, 0], yerr=values[:, 1], color='#3f6cff', marker='o', ms=3, lw=1, capsize=1.5,
            elinewidth=0.6)
ax.set_xlim(-0.3, W_list[-1] + 0.3)
ax.set_xticks(np.arange(0, W_list[-1] + 1))
ax.set_ylim(-0.1, 1.2)
ax.set_xlabel('$W$', labelpad=0)
ax.set_ylabel(r'bulk marker of the background', labelpad=1)
panel_label(ax, f'({next(letters)})', x=0.03, y=0.97)

# (g) Density of states at E ~ 0 on the stripe
ax = fig.add_subplot(gs_bottom[2])
ax.axhline(4 / (2 * np.pi), color='0.4', lw=0.6, ls='--')
ax.text(W_list[-1] + 0.2, 4 / (2 * np.pi) - 0.05, r'$4/2\pi$', ha='right', va='top', fontsize=fontsize_inset - 1)
for w, d in stripes:
    values = np.array([[v[0] for v in mean_and_error(
        np.mean(sim[W][f'width={w}'][f'd={d}']['dos_stripe'][:, near_zero], axis=1)[:, None])] for W in W_list])
    ax.errorbar(W_list, values[:, 0], yerr=values[:, 1], color=colors_stripe[(w, d)], marker='o', ms=3, lw=1,
                capsize=1.5, elinewidth=0.6)
ax.set_xlim(-0.3, W_list[-1] + 0.3)
ax.set_xticks(np.arange(0, W_list[-1] + 1))
ax.set_ylim(bottom=0)
ax.set_xlabel('$W$', labelpad=0)
ax.set_ylabel(r'stripe DOS per row, $|E|<0.1$', labelpad=1)
panel_label(ax, f'({next(letters)})', x=0.03, y=0.97)

fig.savefig(os.path.join(fig_dir, 'fig10-stripes-strong-disorder.pdf'))
plt.show()

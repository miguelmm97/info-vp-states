"""
Figure 7: information along the junction with the Fermi level inside the VP gap or inside the first VP band, with
Anderson disorder (data: base-code/07_junctions-fermi-level.py and, for the bands, base-code/03_junction-spectra.py).

(a) Bands of the w = 6 junction (ribbon), colored by where the states sit, with the two Fermi levels.
(b) Compensated information l^2 <i> / alpha along the junction with Ef in the first VP band, for the w = 6 junction
    (thick) and the abrupt one (thin). Clean: the two chiral modes and the two counter-propagating VP pairs give
    c_L + c_R = 6 (measured: ~7). With disorder the VP pairs localize and the information drops to the value 2 of
    the chiral modes, and below it for W >= 2.
(c) Same with Ef = 0, inside the VP gap: only the chiral modes cross the Fermi level. Disorder adds information at
    intermediate scales (states pulled into the VP gap), which for W = 3 survives up to l ~ 30.
(d) Fraction of the clean VP information that survives the disorder, with Delta i = i_{w=6} - i_abrupt at Ef in the
    first VP band. Triangles: scale l_1/2 where it drops to one half. It becomes negative at large scales: there the
    w = 6 junction carries less information than the abrupt one with the same disorder.
The largest scales (l > 40, close to the strip length 48) are not shown.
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
from modules.plotting import set_style, panel_label, fontsize_inset, color_blue, color_red


#%% Loading data
data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
fig_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figures')
file_list = ['07_junctions-fermi-level.h5', '03_junction-spectra.h5']
data_dict = load_my_data(file_list, data_dir)
fermi, spectra = data_dict[file_list[0]], data_dict[file_list[1]]

params = fermi['Parameters']
W_list, Ef_list = params['W_list'], params['Ef_list']
sim = {W: fermi['Simulation'][f'W={W}'] for W in W_list}
alpha = 1 / (6 * np.log(2))
Ef_gap, Ef_band = Ef_list[0], Ef_list[1]
l_max = 40

bands = spectra['Simulation']['width=6.0']
ky = spectra['Simulation']['ky']
Nx_ribbon, x0_ribbon = spectra['Parameters']['Nx'], spectra['Parameters']['x0']


def mean_and_error(samples):
    """ Average over disorder realizations (first axis) and its standard error."""
    samples = np.atleast_2d(samples)
    error = np.std(samples, axis=0) / np.sqrt(len(samples)) if len(samples) > 1 else np.zeros(samples.shape[1])
    return np.mean(samples, axis=0), error


def compensated(W, width, Ef):
    mean, error = mean_and_error(sim[W][f'width={width}'][f'i_junction_Ef={Ef}'])
    l = np.arange(len(mean))
    return l, l ** 2 * mean / alpha, l ** 2 * error / alpha


# Fraction of the clean VP information that survives the disorder at Ef in the band, and the scale where it halves
vp = {W: mean_and_error(sim[W]['width=6.0'][f'i_junction_Ef={Ef_band}'] -
                        sim[W]['width=0.0'][f'i_junction_Ef={Ef_band}']) for W in W_list}
l = np.arange(len(vp[0.][0]))
scales = (l >= 2) & (l <= l_max)
fraction = {W: (vp[W][0][scales] / vp[0.][0][scales], vp[W][1][scales] / vp[0.][0][scales]) for W in W_list}
l_half = {}
for W in W_list:
    f = fraction[W][0]
    below = np.where(f < 0.5)[0]
    if len(below) == 0:
        continue
    k = below[0]
    l_half[W] = l[scales][0] if k == 0 else l[scales][k - 1] + (f[k - 1] - 0.5) / (f[k - 1] - f[k])
    print(f'W = {W}: the VP information drops to one half of the clean one at l = {l_half[W]:.1f}')


#%% Figure
set_style()
colors_W = {0.: 'k', 1.: '#b4a7d6', 2.: '#8e6cc9', 3.: '#4b1f8f'}
labels_W = {W: (rf'$W={W:g}$' if W > 0 else 'clean') for W in W_list}

fig = plt.figure(figsize=(7, 5.0))
gs = GridSpec(2, 2, figure=fig, wspace=0.28, hspace=0.38, left=0.08, right=0.985, top=0.95, bottom=0.09)

# (a) Bands of the w = 6 junction and the two Fermi levels
ax = fig.add_subplot(gs[0, 0])
E, xm, xs = bands['energy'], bands['x_mean'], bands['x_spread']
left, right = (xm < 3) & (xs < 3), (xm > Nx_ribbon - 4) & (xs < 3)
junction = (np.abs(xm - x0_ribbon) < 3) & (xs < 3 + 0.6 * 6)
K = np.repeat(ky[:, None], E.shape[1], axis=1)
for group, color, s in [(~(left | right | junction), '0.8', 0.3), (left | right, color_blue, 0.7),
                        (junction, color_red, 0.7)]:
    ax.scatter(K[group] / np.pi, E[group], color=color, s=s, lw=0, rasterized=True)
for Ef, text in [(Ef_gap, r'$E_F=0$: VP gap'), (Ef_band, rf'$E_F={Ef_band:g}$: first VP band')]:
    ax.axhline(Ef, color='k', lw=0.7, ls='--')
    ax.text(0.02, Ef + 0.04, text, transform=ax.get_yaxis_transform(), fontsize=fontsize_inset, va='bottom',
            bbox=dict(facecolor='white', edgecolor='none', pad=0.3))
ax.set_xlim(-1, 1)
ax.set_ylim(-1.2, 1.2)
ax.set_xticks([-1, 0, 1])
ax.set_xlabel(r'$k_y/\pi$', labelpad=0)
ax.set_ylabel('$E$', labelpad=0)
ax.set_title(r'$w=6$ junction', fontsize=10, pad=3)
handles = [Line2D([], [], color=c, marker='o', ms=3, lw=0, label=n) for n, c in
           [('bulk', '0.8'), ('edges', color_blue), ('junction', color_red)]]
ax.legend(handles=handles, loc='lower right', fontsize=fontsize_inset - 1, handletextpad=0.1, labelspacing=0.15,
          borderaxespad=0.2, frameon=True, framealpha=0.9, edgecolor='none')
panel_label(ax, '(a)', x=0.03, y=0.97, bbox=dict(facecolor='white', edgecolor='none', pad=0.5))

# (b), (c) Compensated information along the junction at the two Fermi levels
for panel, Ef, position, ylim in [('(b)', Ef_band, gs[0, 1], (0, 14)), ('(c)', Ef_gap, gs[1, 0], (1.6, 3.4))]:
    ax = fig.add_subplot(position)
    ax.axhline(2, color='0.4', lw=0.6, ls='-.')
    if Ef == Ef_band:
        ax.axhline(6, color='0.4', lw=0.6, ls='--')
    for W in W_list:
        l, mean, error = compensated(W, 6., Ef)
        keep = (l >= 1) & (l <= l_max)
        ax.plot(l[keep], mean[keep], color=colors_W[W], lw=1.2, ls=':' if W == 0 else '-')
        ax.fill_between(l[keep], (mean - error)[keep], (mean + error)[keep], color=colors_W[W], alpha=0.2, lw=0)
        l, mean, _ = compensated(W, 0., Ef)
        ax.plot(l[keep], mean[keep], color=colors_W[W], lw=0.5, ls=':' if W == 0 else '-')
    ax.set_xlim(2, l_max)
    ax.set_ylim(*ylim)
    ax.set_xlabel(r'$\ell_y$', labelpad=0)
    ax.set_ylabel(r'$\ell_y^2\,\langle\bar{i}^{\ell_y}_{\rm junction}\rangle/\alpha$')
    ax.set_title(rf'$E_F={Ef_band:g}$ (first VP band)' if Ef == Ef_band else r'$E_F=0$ (VP gap)', fontsize=10, pad=3)
    if Ef == Ef_band:
        handles = [Line2D([], [], color=colors_W[W], lw=1.2, ls=':' if W == 0 else '-', label=labels_W[W])
                   for W in W_list]
        handles += [Line2D([], [], color='0.4', lw=1.2, label=r'$w=6$'),
                    Line2D([], [], color='0.4', lw=0.5, label='abrupt'),
                    Line2D([], [], color='0.4', lw=0.6, ls='--', label=r'$c_L+c_R=6$'),
                    Line2D([], [], color='0.4', lw=0.6, ls='-.', label=r'$c_L+c_R=2$')]
        ax.legend(handles=handles, loc='upper right', ncol=2, fontsize=fontsize_inset - 1, handlelength=1.6,
                  labelspacing=0.2, columnspacing=1, borderaxespad=0.2)
    else:
        ax.text(0.98, 1.95, r'$2$ chiral modes', transform=ax.get_yaxis_transform(), ha='right', va='top',
                fontsize=fontsize_inset)
    panel_label(ax, panel, x=0.03, y=0.97, bbox=dict(facecolor='white', edgecolor='none', pad=0.5))

# (d) Fraction of the clean VP information that survives the disorder
ax = fig.add_subplot(gs[1, 1])
ax.axhline(0, color='0.4', lw=0.6)
ax.axhline(0.5, color='0.4', lw=0.5, ls='--')
ax.axhline(1, color='k', lw=1.1, ls=':', label='clean')
for W in W_list[1:]:
    mean, error = fraction[W]
    half = (r'\leq 2' if l_half[W] <= 2 else rf'\approx {l_half[W]:.0f}') if W in l_half else rf'> {l_max}'
    ax.plot(l[scales], mean, color=colors_W[W], marker='o', ms=2, lw=0.9,
            label=rf'$W={W:g}$, $\ell_{{1/2}}{half}$')
    ax.fill_between(l[scales], mean - error, mean + error, color=colors_W[W], alpha=0.2, lw=0)
    if W in l_half and l_half[W] > 2:
        ax.plot(l_half[W], 0.5, marker='v', ms=5, color=colors_W[W], mec='white', mew=0.5, zorder=5)
ax.set_xlim(2, l_max)
ax.set_ylim(-0.4, 1.6)
ax.set_xlabel(r'$\ell_y$', labelpad=0)
ax.set_ylabel(r'$\langle\Delta\bar{i}^{\ell_y}\rangle_W\,/\,\Delta\bar{i}^{\ell_y}_{\rm clean}$')
ax.set_title(rf'$\Delta\bar{{i}}=\bar{{i}}_{{w=6}}-\bar{{i}}_{{\rm abrupt}}$ at $E_F={Ef_band:g}$', fontsize=10,
             pad=3)
ax.legend(loc='upper right', ncol=2, fontsize=fontsize_inset - 1, handlelength=1.4, labelspacing=0.2,
          columnspacing=0.8, borderaxespad=0.2)
panel_label(ax, '(d)', x=0.03, y=0.97, bbox=dict(facecolor='white', edgecolor='none', pad=0.5))

fig.savefig(os.path.join(fig_dir, 'fig7-VP-fermi-level.pdf'))
plt.show()

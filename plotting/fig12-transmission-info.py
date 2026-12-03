"""
Figure 12: reading the transmission T between the two chiral edge loops of the junction sample from the information
lattice, in three steps (40 x 24, M0 = 1; data: base-code/12_junction-transmission-info.py; explanation:
notes/junction-transmission.pdf).

I(l_x) = sum over l_y and positions of the local information i(l_x, l_y, n_x, n_y) of Figs. 3 and 5: the information
in correlations that span l_x + 1 columns (computed as the 1D information lattice of the columns; the two agree to
1e-9).

(a) Step 1, what I(l_x) contains, for the clean junction and with the loops mixed (mixer, T = 0.5 and 1). l_x <= 18:
    edges inside a domain (and bulk at the smallest scales). l_x = 19-20: each loop seen whole (it spans columns 0-20
    or 19-39), present even when the loops are independent. l_x >= 22 (shaded): blocks that contain both loops
    beyond their common columns, so information there requires correlations between the two domains:
    I_cross = sum_{l_x >= 22} I(l_x).
(b) Step 2, the ruler: I_cross for samples with a known T (clean junction plus a staggered mass V0 (-1)^(x+y) sigma_z
    on the junction columns, T = sin^2(12 V0), checked with kwant). Right axis: the same as a fraction of the edge
    information below the loop size, I_edge = sum_{6 <= l_x < 22} I(l_x). Dashed: example of a reading, a sample with
    I_cross - I_cross^clean = 0.1 has T_info = 0.59.
(c) Step 3, the test: T_info read this way for Anderson-disordered samples (W = 0.5-3, 6 realizations, abrupt and
    w = 6 junctions; I_cross minus its clean value for the same junction) against their transmission T_net computed
    directly (kwant, C = +1 lead | sample | C = -1 lead). Filled: Fermi level between two pairs of edge levels.
    Crosses: Fermi level inside a split pair; the ground state then holds one fermion shared by both loops whose
    partner is empty, which correlates the domains regardless of T.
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
file_list = ['12_junction-transmission-info.h5']
data_dict = load_my_data(file_list, data_dir)
data = data_dict[file_list[0]]

params = data['Parameters']
width_list, W_list, Nx = params['width_list'], params['W_list'], params['Nx']
mixer = data['Simulation']['mixer']
anderson = {(w, W): data['Simulation']['anderson'][f'width={w}'][f'W={W}'] for w in width_list for W in W_list}
l_cross, l_min = 22, 6


def info_per_scale(i_x):
    """ I(l_x) = sum over positions of the 1D local information of the columns (last two axes: l, n)."""
    return np.sum(i_x, axis=-1)


def cross_and_edge(i_x):
    I = info_per_scale(i_x)
    return np.sum(I[..., l_cross:], axis=-1), np.sum(I[..., l_min:l_cross], axis=-1)


def fermi_inside_pair(levels):
    """ levels: 3 edge levels below and 3 above E = 0. The spacings alternate (splitting of a pair, gap between
        pairs); the Fermi level is inside a pair when the spacing at E = 0 is the smaller one."""
    at_fermi = levels[..., 3] - levels[..., 2]
    neighbours = 0.5 * (levels[..., 2] - levels[..., 1] + levels[..., 4] - levels[..., 3])
    return at_fermi < neighbours


T_mix = np.mean(mixer['T_net'], axis=-1)
I_cross_mix, I_edge_mix = cross_and_edge(mixer['i_x'])
dI_mix = I_cross_mix - I_cross_mix[0]
offset = {w: cross_and_edge(anderson[(w, 0.)]['i_x'])[0][0] for w in width_list}


def T_info(dI):
    """ Transmission read from the cross-domain information through the calibration (the ruler)."""
    return np.interp(dI, dI_mix, T_mix)


errors = {True: [], False: []}
for (w, W), sample in anderson.items():
    if W == 0:
        continue
    dI = cross_and_edge(sample['i_x'])[0] - offset[w]
    for inside, error in zip(fermi_inside_pair(sample['levels']), T_info(dI) - np.mean(sample['T_net'], axis=-1)):
        errors[bool(inside)].append(error)
for inside, values in errors.items():
    values = np.array(values)
    print(f'E_F {"inside a pair" if inside else "between pairs"}: {len(values)} samples, T_info - T_net: median '
          f'{np.median(values):+.3f}, mean |.| {np.mean(np.abs(values)):.3f}, |.| < 0.1 in {np.mean(np.abs(values) < 0.1):.0%}')


#%% Figure
set_style()
color_ruler = '#2a9d8f'
colors_T = {0: 'k', 5: '#8e6cc9', 10: '#f08c00'}
colors_width = {0.: 'k', 6.: '#f08c00'}
markers_width = {0.: 'o', 6.: 's'}
labels_width = {0.: 'abrupt', 6.: r'$w=6$'}

fig = plt.figure(figsize=(7.2, 2.7))
gs = GridSpec(1, 3, figure=fig, wspace=0.55, left=0.075, right=0.985, top=0.9, bottom=0.17)

# (a) Step 1: what I(l_x) contains
ax = fig.add_subplot(gs[0])
l = np.arange(Nx)
for k, color in colors_T.items():
    ax.semilogy(l, info_per_scale(mixer['i_x'][k]), color=color, lw=1,
                label='clean, $T=0$' if k == 0 else rf'mixed, $T={T_mix[k]:.1f}$')
ax.axvspan(l_cross, Nx - 1, color='0.92', lw=0, zorder=0)
ax.text(30.5, 1.5, r'between' + '\n' + r'domains:' + '\n' + r'$I_{\rm cross}$', ha='center', va='bottom',
        fontsize=fontsize_inset - 1)
ax.text(9, 1.2, 'edges inside\none domain', ha='center', va='bottom', fontsize=fontsize_inset - 1)
ax.annotate('each loop\nseen whole', xy=(19.5, 0.3), xytext=(12, 2e-3), fontsize=fontsize_inset - 1, ha='center',
            arrowprops=dict(arrowstyle='->', lw=0.6, color='0.3'))
ax.set_xlim(0, Nx - 1)
ax.set_ylim(1e-5, 2e3)
ax.set_xlabel(r'$\ell_x$ (horizontal extent $-1$)', labelpad=0)
ax.set_ylabel(r'$I(\ell_x)=\sum_{\ell_y,n_x,n_y} i$  (bits)', labelpad=1)
ax.legend(loc='lower left', fontsize=fontsize_inset - 1.5, handlelength=1.4, labelspacing=0.1, borderaxespad=0.2)
ax.set_title('1. measure', fontsize=10, pad=3)
panel_label(ax, '(a)', x=0.88, y=0.97)

# (b) Step 2: the ruler
ax = fig.add_subplot(gs[1])
ax.plot(T_mix, dI_mix, color=color_ruler, lw=1.4, marker='^', ms=3)
example = 0.1
ax.plot([0, T_info(example), T_info(example)], [example, example, 0], color='0.4', lw=0.7, ls='--')
ax.text(0.02, example + 0.008, 'measured', fontsize=fontsize_inset - 1.5, va='bottom')
ax.text(T_info(example) + 0.02, 0.01, rf'$T_{{\rm info}}={T_info(example):.2f}$', fontsize=fontsize_inset - 1.5)
ax.text(0.04, 0.27, 'samples with known $T$\n' + r'(mixer, $T=\sin^2 12V_0$)', fontsize=fontsize_inset - 1.5,
        color=color_ruler, va='top')
ax.set_xlim(0, 1)
ax.set_ylim(0, 0.3)
ax.set_xlabel('$T$', labelpad=0)
ax.set_ylabel(r'$I_{\rm cross}-I_{\rm cross}^{\rm clean}$  (bits)', labelpad=1)
I_edge_clean = I_edge_mix[0]
secondary = ax.secondary_yaxis('right', functions=(lambda v: v / I_edge_clean, lambda r: r * I_edge_clean))
secondary.set_ylabel(r'$/\,I_{\rm edge}$', labelpad=1)
secondary.tick_params(labelsize=fontsize_inset - 1)
ax.set_title('2. calibrate', fontsize=10, pad=3)
panel_label(ax, '(b)', x=0.03, y=0.97)

# (c) Step 3: test against the directly computed transmission
ax = fig.add_subplot(gs[2])
ax.plot([0, 1], [0, 1], color=color_ruler, lw=1.2)
for w in width_list:
    for W in W_list[1:]:
        sample = anderson[(w, W)]
        T_net = np.mean(sample['T_net'], axis=-1)
        T_read = T_info(cross_and_edge(sample['i_x'])[0] - offset[w])
        inside = fermi_inside_pair(sample['levels'])
        ax.scatter(T_net[~inside], T_read[~inside], color=colors_width[w], marker=markers_width[w], s=9, lw=0)
        ax.scatter(T_net[inside], T_read[inside], color=colors_width[w], marker='x', s=10, lw=0.7)
handles = [Line2D([], [], color=colors_width[w], marker=markers_width[w], ms=3, lw=0, label=labels_width[w])
           for w in width_list]
handles += [Line2D([], [], color='0.3', marker='x', ms=3.5, lw=0, label=r'$E_F$ inside a pair')]
ax.legend(handles=handles, loc='lower right', fontsize=fontsize_inset - 1.5, handlelength=1, labelspacing=0.1,
          borderaxespad=0.2)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.13)
ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1])
ax.set_xlabel(r'$T_{\rm net}$ (computed directly)', labelpad=0)
ax.set_ylabel(r'$T_{\rm info}$ (read from $I_{\rm cross}$)', labelpad=1)
ax.set_title('3. test (Anderson disorder)', fontsize=10, pad=3)
panel_label(ax, '(c)', x=0.03, y=0.97)

fig.savefig(os.path.join(fig_dir, 'fig12-transmission-info.pdf'))
plt.show()

"""
Transmissions of the junction sample computed with kwant scattering matrices (systems built in qwz_model):

    - domain_transmission: two-terminal transmission between a C = +1 lead and a C = -1 lead attached on both sides of
      the junction sample (qwz_model.QWZ_two_terminal_Kwant). Each lead carries one chiral mode in each direction, so
      this is the probability that a particle going along the edge of one domain ends up on the edge of the other
      one after passing the junction and its two corners: the transmission between the two chiral loops of the
      closed sample.
    - junction_valley_mixing: the junction alone, between clean leads along y (qwz_model.QWZ_scattering_Kwant):
      probability that a junction channel changes valley (ky ~ 0 <-> ky ~ pi) along the junction.
"""

#%% Modules setup

# Math
from numpy import pi
import numpy as np

# Kwant
import kwant


#%% Module

def domain_transmission(fsyst, energies):
    """
    Input:
    fsyst: kwant.system.FiniteSystem -> qwz_model.QWZ_two_terminal_Kwant system
    energies: iterable -> energies (inside the bulk gap)

    Output:
    np.ndarray -> transmission from lead 0 (C = +1) to lead 1 (C = -1) at each energy
    """
    transmissions = []
    for energy in energies:
        S = kwant.smatrix(fsyst, energy)
        if S.num_propagating(0) != 1 or S.num_propagating(1) != 1:
            raise ValueError(f'Expected one chiral mode per lead at E = {energy}.')
        transmissions.append(S.transmission(1, 0))
    return np.array(transmissions)


def junction_valley_mixing(fsyst, energy, x0, distance=6):
    """
    Probability that a junction channel leaves the junction in the other valley, averaged over the two incoming
    channels. The junction channels are the propagating lead modes with most of their weight within distance of x0
    (the outer side edges also sit at ky ~ 0 and pi, so the valley alone does not identify them).

    Input:
    fsyst: kwant.system.FiniteSystem -> qwz_model.QWZ_scattering_Kwant system
    energy: float -> energy (inside the bulk gap)
    x0: float -> position of the junction

    Output:
    float -> valley-mixing probability
    """
    S = kwant.smatrix(fsyst, energy)
    modes = []
    for lead, info in enumerate(S.lead_info):
        cell = fsyst.leads[lead].sites[:fsyst.leads[lead].cell_size]
        xs = np.array([site.pos[0] for site in cell])
        weight = np.sum(np.abs(info.wave_functions.reshape(len(cell), 2, -1)) ** 2, axis=1)
        at_junction = weight[np.abs(xs - x0) < distance].sum(axis=0) / weight.sum(axis=0) > 0.5
        modes.append((info.momenta, at_junction, info.momenta.size // 2))

    for lead_in, lead_out in [(0, 1), (1, 0)]:
        k_in, junction_in, n_in = modes[lead_in]
        k_out, junction_out, n_out = modes[lead_out]
        cols, rows = np.where(junction_in[:n_in])[0], np.where(junction_out[n_out:])[0]
        if len(cols) == 2 and len(rows) == 2:
            transmission = S.submatrix(lead_out, lead_in)[np.ix_(rows, cols)]
            valley_in, valley_out = np.abs(k_in[:n_in][cols]) > pi / 2, np.abs(k_out[n_out:][rows]) > pi / 2
            return np.sum(np.abs(transmission[valley_out[:, None] != valley_in[None, :]]) ** 2) / 2
    raise ValueError('Junction channels not found in the leads.')

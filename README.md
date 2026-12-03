# info-vp-states

Information-lattice signatures of Volkov-Pankratov (VP) states at junctions between Chern insulators.

We build the Qi-Wu-Zhang (QWZ) model on a rectangular sample of the square lattice with kwant, make junctions between
regions with Chern number C = +1 and C = -1 by varying the mass along x, characterize them with the local Chern marker,
and study the ground state with the two-dimensional information lattice of
[arXiv:2512.20793](https://arxiv.org/abs/2512.20793). The problem is non-interacting, so everything follows from the
one-particle density matrix (OPDM) of the Gaussian ground state.

## Setup

    conda env create -f environment.yml
    conda activate vp-info

Scripts are run from the repository root, e.g. `python base-code/01_marker-uniform.py`. The folders `base-code/` and
`plotting/` reach the `modules` package through a `modules` symlink (same convention as in local-markers-2d-Z2).
Tests: `python -m pytest`.

## Layout

- `modules/`
  - `lattice.py`: `Lattice_2d` (square lattice in a rectangular sample, neighbour tree, rectangular site grids) and
    `Lattice_2d_Kwant` (its kwant `SiteFamily`). Adapted from the `AmorphousLattice_2d` classes of local-HOTIs and
    local-markers-2d-Z2. Site `i` sits at `(x, y) = (i % Nx, i // Nx)`.
  - `qwz_model.py`: QWZ Hamiltonian in kwant (`QWZ_Hamiltonian_Kwant`, uniform mass or a mass function `M(x, y)`),
    the ribbon (infinite along y) for band structures, the Bloch Hamiltonian, the junction and stripe mass profiles
    `mass_junction` and `mass_stripe`, the continuum VP gaps `VP_gaps`, the kwant scattering systems
    `QWZ_two_terminal_Kwant` (C = +1 lead | sample | C = -1 lead) and `QWZ_scattering_Kwant` (leads along y), and
    Anderson disorder (`anderson_disorder`, passed to the
    Hamiltonian as an onsite potential `V`).
  - `loop_network.py`: toy model of the two chiral edge loops joined at a node with transmission T (exact OPDM).
  - `transport.py`: transmissions from kwant scattering matrices: `domain_transmission` (between the two chiral loops
    of the junction sample, two-terminal) and `junction_valley_mixing` (the junction alone).
  - `opdm.py`: spectrum, OPDM (projector onto the occupied states), restricted OPDM, local density of states.
  - `topology.py`: local Chern marker (exact diagonalization and KPM versions), bulk average, and the Chern number in
    momentum space (Fukui-Hatsugai-Suzuki).
  - `info_lattice.py`: `GaussianState` (subsystem entropies from the restricted OPDM), `InfoLattice2d` (full 2D
    information lattice on rectangles, same array conventions as the reproduction code of the paper on Zenodo,
    doi:10.5281/zenodo.18713641) with its reduced quantities, and the quasi-1D information along strips (edges and
    interfaces).
  - `plotting.py`, `colorbar_marker.py`: style, colormaps, and the nested plot of the information lattice.
  - `functions.py`, `logging_config.py`: h5 helpers and logging, as in the other repositories.
- `base-code/`: simulations, each saving an `.h5` file in `data/`.
  - `01_marker-uniform.py`: local Chern marker in the uniform phases (check).
  - `02_infolattice-uniform.py`: full information lattice of the uniform phases and information along the edge.
  - `03_junction-spectra.py`: band structure of the junctions (VP states).
  - `04_junctions.py`: marker, full information lattice and information along the edges and the junction.
  - `05_junctions-disorder.py`: the junctions with Anderson disorder (W = 0-3, 10 realizations): information along
    the strips and density of states at the junction.
  - `06_junctions-disorder-lattice.py`: marker and full information lattice of one disordered realization (W = 2, 3).
  - `07_junctions-fermi-level.py`: information along the junction with the Fermi level in the VP gap or in the first
    VP band, clean and disordered (40 x 96 samples).
  - `08_stripe-spectra.py`: band structure of a C = -1 stripe in a C = +1 background (ribbon) and its hybridization
    gaps at ky ~ 0 and ky ~ pi vs the stripe width d (seconds).
  - `09_stripes-disorder.py`: information along the stripe at E_F = 0, d = 4, 8, 12, w = 0, 3, 6, W = 0-3 (4
    realizations), 40 x 64 samples (~70 min).
  - `10_stripes-strong-disorder.py`: hybridized stripes up to W = 6 (written, run stopped before the end: no data).
  - `11_junction-loops-spectra.py`: spectrum of the 40 x 24 junction sample vs W (one disorder pattern scaled by W),
    with the weight of each state on the two domains, the transmission between the loops (spectrum and kwant), and
    maps of the states near E = 0 (~8 min).
  - `12_junction-transmission-info.py`: transmission between the loops (kwant two-terminal, spectrum, junction alone)
    and information along x, for a staggered-mass mixer with known T and for Anderson disorder (~20 min).
  - `13_loop-network-toy.py`: toy model of the two loops, two chiral rings (network model, exact OPDM in closed form)
    joined at a node with transmission T. Part A: |C|^2 and mutual information between a segment before the node and
    the two outgoing edges, for L = 84 (the sample's loops) and L = 2000 (open limit). Part B: the rings on the
    edges of the 40 x 24 sample, I(l_x) as in Fig. 12(a), and mutual information between a top-left edge segment and
    every site (~2.5 min). Figure: `plotting/fig13-loop-network-toy.py`.
  - `14_edge-chain-infolattice.py`: 1D information lattice of the chain made of the top and bottom edges (site x of
    the chain: rows 0, 1, 22, 23 of column x), vs T, for the toy and for the QWZ junction with the mixer of
    `12_junction-transmission-info.py` (~1 min). Figure: `plotting/fig14-edge-chain-infolattice.py`.
  - `15_toy-loop-length.py`: the same chain for the toy with longer loops, either taller samples or extra sites in
    the outer side edges only (~20 s). Figure: `plotting/fig15-toy-loop-length.py` (side edges only).
  - `16_junction-edge-chain.py`: the same chain for the disordered QWZ junction sample of `11_junction-loops-spectra.py`
    (abrupt and w = 6, W = 0 ... 3, E_F = 0), plus the in-gap edge levels around E = 0 (~4 min). Figure:
    `plotting/fig16-junction-edge-chain.py` (T from `data/11_junction-loops-spectra.h5`, staggered-mass reference
    curve from `data/14_edge-chain-infolattice.h5`).
- `plotting/`: one script per figure, reading `data/` and writing `figures/`.
- `tests/`: checks of the modules (Chern numbers, marker vs FHS, KPM vs ED, Gaussian entropies vs exact many-body
  entropies, inclusion-exclusion vs the reference formula of the paper, decomposition of the information, strips vs
  the 2D lattice, C = +1 vs C = -1).
- `logs/`: output of the long simulations.
- `notes/`: short LaTeX notes with derivations (`opdm-decay`: why the OPDM decays with the local gap; `stripes`:
  hybridization gaps of the stripe and how disorder washes them out; `junction-transmission`: how the transmission
  between the two edge loops is read from the information lattice, step by step, with Fig. 12).

## Model and conventions

- QWZ: `H(k) = sin kx sx + sin ky sy + (M + cos kx + cos ky) sz` (t = 1). With the Berry-curvature convention
  `A = i<u|grad u>` (the one for which the bulk value of the Bianco-Resta marker is C): C = +1 for -2 < M < 0,
  C = -1 for 0 < M < 2, C = 0 for |M| > 2. We use M = -1 (C = +1), M = +1 (C = -1), M = 3 (C = 0), all with the same
  bulk gap.
- Junctions: `M(x) = M0 tanh((x - x0)/w)`, M0 = 1 (C = +1 on the left, C = -1 on the right), w = 0 (abrupt), 3 and 6.
  The two Dirac cones at (pi, 0) and (0, pi) invert at the junction, giving two co-propagating chiral modes
  (|Delta C| = 2). For the tanh profile the continuum Dirac problem gives interface bands with gaps
  `Delta_n^2 = M0^2 - (M0 - n/w)^2`, n < M0 w: n = 0 is the chiral mode and n >= 1 are the VP states.
- Stripes: `M(x) = -M0 + M0 [tanh((x - x1)/w) - tanh((x - x2)/w)]`, x1,2 = xc -+ d/2: a C = -1 stripe of width d
  in a C = +1 background, i.e. two junctions of opposite orientation, so 2 right movers + 2 left movers. Stripes use
  M0 = 0.8: at M0 = 1 the ky = pi chain inside the stripe (M + cos ky = 0) is a flat band, the ky = pi junction modes
  have no tail into the stripe and the abrupt stripe stays exactly gapless for every d (fine tuning).
- Information is measured in bits; each site has two fermionic modes, so `I(C) = 2|C| - S(C)`.
- Information lattice: `i_local[lx, ly, nx, ny]` is the inclusion-exclusion local information (Eq. (10) of the paper)
  of the rectangle with bottom-left corner (nx, ny) and (lx+1) x (ly+1) sites.
- Chiral edge: the average quasi-1D local information along a strip covering the edge decays as `alpha / l^2` with
  `alpha = (c_L + c_R) / (6 ln 2)` (Fig. 10 of the paper), i.e. `1/(6 ln 2)` for one chiral fermion. Note that
  `l^2 i / alpha` counts all the channels at the Fermi level, left and right movers alike (up to their localization
  length), while chirality only protects `c_R - c_L`.
- Disorder: Anderson, `V_i sigma_0` with `V_i` uniform in `[-W/2, W/2]`. For each realization the same `V` is used for
  all junctions (and the uniform reference), so that differences between junctions are not sample-to-sample noise.
  Disorder averages are denoted `<...>`, error bands are standard errors over realizations.

## Performance notes

- The OPDM comes from exact diagonalization. The full information lattice needs the entropies of all
  `Nx(Nx+1)Ny(Ny+1)/4` rectangles: for pure states the smaller of a rectangle and its complement is diagonalized,
  rectangles of the same scale are diagonalized in stacked batches, and scales are distributed over processes with
  joblib (threads do not speed up LAPACK in this environment). On an M3 Pro (10 processes): 24x24 in ~1 min,
  30x30 in ~11 min, 40x24 in ~13 min.
- Strips only need thin rectangles, so they are computed on much taller samples (up to Nx x Ny = 40 x 96, where the
  diagonalization of H takes ~2 min).
- `topology.local_chern_marker_KPM` computes the marker with the kernel polynomial method (sparse matrix-vector
  products only), for samples where the full OPDM is too large. It agrees with ED in the bulk; near gapless edge
  states it smooths the Fermi step, so ED is used for the figures.

## Results (figures in `figures/`)

- **Fig. 1, local Chern marker (30x30, open boundaries).** The bulk average equals the momentum-space Chern number to
  four decimals (+1, -1, 0), and the marker sums to < 1e-12 over the sample: the bulk value is compensated at the edges.
- **Fig. 2, information lattice of the uniform phases (30x30).** The total information is 2 bits/site (pure state). The
  lattices of C = +1 and C = -1 coincide to 5e-11 (H(-M) = -U H(M) U^dag with U = (-1)^(x+y), so all entropies agree):
  the information lattice of a single phase does not see the sign of C. In the topological phases the chiral edge spreads
  information over all multiscales (~1e-3 bits) and there are negative values (overlap redundancy) at l_x = 2 or l_y = 2,
  as in Fig. 9 of the paper; the trivial phase is compact. Along the edge, l^2 i^l / alpha = 1.01-1.02 for
  l = 8-16 (Ny = 96), i.e. one chiral fermion, c = 1; the trivial edge decays exponentially.
- **Fig. 3, junctions (40x24 lattices, strips on 40x96).** The outer edges (C = +1 and C = -1, identical) give
  l^2 i / alpha -> 1.01, and the junction -> 2.03: two co-propagating chiral modes (|Delta C| = 2, c = 2). The
  information per multiscale is strongly suppressed for l_x > Nx/2 (sum |i| at l_x >= 21: 0.019 bits for the abrupt
  junction vs 0.70 for l_x = 15-19 and 0.50 in the uniform sample): rectangles wider than a domain have their left and
  right columns in different Chern domains, and each domain's chiral edge closes on itself. Smoother junctions share more
  information across the domains (0.11 and 0.14 bits for w = 3, 6). Marker colors follow PRL 129, 277601 (2022).
- **Fig. 4, VP states.** Ribbon spectra: the lowest VP gaps are Delta_VP = 0.72 (w = 3) and 0.54 (w = 6) on the
  lattice, vs 0.745 and 0.553 in the continuum, each level doubly degenerate (two Dirac cones). In the ground state the
  VP states show up as extra information along the junction at intermediate scales (panel (d); l^2 i / alpha at l = 4:
  2.80, 2.91, 3.39 for w = 0, 3, 6). Panel (e): for w = 6 this extra information, i_{w=6} - i_abrupt, decays as
  exp(-2 Delta_VP l) (fitted rate 1.04 vs 2 Delta_VP = 1.08), more slowly than the bulk information,
  exp(-2 kappa_bulk l) with kappa_bulk = ln 2 the decay rate of the bulk OPDM (not the bulk gap, which is 1). For
  w = 3, 2 Delta_VP = 1.44 is close to the bulk rate and the extra information (rate 0.93) does not follow it, so it
  is not shown in (e); for l > 13 the w = 6 excess saturates at ~3e-7 (chiral-mode part), so (e) stops at l = 14.
- **Fig. 5 (`fig5-junctions-disorder-W2/W3`), junctions with Anderson disorder.** Same panels as Fig. 3 (marker and
  information lattice: one realization; strips: 10 realizations on 40 x 64 samples). The bulk stays in the C = +-1
  phases (disorder-averaged bulk marker 1.000 at W = 2, 0.999 at W = 3; it drops to 0.91 at W = 4). Along the
  strips nothing is lost: the edges stay at l^2 i / alpha = 1.01-1.02 up to W = 2 (1.06-1.09 at W = 3, approaching 1)
  and the junction never goes below 2. The two junction modes are co-propagating, so with the Fermi level in the VP
  gap there is nothing to backscatter into. In the information lattice, the information at l_x > Nx/2 (rectangles
  containing an outer edge and the junction, counter-propagating modes) grows with disorder: 0.018 -> 0.21 -> 0.37
  bits for the abrupt junction at W = 0, 2, 3, and 0.11 -> 0.14 -> 0.27 (w = 3), 0.14 -> 0.20 -> 0.31 (w = 6). The
  smooth junctions gain less than the abrupt one, but this is a single realization.
  - Why: the edges form two chiral loops, one per domain, and disorder lets a particle pass from one loop to the
    other at the junction (transmission T between the loops). See Figs. 11 and 12.
- **Fig. 6, VP states and disorder (Fermi level at E = 0).** (a)-(c) Disorder pulls states into the VP gap at the
  junction, earlier and more for smoother junctions: DOS at |E| < 0.2 is 0.36 for all three clean junctions (the two
  chiral modes), 0.43 / 0.48 / 0.50 (abrupt / w = 3 / w = 6) at W = 2 and 1.04 / 1.36 / 1.76 at W = 3. (e) The
  change of the junction information caused by disorder is ordered abrupt < w = 3 < w = 6 at every W and scale (at
  l = 10, W = 2: 1.2e-5, 9e-5, 1.7e-4): the VP states do not shield the chiral modes, they are the most
  disorder-sensitive part of the junction. (f) The extra information of the w = 6 junction over the abrupt one decays
  more slowly with disorder (rate 1.04, 0.94, 0.76, 0.54 at W = 0-3 for l = 3-10), and (d) at W = 3 the w = 6
  junction sits at l^2 i / alpha ~ 2.6 for l = 10-20: the states pulled to the Fermi level add information up to
  their localization length.
- **Fig. 7, Fermi level in the VP gap vs in the first VP band (40 x 96 samples, strips of length 48, 6 realizations,
  scales l <= 40 shown).**
  - E_F = 0.63, inside the first VP band of the w = 6 junction (Delta_1 = 0.54 < E_F < Delta_2 = 0.72). In the clean
    junction the two VP bands add a counter-propagating pair each, and l^2 i / alpha sits at ~7 (6.6-7.4 for
    l = 6-30, with a slow oscillation) instead of the expected 2 + 4 = 6. The abrupt junction gives 2.05. The extra
    ~1 is not understood yet; possibly the slow Fermi points near the bottom of the VP band, not checked.
  - With disorder the VP pairs backscatter and localize, as in Fabry-Perot / localization of the conductance. The
    fraction of the clean VP information `<Delta i>_W / Delta i_clean` (Delta i = i_{w=6} - i_abrupt, same V)
    halves at l_1/2 = 30 (W = 1), 10 (W = 2) and <= 2 (W = 3). Beyond that scale Delta i becomes negative (about -0.1
    to -0.3 of the clean value; at W = 3, l = 12-20: l^2 Delta i / alpha = -0.6 +- 0.1): the w = 6 junction then
    carries less long-range information than the abrupt one. Per realization, averaged over l = 25-40, w = 6 is
    below abrupt in 5/6 realizations at W = 2 and 4/6 at W = 3 (one equal, one above).
  - Caveat: at E_F = 0.63 and W >= 2 every strip drops below its "protected" value, including the outer edge
    (l^2 i / alpha = 0.4-0.8 for l = 25-40, realizations 0.2-1.0) and the abrupt junction (1.4-1.8 at W = 3). E_F is
    then close to the disorder-broadened bulk band, whose tails reach |E| ~ 1 - W/2. The likely reason is that the
    chiral modes hybridize with localized bulk states and spread out of the strips, but this has not been checked
    with wider strips. So only the w = 6 vs abrupt comparison is VP-specific, not the absolute values below 2.
  - E_F = 0, inside the VP gap. For W <= 2 both junctions stay at 2.0-2.1. The finite-size rise to ~2.2 at l = 40
    also appears in the clean case. At W = 3 the w = 6 junction stays at 2.45 +- 0.05 for l = 10-30 (every
    realization above 2: 2.1-2.7 at l = 15), so the states pulled into the VP gap have localization lengths >~ 30
    along the junction. Beyond l ~ 32 it rises further (2.4-4.6 across realizations), which is too close to the
    strip length to interpret.
- **Fig. 8, clean C = -1 stripe in a C = +1 background (M0 = 0.8).**
  - Each pair of counter-propagating modes hybridizes across the stripe with its own gap. At fixed ky the junction
    modes are zero modes of a chain whose amplitude changes by |M(x) + cos ky| per site, so the gap is
    ~ exp(-A_ky), A_ky = sum over the inverted sites of |ln|M(x) + cos ky||. For the abrupt stripe that is
    A_0 = 0.59 d and A_pi = 1.61 d: Delta_0 = 6.5e-2, 6.1e-3, 5.8e-4 and Delta_pi = 1.1e-3, 1.7e-6, 2.8e-9 at
    d = 4, 8, 12 (slopes reproduced exactly, prefactor ~0.7). So the reported "gap" of a stripe must be split by
    valley: abrupt d = 4 loses one pair (1/Delta_0 = 15) and keeps the other.
  - Smooth junctions (VP regime) hybridize far more at the same d, because the stripe is only weakly inverted
    (M at the center 0.13 for w = 6, d = 8) and the chiral modes are wider: Delta = 0.10 (both valleys) for w = 6,
    d = 8, against 6e-3 / 2e-6 for the abrupt stripe. For d <~ w the stripe is not inverted at all (w = 6, d = 4 and
    6: M_center = -0.29, -0.06), there are no chiral modes and the "stripe" is a trivial dip of the mass. The massive
    VP bands of the two junctions also hybridize (bonding/antibonding subbands in (c), (d)) but stay away from E = 0.
- **Fig. 9, stripe with Anderson disorder at E_F = 0 (40 x 64, strips of length 32 over the whole stripe, 4
  realizations).** Bulk marker of the background 1.000 for all W <= 3. Because of the finite-size uptick the
  decoupled 4-channel value at l = 20-28 is 4.85, not 4, so the reference is the clean abrupt d = 12 stripe
  (Delta_0 = 6e-4) and N_eff = 4 <l^2 i>_{20-28} / 4.85.
  - Clean: N_eff = 2.3, 3.9, 4.0 (abrupt, d = 4, 8, 12), 0.0, 3.4, 4.0 (w = 3), 0.0, 0.4, 3.7 (w = 6): pairs drop
    out beyond their hybridization length 1/Delta, as expected.
  - Disorder up to W = 3 never removes channels. Where the clean stripe is hybridized it restores them: abrupt
    d = 4: 2.3, 2.5, 2.8, 3.8 +- 0.4 (W = 0-3); w = 6, d = 8: 0.4, 0.4, 0.7, 1.8 +- 0.3; w = 3, d = 4: 0 -> 0.4.
    Non-inverted stripes (w = 6, d = 4) stay at 0. Interpretation (notes/stripes.pdf): the potential gives the two
    counter-propagating modes, which sit on different junctions, independent random phases, which wash out the
    uniform hybridization once the dephasing length v^2/sigma^2 is shorter than v/Delta. The hybridization then acts
    as a random backscatterer and the localization length ~ sigma^2/Delta^2 is longer than v/Delta and grows with W.
    Direct disorder backscattering between the junctions also scales as W^2 Delta^2 and should win at stronger
    disorder, which is where the expected decrease of the information with W should appear (not reached here).
  - Wide stripes (d = 8, 12) stay at 4 for W <= 2 and overshoot at W = 3 (N_eff 4-4.8, realizations 2.7-7.4), as
    the single junction at E_F = 0 in Fig. 6(d). The overshoot is realization-specific (the same V, realization 1,
    gives the largest value in 4 of the 5 gapless stripes) and, for the abrupt stripes, orders as the DOS at E ~ 0
    projected on the stripe. Not understood; likely rare disorder states near E_F coupled to the modes.
  - Projected DOS at |E| < 0.1 (per row): 0.6-0.75 for the gapless stripes (4/(2 pi) = 0.64), 0.06-0.17 for the
    hybridized ones, and 1.3-2.7 for all stripes at W = 3 (in-gap states, more for smoother junctions).
- **Fig. 11 (`fig11-junction-loops`), the edge states as two chiral loops (40 x 24, M0 = 1).**
  - Each junction channel (ky = 0 on the C = -1 side of the interface, ky = pi on the C = +1 side) continues into the
    outer edge of one domain only, so the clean edge states form two independent chiral loops with identical ladders:
    every in-gap level is exactly doubly degenerate (spacing 0.07 = 2 pi v / L_loop, L_loop ~ 90), one state per loop.
  - Disorder splits the pairs and spreads the states over both domains. The sharing of an eigenstate,
    m = 4 w_L w_R / (w_L + w_R)^2, is not the transmission: m ~ 0.95 already at W = 0.05 (a degenerate pair mixes for
    any coupling), while T grows as W^2. For a network of two equal loops each pair splits by dE with
    sin^2(pi dE / Delta) = T + (1 - T) sin^2(chi / 2) (chi: detuning) and m = T / sin^2(pi dE / Delta), so
    T = m sin^2(pi dE / Delta) can be read from the spectrum. It agrees with the kwant two-terminal transmission
    between a C = +1 and a C = -1 lead attached to the same sample (within 1-2% for the mixer, a few % with disorder).
  - The loops are mixed at the corners, not along the junction: the two junction channels have orthogonal spinors
    (sigma_y = -1, +1), so a scalar potential cannot couple them along the straight junction (valley mixing of the
    junction alone: 0.006 at W = 1, against T = 0.15 for the whole node, abrupt junction, 6 realizations); where the
    junction meets the outer edges the modes of both domains overlap and the potential scatters between them at first
    order. The smooth junction mixes ~10 times less at weak disorder (T = 0.026 vs 0.148 at W = 1).
  - Figure: (a), (b) spectral flow; (c) only T_net (kwant) vs W, one curve per energy (E = -0.1 ... 0.1, dark to
    light), gray solid for abrupt and orange dashed for w = 6 (T_spec and m are no longer plotted); (d)-(o) |psi|^2
    of the two members of the clean pair at E = -0.035 for W = 0, 1, 3, abrupt (d)-(i) and w = 6 (j)-(o), all on
    one linear color scale (before, each map was normalized to its own maximum, so a map containing a disorder hot
    spot looked fainter). At W = 1 the w = 6 pair is split by 0.012 but each state stays 96% on one loop, while the
    abrupt pair (split by 0.015) is shared 62/38 (T = 0.04 vs 0.38 at E = 0).
- **Fig. 12 (`fig12-transmission-info`), transmission between the loops from the information lattice** (three
  steps: (a) measure I(l_x), (b) calibrate with samples of known T, (c) test on disordered samples; explained in
  `notes/junction-transmission.pdf`).
  - I(l_x) = sum over l_y of the information per multiscale (computed as the quasi-1D information along x with whole
    columns as supersites). Each loop spans 21 columns (its junction channel peaks on the first column of the other
    domain), so the clean sample already has 0.47 bits at l_x = 19-20 (each loop closing on itself) and only blocks
    with l_x >= 22 are cross-domain: I_cross = sum_{l_x >= 22} I(l_x) = 0.004 clean (bulk tail), 0.29 at T = 1. For
    the w = 6 junction the loops are wider and I_cross = 0.058 already clean, so we use Delta I_cross = I_cross -
    I_cross(clean).
  - Calibration with a staggered mass V0 (-1)^(x+y) sigma_z on the junction columns (rows 4-19): it couples the two
    channels resonantly (momentum transfer pi), T = sin^2(12 V0) exactly (kwant). Delta I_cross grows monotonically and
    convexly with T: Delta I_cross / Delta I_cross(T = 1) = 0.05, 0.11, 0.16, 0.23, 0.29, 0.37, 0.45, 0.55, 0.68, 1 for
    T = 0.1, ..., 1 (same shape for l_x in 22-29). The ratio to the edge information below the loop size, I_edge ~ 3.9,
    is 0.076 at T = 1: the ratio of "large" to "small" information is not T itself but a geometry-dependent monotonic
    function of it, which has to be calibrated.
  - Anderson disorder (W = 0.5-3, 6 realizations, both junctions): reading T from Delta I_cross through the calibration
    works when the Fermi level lies between two pairs of edge levels (47 samples: median T_info - T_net = +0.02, mean
    |.| = 0.06, 77% within 0.1). When E_F falls inside a split pair (25 samples) the ground state fills one state shared
    by both loops and not its partner; this adds cross-domain information set by the sharing of that one state, not by
    T, and T_info overestimates (median +0.26). Clean, E_F = 0 is exactly between pairs.
- **Fig. S1.** Nested information lattice at the smallest scales (l <= 5) for all six systems side by side.
- **Fig. S2 (`figS2-infolattice-full-*.pdf`, one per system).** The complete nested information lattice (all 40 x 24
  blocks for the junctions, 30 x 30 for the uniform phases), with four blocks enlarged as a reading guide: single sites,
  3x3 squares (negative, overlap redundancy, in the bulk), vertical 1x11 bars (only the outer edges and the junction
  carry information) and horizontal 11x1 bars (top and bottom edges, interrupted where the bar crosses the junction).
  The PDFs are rasterized at 600 dpi and can be zoomed.

# Free energies from NPNEq fits on path-sampling data: frame weights and the RPE

Companion to [npneq_tis_notes.md](npneq_tis_notes.md), which covers the committor fit itself. This note is about what
comes **after** the fit: Z_eq and the free-energy profiles F along q, q_n and λ (`examples/zeq_tools.py`), and why the
frame weights that are right for the committor are wrong for F. It also restates how inftools computes the staple
reweighted path ensemble (RPE), and how the notebooks map it onto the NPNEq pieces.

Status (2026-12-08): the three weightings are in the Z_eq sections of the infretis notebooks (`infretis_staple_1d`,
`_2d`, `_cg`, `_cg-P2P5`, `_trypsin`, `infretis_oah_g5_npneq_cvs`, `infretis_trypsin_npneq_cvs`). The RPE is the user's
`inftools/istar/rpe.py`; the notebooks only call it.

---

## 1. Summary

| Question | Answer | Section |
|---|---|---|
| Why does the committor fit not care about the ensemble weights, but F does? | The committor equation holds frame by frame; F averages over all frames in a slice of the coordinate, and those must be spread as in equilibrium | [2](#2-why-the-weights-matter-for-f-but-not-for-q) |
| Is F(q) safe if q is exact? | No. Z_eq(q) = 0 then, but F(q) = ln D(q) needs the equilibrium average of D over each isosurface | [2.2](#22-an-exact-committor-does-not-remove-the-bias) |
| Which weights? | Crossing-probability weights (each ensemble scaled to P_A(M)), or the RPE divided by (1 − q) | [3](#3-the-three-weightings) |
| How does the RPE work? | Hops between turn extrema, WHAM per hop class, MSM visit numbers: F = ν_s W_s | [4](#4-the-staple-rpe-in-inftools) |
| How is it put on NPNEq data? | Each hop's frames are one forward piece of the fit data; that piece gets F, all others 0 | [5](#5-the-rpe-on-the-npneq-pieces) |
| How good is it? | F(q) within 0.1–0.2 k_BT on the curved channel; F(λ) worse because ~15 % of the hops are not in the fit data | [6](#6-tests) |

---

## 2. Why the weights matter for F but not for q

### 2.1 The estimator

From the one-step increments along the pieces (steps across pieces left out), per bin of a coordinate r:

    drift(r) = E[Δr | r],   D(r) = Var[Δr | r] / 2
    Z_eq(r) = ∫ drift / D dr,   F(r) = −Z_eq(r) + ln D(r)

The second line is the zero-flux condition of a 1D diffusion along r: in equilibrium the net flux through every slice
is zero, so (ln ρ_eq)′ = drift/D − D′/D. The averages in drift(r) and D(r) are over **all frames in the slice**, with
the frame weights. The relation only holds if those frames are spread over the slice as in equilibrium.

### 2.2 An exact committor does not remove the bias

For the exact committor, E[Δq | x] = 0 at every point x, so the drift is 0 under any weighting and Z_eq(q) = 0. But
then F(q) = ln D(q) + const, and D(q) must be the **equilibrium** average of the local D over the isosurface. The local
D varies along the isosurface: for overdamped dynamics it is ∝ |∇q|², large in the narrow channel at the saddle and
small to the sides; with inertia it also depends on the velocity distribution. Wrong weights put the frames at the
wrong places on the isosurface and give the wrong D(q).

Measured on the curved channel with the **exact** q on the frames (Boltzmann barrier along q 5.78 k_BT, 30 bins):
loader weights 4.93 (RMS 0.83), RPE / (1 − q) 5.74 (RMS 0.09). The bias stays with a perfect committor. Only in 1D,
where an isosurface is one point, would the weighting not matter.

### 2.3 Where the history comes in

The dynamics are Markovian in the full phase space: given (x, v) the next step does not depend on where the path came
from. What carries the history is **where on the isosurface** a frame sits in the variables q does not resolve
(orthogonal coordinates, velocities, slow solvent such as the cavity water in OAH). Equal ensemble weights
over-represent, at λ_i, pieces that come down from higher ensembles. These sit differently on the isosurface than
equilibrium points, so the bin averages of D (and, for a fitted q, of the drift) are biased.

The committor fit is not affected: its equation E[q(t + Δ) | x(t)] = q(x(t)) holds for every frame on its own, whatever
fraction of the data the frame represents. That is why the same data give an accurate q and a biased F.

### 2.4 Why NPNEw (`comp_eq_weights`) is no way out

The library's equilibrium reweighting (NPNEw) assumes a stationary, probability-conserving set of trajectories. Path
pieces cut at interfaces are neither; on the curved-channel TIS data it did not converge.

---

## 3. The three weightings

All three use the frames the loader already made (forward and mirrored pieces, `tis_data.prepare_data`); nothing is
reloaded.

| Name in the notebooks | Frame weight | Samples | Use for |
|---|---|---|---|
| `loader weights` | `d.path_weights`: path_f (or path_f / path_w) per (path, ensemble), every ensemble the same total | no equilibrium density | the committor fit and its checks only |
| `crossing prob.` | `zeq_tools.equilibrium_weights`: the pieces of each ensemble rescaled to a total path weight P_A(M), the crossing probability of the interface they were cut at (iSTAR on the run); summed over pieces, not frames | ≈ ρ_A = ρ_eq (1 − q) | F(λ), Z_eq(q) as a committor check |
| `RPE`, `RPE / (1 - q)` | the RPE weight F of the hop each forward piece stands for (section 5); divided by 1 − q with q the fit itself | ρ_A, and ρ_eq after the division | F(q) |

A-side TIS samples phase points whose last visited state is A, i.e. ρ_A = ρ_eq (1 − q), not ρ_eq. The 1/(1 − q) factor
costs nothing on NPNEq data because q is the fit (`np.where(r < 0.999, W_rpe / (1 - r), 0)`). It is not applied to
the crossing-probability weights in the notebooks.

---

## 4. The staple RPE in inftools

Code: `inftools/istar/rpe.py` (`staple_rpe` = `extract_hops` + `solve_rpe`; `StapleRPE` holds the result). The module
docstring has the derivation; this is a restatement.

### 4.1 Hops

Cut an equilibrium trajectory (conditioned on having left A, recycled at B) at the **extrema of its turns**. Between two
consecutive turn extrema lies one **hop** a → b: from the turn at interface a to the turn at interface b. A stored
staple path is exactly one hop plus the overhangs that complete its two turns, so the extremum-to-extremum segments
[s_ext, e_ext) of the staples tile the trajectory without overlap; the dwell in A is tiled by the [0−] paths (a = −1).

`hop_sequence` finds the turns as infretis does (`turn_scan` = infretis' `_turn_from_end`): after a min-turn, a
max-turn at j (λ_j ≤ max < λ_{j+1}) completes when the trajectory drops back to λ_{j−1}, and vice versa. `path_hops`
returns the hop matching the path's label (ptype) a → b. Special case: a path labelled 0 → 1 is an excursion
A → [λ_1, λ_2) → A, which is also the hop 1 → 0; that second half is returned as a **companion** hop with the same MC
weight. Paths labelled 1 → 0 get no weight (counting them in class [0→] as well biases P(λ_1 | λ_0) up by 4 %, 2.4σ,
against the exact two-bump value).

Per hop: `a`, `b`, `s`, `e` (frames), `reach` (its max for a right-going hop, min for a left-going one), `dir`
(+1 right, −1 left, 0 for [0−]), `state` (MSM start state), `end_state`, `member` (which windows hold it).

### 4.2 Hop classes and windows

A hop starts in a state s of the iSTAR MSM: [0→] (leaving A, a = 0), a min-turn at a heading right, or a max-turn at a
heading left. **Window e** (ensemble pe = e + 1, middle interface λ_e) holds a hop iff min(a, b) ≤ e ≤ max(a, b). For a
right-going class this is exactly the hops with b ≥ e, i.e. reach ≥ λ_e. Each class is therefore a small TIS problem
with nested "interfaces" λ_a, λ_{a+1}, …: the windows are its ensembles.

### 4.3 WHAM per class (`wham_class`)

Input per class: c[hop, window] = the MC weight of the hop's path in that window (`path_ensemble_weights`: path_f /
min(path_w, 1), normalised per ensemble to the number of samples), zero outside the hop's windows. Iterate

    W(X) = C(X) / Σ_{windows j ∋ X} n_j / P_j,   C(X) = Σ_j c[X, j],  n_j = Σ_X c[X, j]
    P_j  = Σ_{X ∈ window j} W(X)

with W normalised to sum 1 over the class. W_s(X) is the class-conditional hop distribution, P_j the probability of the
class to reach window j, and P_s(λ) = Σ_{reach ≥ λ} W_s the class crossing function.

### 4.4 MSM and visit numbers

- Transition probabilities: p[a][b] = Σ_{X in class s, b(X) = b} W_s(X), the MSM of iSTAR (2N − 1 states, the layout of
  tistools' `construct_M_istar`, `msm_matrix`). Unsampled turn states go to B (heading right) or A (heading left), as
  in tistools.
- ν_s = expected number of visits to state s per A → B event, from the fundamental matrix with B absorbing and the
  chain entered from [0−] (`visits_per_cycle`).
- h_s = committor of each MSM state (`committor_states`); P_cross = h of [0→].

### 4.5 The RPE weight

    F(X) = ν_s · W_s(X)          for a hop X of class s
    F(X) = ν_[0−] · W_0(X) / ξ   for a [0−] path (ξ: the lm1 correction)

Then
- Σ_X F(X) |seg(X)| is the mean A → B cycle time in frames (MFPT_AB, A dwell included);
- ρ_A(x) ∝ Σ_X F(X) Σ_{t ∈ seg(X)} δ(x − x_t) is the density of phase points whose last visited state is A, so
  −ln ρ_A is the conditional free energy (`StapleRPE.histogram`, `.profile`);
- with h the MSM committor of the hop's end state, Σ F h / Σ F per bin is the conditional committor.
- `pcross_curve` gives a continuous P_A(λ) from the MSM truncated at λ (right-going hops with reach ≥ λ absorbed).

Assumptions beyond those of the iSTAR MSM: each window samples each hop class in proportion to the equilibrium path
measure, and hops are Markovian at turns (memory loss at turns). On the curved channel, P_cross and MFPT from the RPE
are identical to iSTAR.

---

## 5. The RPE on the NPNEq pieces

### 5.1 The mapping

The RPE segments run from turn extremum to turn extremum; the NPNEq pieces run from the cut at the ensemble's middle
interface M to the end of the path. The two are shifted but equivalent tilings: the **turn-completion segment**, from
where the hop's start turn completes to where its end turn completes (the end of the stored path), also tiles the
trajectory once, and both cut points are stopping times. That segment is exactly a forward piece of the loader:

| hop start | its start turn completes at | piece of ensemble column |
|---|---|---|
| a = 0 (leaving A) | λ_0 | 1 ([0+]) |
| min-turn at a, heading right | λ_{a+1} | a + 2 |
| max-turn at a, heading left | λ_{a−1} | a |

(ensemble column e is cut at interface e − 1). On the curved channel all 6602 matched pieces had the same first and
last frame as the turn-completion segment of their hop.

So: the forward piece of path p in that column gets the hop's F; every other piece gets 0, **including all mirrored
pieces** (they would count the hop twice) and the history frames. The notebook cell:

```python
H = rpe.hops
use = (H['F'] > 0) & (H['a'] >= 0) & ~H['companion']          # [0-] paths and companion halves are no fit pieces
cut = np.where(H['a'] == 0, 0, H['a'] + H['dir'])[use]
hop_F = dict(zip(zip(H['pnr'][use], cut + 1), H['F'][use]))   # (path number, ensemble column) -> F

first = np.r_[0, np.flatnonzero(np.diff(d.i_traj)) + 1]        # first frame of every piece
piece_F = [0.0 if mirrored else hop_F.get((pnr, ens), 0.0)
           for pnr, ens, mirrored in zip(d.group_traj[first], d.ens_traj[first], d.mirrored_traj[first])]
W_rpe = np.repeat(piece_F, np.diff(np.r_[first, len(d.i_traj)])) * (d.path_weights > 0)
```

`d.ens_traj` and `d.mirrored_traj` come from the loader (infretis runs only). The RPE needs ptype columns in the path
table, so it only works for StapleTIS runs, not for infinit (RETIS) combo tables.

### 5.2 The gap: hops whose piece the loader never made

The loader only cuts (path, ensemble) pairs with nonzero occupancy path_f. With infinite swap a path can have zero
occupancy in exactly the ensemble whose piece would be its hop segment (e.g. a `0LMR2` path occupied only in ensembles
2 and 3, or `4LMR10` only in 7–11). Those frames are in no weighted piece:

- curved channel: 1198 of 7800 hops (15 %) missing, all with path_f = 0 in the target ensemble; the matched hops carry
  95 % of the RPE weight;
- OAH G5 (staple1, 3 M frames): 87 % of the RPE weight of the loaded paths lands on a piece.

The tiling then has holes. F(q) is hardly affected, but F(λ) and Z_eq(q) are (section 6). The fix would be a loader
option that also emits the zero-occupancy pieces (weight 0 for the fit, F for the free energy); not implemented.

With a compact h5 archive that holds only the loaded paths, `staple_rpe` skips the paths without order parameters
(counted in its summary), so the RPE is computed from that subset.

---

## 6. Tests

Curved channel (`loop_cc` production, infretis staple, infinite swap, 12 interfaces in a learned λ; kT = 0.05). Exact
references from the Boltzmann distribution on a grid: F(y) 3.73 k_BT (60 bins), F(q) 5.78 (exact q, 30 bins), 5.90
(along the `lambda_5` model q).

**Weightings on the fit data** (Z_eq estimator, `zeq_tools.comp_zeq`):

| coordinate | weights | max F | reference | RMS | max \|Z_eq(q)\| |
|---|---|---|---|---|---|
| exact q | loader | 4.93 | 5.78 | 0.83 | 0.22 |
| exact q | RPE | 5.74 | 5.78 | 0.19 | 1.44 |
| exact q | RPE / (1 − q) | 5.74 | 5.78 | 0.09 | 1.42 |
| model q | loader | 4.97 | 5.90 | 0.87 | 0.59 |
| model q | RPE | 5.36 | 5.90 | 0.52 | 1.65 |
| model q | RPE / (1 − q) | 5.75 | 5.90 | 0.17 | 1.59 |
| y | loader | 3.69 | 3.73 | (A end 1.4 too high) | |
| y | crossing prob. | 4.04 | 3.73 | 0.30 | |
| y | RPE | 4.33 | 3.73 | 0.70 | |

Reading: with the RPE, F(q) is right to 0.1–0.2 k_BT, with an exact or a fitted committor, as long as the 1/(1 − q)
factor is in. The large Z_eq(q) and the poor F(y) come from the missing hops (5.2). With **complete** turn-completion
segments (read from the archive, not from the fit data), weighted with F / (1 − q), the same estimator gives max |Z_eq(q)| 0.21, F(q) 5.60 and
F(y) 3.60, so the gap, not the RPE, is what spoils F(λ). So: RPE rows for F(q); crossing-probability rows for F(λ) and
for Z_eq(q) as a committor check.

**RPE on its own** (`StapleRPE.histogram`, no NPNEq): P_cross and MFPT identical to iSTAR; F_A(y) RMS 0.16 against the
exact ρ_A; F(q) = F_A(q) + ln(1 − q) gives 5.61 (exact q) against 5.78.

**OAH G5** (staple1, no exact reference; F in k_BT, without histories):

| weights | F(q) | F(q_n) | F(λ) |
|---|---|---|---|
| loader | 6.15 | 6.22 | 8.50 |
| crossing prob. | 10.72 | 11.27 | 11.45 |
| RPE | 11.84 | 10.94 | 10.36 |
| RPE / (1 − q) | 11.83 | 10.25 | 9.22 |

The loader weights underestimate the barrier by about 5 k_BT here, in line with the curved channel.

---

## 7. Where things are

| What | Where |
|---|---|
| Z_eq, F, bootstrap, crossing-probability weights | `examples/zeq_tools.py` |
| P_A(λ_i) from iSTAR | `examples/infretis_data.py`, `crossing_probabilities` |
| `ens_traj`, `mirrored_traj` per frame | `examples/tis_data.py`, `prepare_data` |
| RPE | `inftools/istar/rpe.py` (`staple_rpe`, `StapleRPE`), CLI `inftools/analysis/staple_rpe.py`, tests `test/test_staple/test_rpe.py` |
| RPE cell + Z_eq with the three weightings | section 8 (7 in the `_npneq_cvs` notebooks) of the infretis notebooks listed above |
| Exact curved-channel references in a notebook | `examples/infretis_staple_2d.ipynb`, section 8 |

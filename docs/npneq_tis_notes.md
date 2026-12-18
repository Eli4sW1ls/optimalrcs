# NPNEq on path-sampling data: what was changed and why

Notes on adapting the NPNEq committor optimization (`CommittorNE`) and its validation
metrics to (RE)TIS, REPPTIS and staple (iSTAR) path data. Covers the reasoning, every
modification, the evidence for it, and where it lives in the code.

Free energies (Z_eq, F) from the fitted committor, the frame weights they need and the staple RPE: see
[npneq_tis_free_energy.md](npneq_tis_free_energy.md).

---

## 1. Summary

NPNEq fits the committor from short trajectories. It does not need equilibrium data,
but it does need **every step it learns from to follow the real dynamics**. Path
sampling breaks that in two ways, and the standard validation metrics break in a third:

| Problem | Fix | Section |
|---|---|---|
| Each ensemble keeps only paths that cross its interface M, so frames **before** that crossing are conditioned on their future | Cut every path at its first M crossing (t\*) | [3](#3-cut-at-the-first-m-crossing-t) |
| Accepted paths are not a fair sample until rejections are counted | Monte Carlo path weights (repeat counts) in the fit and the metrics | [4](#4-monte-carlo-path-weights) |
| Segments end where the sampler stops them (L/R exit, staple turn, A/B), so Z_q and obs-vs-pred silently drop or select frames by their future | **Stopped** Z_q and stopped obs-vs-pred, with a standard error | [5](#5-stopped-z_q), [6](#6-standard-error-and-the-convergence-criterion), [7](#7-stopped-observed-vs-predicted) |
| The library's Z_q drops windows that run into A/B at a segment end | Treat A/B ends as traps (the library's existing padding) | [8](#8-ab-ends-as-traps-padding-and-the-original-z_q-at-short-lags) |
| Which value Z_q should converge to: N_AB for MD, 0 for paths cut at t\* | The level is set by the A→B departures in the data | [8.1](#81-which-value-z_q-converges-to-n_ab-0-or-something-else) |
| The cut throws away ~40% of the frames, and for staple paths that biases the sample | Add the mirrored pieces (`--reversed`), with rejection weights; required for the 2D staple run | [9](#9-optional-time-reversed-pieces), [9.1](#91-staple-paths-need-both-pieces-2d-brownian-z-sim_istarz_br_g10) |
| Underdamped (low-friction) dynamics: the committor depends on the velocity, which `order.txt` may not contain | Record velocities (`v_ord`); otherwise `--fd-velocity` | [10](#10-underdamped-low-friction-dynamics) |
| Even with the full state (x, v), a lag-1 fit converges extremely slowly at low friction (energy is nearly conserved per step) | Fit at lag Δ with stopped windows, γ·Δ·Δt ≈ 0.05–0.1 | [10.1](#101-full-state-x-v-why-lag-1-converges-so-slowly-and-the-lag-δ-fit) |

**Convergence criterion for path data:** `zqs_z` (worst |stopped Z_q / standard error|
over q and all lag times) ≲ 2, together with a levelled-off `dr2` and a small `|dx|`.

---

## 2. Background: what NPNEq actually needs

NPNEq solves the Galerkin form of the committor's defining property,

$$\sum_t w_t\, f_k(x_t)\,\big[q(x_{t+1}) - q(x_t)\big] = 0 \quad \text{for all basis functions } f_k ,$$

i.e. $\mathbb E[q(x_{t+1}) \mid x_t] = q(x_t)$: the committor is a **fair bet**, on average it
does not drift.

- This holds **for any distribution of the starting frames** $x_t$, so non-equilibrium
  data, mixed ensembles and arbitrary amounts of data per region are fine.
- It requires that, **given $x_t$, the next frame follows the true dynamics**. Any
  selection that depends on what happens *after* $t$ tilts the steps and biases the fit.

The validation criterion Z_q tests the same property at longer lags: summing
$q(x_{t+\Delta t}) - q(x_t)$ over frames grouped by $q(x_t)$ must give a flat profile, for
every $\Delta t$.

**General rule used throughout:** a condition on a path is harmless if it only involves
the past of a frame, or if it is a *stopping rule* (where the path ends is decided by the
path up to that point). It is harmful if it involves the frame's future.

| Ensemble condition | Involves | Harmful? |
|---|---|---|
| Starts at A / L / R | past | no |
| Ends at the first A/B, L/R exit or completed turn | stopping rule | no |
| Crosses M | future of frames before the crossing | **yes** → cut (§3) |
| Max path length rejection (FTL) | future | mildly (few paths) |
| Path weight depending on the whole path (e.g. length) | future | **yes** → weights (§4) |

How a path was *generated* (shooting point, backward propagation) does not matter: the
Monte Carlo acceptance makes the chain sample the path ensemble regardless. What matters
is the ensemble definition.

---

## 3. Cut at the first M crossing (t\*)

Every ensemble requires its paths to cross an interface M. Before that crossing, each step
is conditioned on reaching M later: the dynamics is tilted by $h(x_{t+1})/h(x_t)$ with $h$
the probability to reach M first. Those frames estimate $q/h$, not $q$.

**Fix:** use each path only from its first frame past M onward. After that frame the
remaining conditions are stopping rules, so the steps are unbiased.

| Folder | Ensemble | M |
|---|---|---|
| 000 | [0⁻] | λ₀ (skipped unless `--include-zero-minus`) |
| 001 | [0⁺⁻] | λ₀ |
| 00k (k ≥ 2) | [(k−1)±] / [(k−1)\*] | λ_{k−1} |

Details:

- **Staple paths:** the search starts at the **core** (the part inside [L, R]), whose start
  and end are recorded in `staridx` in `pathensemble.txt`. Backward extensions can cross M
  before the core starts, so "first crossing of the whole path" would be wrong.
  `staridx = (0, 0)` means the whole path is core (REPPTIS, RETIS, [0⁻]).
- t\* is the first core frame on the other side of M from the frame the core starts from.
- Coverage is not lost: a region below M_i is covered by the lower ensembles' post-crossing
  frames. TIS's enhanced sampling near the barrier is kept, because all kept steps count
  equally.
- [0⁺⁻] RML paths cross M = λ₀ only when entering A at their last frame, so nothing is
  left after the cut (expected).

**Evidence** (`sim_istar0br10intf`, flat 1D overdamped, exact committor linear):
without the cut the fitted q is off by up to 0.22 (RMS 0.12–0.13); with the cut,
0.005–0.024 depending on the weights.

Earlier evidence on the 2D Z staple run `sim_istarz_2603` (18 Sep, chat only, no saved
script): with the full paths, the fit gave q = 0.78 / 0.98 / 0.98 / 0.99 at λ = 0.13 /
0.21 / 0.45 / 0.69, while the TIS crossing probabilities give 1.4·10⁻⁴ / 3.6·10⁻⁴ /
1.8·10⁻² / 0.21, and the ensemble's own LML/LMR counts bound q(0.13) ≤ 0.40. Using only
the frames after the M crossing gave q(0.13) = 3·10⁻⁴. (An earlier version of that test
fitted a constant q ≈ 0.17 because the loader left λ out of the CVs; that run is void.)
A fit also needs transitions *into* B: with none, q ≡ 0 is an exact fixed point (§2).

---

## 4. Monte Carlo path weights

Keeping each accepted path once is not a fair sample: in the MC average a rejected move
counts the **old** path again. Without that, paths the chain leaves easily are
over-represented. How easily it leaves depends on the whole path (length, how much time it
spends near M), so this is again a condition on the future of frames, also after t\*.

**Fix:** weight every step of a path by its repeat count (cycles until the next accepted
path), via tistools `get_weights` on `pathensemble.txt`. Weights are scaled to average 1
so `--gamma` keeps its meaning. The initial `ld` path is skipped.

Weights that do **not** matter for the committor (NPNEq tolerates them): per-ensemble
normalization, crossing probabilities, equilibrium reweighting, random subsampling of paths.

**Staple high-acceptance factor:** tistools `get_weights_staple` additionally doubles shot
LML/RMR paths. Tested as a per-path weight it **fails** (below, and in both staple systems
of §9.1), so the default is rejection counts only (`--weights rejections`). For staple
paths, use them **with the mirrored pieces** (`--reversed`, §9.1): with forward pieces
only the shot LML/RMR paths are under-represented.

**Evidence** (exact committor, stopped Z_q z-score, same path subset):

| Weights | max \|z\| |
|---|---|
| none | 9.1 (fails near A, where shooting moves are rejected most) |
| rejection counts | **2.0** |
| staple (rejections × HA factor) | 5.5 |

Fits agree: RMS vs exact 0.013/0.005 (rejections), 0.016/0.011 (none), 0.024/0.014 (staple).

---

## 5. Stopped Z_q

**Problem.** The standard Z_q drops every window $[t, t+\Delta t]$ that runs past the end
of its segment. That is harmless for an MD run cut at an arbitrary time, but path segments
end *because of what they did*: they exit through L/R, complete a turn, or reach A/B. The
dropped windows are exactly those of frames about to exit, so the remaining windows
drift away from the exits on average. The standard Z_q is non-flat and lag-dependent
**even for the exact committor**. obs-vs-pred, ROC, cross-entropy, mse and AUC have the
same problem: they only count frames whose segment reaches A or B.

**Fix: stop the window instead of dropping it.** With $\tau_t$ the first frame $\ge t$ that
is in A/B or ends the segment,

$$Z(x, \Delta t) = \frac{1}{\Delta t}\sum_{t:\; q(x_t) \le x,\; x_t \notin A\cup B} w_t\,\Big[q\big(x_{\min(t+\Delta t,\ \tau_t)}\big) - q(x_t)\Big].$$

Picture it as **padding every segment after its end with copies of its last frame**: after
the end, q stays where it was. For the committor, $Z \approx 0$ (flat) at every $\Delta t$.

**Why this is not an assumption that the system stops moving.** Split the real change:

$$q(x_{t+\Delta t}) - q(x_t) = \underbrace{\big[q(x_\tau) - q(x_t)\big]}_{\text{in the data}} + \underbrace{\big[q(x_{t+\Delta t}) - q(x_\tau)\big]}_{\text{not observed}}.$$

The committor is a fair bet from any point on, including $\tau$, so the unobserved part has
zero mean whatever the system does after $\tau$ (optional stopping theorem). Leaving it out
does not shift the average; it only removes noise that was never measured. The library
already does the same at A/B (q counted as 0/1 after entering); L/R and turn ends just use
$q(x_\tau)$ instead of 0/1.

Requirements: the segment end must be a stopping rule (true for L/R exit, turn, A/B), and
the steps up to it must be unbiased (§3, §4).

What is lost: at lag $\Delta t$ a window hitting $\tau$ early only covers $\tau - t$
frames, so long-lag memory effects are probed only by segments long enough to have them.
That is a limit of the data, not a bias.

**Why not just use short lags of the standard Z_q?** At lag $\Delta t$ every segment loses
its last $\Delta t$ frames, so the bias grows with $\Delta t$ / segment length. On
`sim_istar0br10intf` (median segment 59 frames) it is invisible up to $\Delta t \approx 4$–8
and clear from 16 on (z = 6.3 at 16, 10.1 at 32). Short lags are also the weakest test (the
fit enforces $\Delta t = 1$), and the safe cutoff changes with every data set. Up to
$\Delta t \approx 4$ the two versions give identical numbers: the stopped Z_q is the same
quantity, corrected where the old one breaks.

---

## 6. Standard error and the convergence criterion

Z sums over ~10⁶ frames, so even the exact committor gives a wiggly Z. To judge it:

- Segments are independent, so $\mathrm{Var}\,Z(x) = \sum_{\text{segments}} S_{\text{seg}}(x)^2$,
  with $S_{\text{seg}}(x)$ the segment's own contribution up to $x$.
- **z-score** = Z / standard error; it stays within about ±2 for an RC consistent with the
  committor, at every q and lag.
- Computed sparsely (sort contributions by (segment, bin), running sums), so memory grows
  with the number of frames, not segments × bins.
- The first 5 bins next to A are left out of the maximum (few frames, unreliable error).

New metrics (usable in `metrics_print`):

| Name | Printed as | Meaning |
|---|---|---|
| `max_z_zq_stopped` | `zqs_z` | worst \|z\| over q and lags — **the convergence criterion** (≲ 2) |
| `max_sd_zq_stopped` | `sdzqs` | worst standard deviation of stopped Z over q |

`fit_transform(save_min_metric='max_z_zq_stopped')` saves the RC with the lowest `zqs_z` in
`r_traj_min_sd_zq`.

**Evidence** (synthetic: ±1 random walk on a lattice, segments ending at random window
exits, exact committor x/N, 4 seeds): exact q `zqs_z` 1.1–1.7; wrong RC (q²) ≈ 10; the
standard drop-the-window Z_q on the **exact** q 9–13.

---

### 6.1 What `zqs_z` can and cannot tell (passes while the committor is wrong)

`zqs_z` tests whether the fitted q is a fair bet *on the data it was fitted to*: for every
window (start t, stopped at A/B or at the end of the piece), q at the stop minus q at the
start averages to zero, per q bin and lag. That is necessary for the committor, but on
path pieces it is far from sufficient. Cases in this project where it passed and the
committor was wrong, or the other way round:

| Case | `zqs_z` (own data) | Error vs exact / shooting | Why the test misses it |
|---|---|---|---|
| 2D Z staple, both pieces truncated at 200 frames (§9.3) | **0.70** (best of all) | RMS 0.075 | 75% of the frames removed; few windows can reach A/B within 200 frames (not counted), so q is mostly compared with itself |
| 2D Z staple, forward pieces, `staple` weights (§9.3) | 1.25 | RMS 0.055 | the data are biased; the fit is consistent with the biased data |
| 2D Z staple, forward pieces, rejection weights (§9.3) | 1.76 | RMS 0.045 | same (the exact q fails its data test, §9.1) |
| 2D Z staple, both pieces, rejection weights (§9.3) | **2.73** (fails) | **RMS 0.005** (best) | more data, smaller error bars: the same small residuals give larger z |
| 1D flat staple, forward vs both pieces (§9.3) | 1.12 vs 1.42 | RMS 0.0068 vs 0.0022 | same as above, in reverse order |
| 2D Z staple, both pieces, 1500 paths/ens. (§9.2) | 1.36 | plateau +0.031 | a uniform shift of q where few pieces reach A/B does not change the increments |
| 2D Z long MD, NPq | Z_q flat at N_AB, `max_sd_zq` ≈ 1 | plateau +0.05 (16 seeds) / −0.09 (new run) | the data (37 or 16 transitions) fix the plateau level only to ±0.05–0.1 |
| 1D well staple, mirrored, lag 1 (§10) | worst \|z\| 1.2–20 between chunks | RMS 0.030–0.052, not monotone | the test fluctuates with the fit; the exact q itself fails at short lags (grid) |
| Curved channel, infretis staple, 1500 rows of the chain (§15.2) | 1.54–2.00 | λ-profile max +0.15 | short chain: correlated MC paths, so the error bars are too small (exact q 3.4–5.1); full run: fit 0.026 off |
| Curved channel, RPE path weights (§15.2) | 3.3–5.0 | right only by offsetting errors | RPE weights cut the ESS 10–19×; the exact q fails worse under them |

**Why.**
1. *Self-consistency only.* The test uses the same data as the fit. Biased data (wrong
   weights, forward pieces only) give a biased fit that is consistent with them. Only a
   test with an external reference, e.g. the **exact committor on the data** (§9.1), shows
   that the data are off.
2. *Power comes only from windows that reach A or B.* A window that ends inside the
   interface range is compared with the fit's own value there. An error that the
   increments do not see is invisible: a uniform shift of q in a region that pieces
   rarely leave towards A/B (the Z plateau), errors along slow directions (energy at low
   friction, §10.1), and everything beyond the longest piece (truncation). Truncating
   pieces makes `zqs_z` *look better* while removing exactly the information that fixes
   the levels.
3. *It is a z-score.* Dividing by the standard error makes it depend on the data size and
   on the spread of the weights. More frames → smaller error bars → larger z for the same
   residual; heavy or uneven weights → larger error bars → smaller z. `zqs_z` is therefore
   **not comparable between data sets** (data preparations, subsets, truncations), only
   between fits of the same data.
4. *It is the maximum over ~200 q bins × ~10 lags* of a heavy-tailed quantity (a few
   heavy paths dominate the variance, §9.2): the exact committor reaches |z| ≈ 3 on clean
   synthetic data, and a single chunk can jump (well staple). The threshold 2 is not
   calibrated.

**How to use it.** `zqs_z` ≫ 2 still flags a fit that is not converged or a CV set that is
not Markovian; `zqs_z` ≲ 2–3 means "consistent with these data", not "correct". Add:
- the exact committor (or shooting at a few hundred frames, `toy2d.shoot`) put through the
  same test, as a calibration of the data and of the threshold;
- independent halves of the paths, or several path seeds: their spread is the
  uncertainty of the regions the test cannot see (plateaus);
- an independent quantity that pins the levels, e.g. the TIS crossing probabilities
  (open, §11);
- never rank data preparations by their own `zqs_z`.

### 6.2 How the stopped Z_q, its error and `zqs_z` are computed (`metrics_tis.py`)

For a fitted q per frame, a lag Δt (frames) and 200 bins of q on [0, 1]:

1. **Stop index.** τ_t = the first frame ≥ t of the same piece that is in A or B, or the
   piece's last frame (`stop_index`, a reverse running minimum).
2. **One contribution per frame outside A and B:**
   c_t = w_t [q(min(t + Δt, τ_t)) − q(t)] / Δt, with w_t the path weight. It goes into the
   bin of q(t).
3. **Profile:** Z(x, Δt) = Σ_{t: q(t) ≤ x} c_t, the cumulative sum over the bins. For the
   committor E[c_t | x_t] = 0 (optional stopping), so Z ≈ 0 at every x.
4. **Standard error:** the frames are grouped into independent units g (`g_traj`: one
   group per path, so a path's forward and mirrored pieces count as one unit; default one
   per piece). With S_g(x) = Σ_{t ∈ g, q(t) ≤ x} c_t, the group's own part of Z,
   σ²(x) = Σ_g S_g(x)². This is a cluster-robust variance: any correlation within a path
   is included exactly; groups are assumed independent, and the mean is taken as 0 (the
   null hypothesis), so a real bias also enlarges σ.
5. **z(x, Δt) = Z/σ**, and **`zqs_z` = max |z|** over the bins (leaving out the 5 next to
   A, q < 0.025) and over the lags 1, 2, 4, …, 2¹⁵. `sdzqs` (`max_sd_zq_stopped`) is the
   largest standard deviation of the unnormalized Z over x.

What the weights and groups imply:
- A path that is repeated in the MC chain (rejections) enters once with its repeat count as
  weight: correct for the mean, and its variance counts it as one unit, as it should.
- Paths are **not** fully independent in an MC chain: consecutive paths share shooting
  points and history, and the per-block z-scores in §9.2 move together from block to
  block. σ is then too small and z too large. Using blocks of consecutive MC cycles as
  groups (instead of single paths) would give an honest σ.
- Even for the exact committor, the maximum of |z| over ~200 correlated bins × 16 lags is
  expected around 3, not ≲ 2 (an estimate: for independent normals it would be about
  √(2 ln N) ≈ 4 with N ≈ 3000; the correlations along x and between lags lower it). That
  agrees with |z| ≈ 3 for the exact committor on clean synthetic data (§9.2). A calibrated threshold is about 3–3.5, or better the value of the exact
  committor on the same data.

### 6.3 The dropped-window Z_q, and Z without the standard error

**Dropped windows (the original `comp_zq`).** It leaves out every window that runs past
the end of its piece. Pieces end because of what they did (interface exit, turn, A/B), so
the dropped windows are those of frames about to exit: the kept ones are selected on
their future. It is biased **for the exact committor too**, and the bias grows with
Δt / piece length: lattice test |z| 9–13 for the exact q (§6); `sim_istar0br10intf` −5 at
Δt = 4 and −18 at Δt = 8 (§8). It is reliable only at lags where the dropped fraction
(printed in the TIS plot legend) is a few percent, in practice Δt ≤ 2, and those short
lags are the weakest test, since the fit itself enforces Δt = 1. With A/B traps the A/B
ends are no longer dropped, but the interface ends still are. Use it only for the shortest
lags, and never as a convergence criterion for path data.

**Z without dividing by σ** (`sdzqs`, or max |Z|). Dividing by σ does not cause the blind
spots of §6.1; they come from testing the fit on its own data. Without σ:
- Z has no scale. It grows with the amount of data, the weights and the lag, so there is
  no threshold for "too large".
- It cannot tell noise from bias: in a sparsely sampled q range one heavy path makes Z
  large although nothing is wrong.
- It is fine for comparing **fits of the same data** (seeds, iterations, envelope): lower
  is more consistent, and the noise level is the same for all of them.
- A scale that is interpretable: divide Z by the weighted number of windows that end in B
  (or A). Then Z ≈ the bias in q times the share of those windows that started in the
  region. That is close to what the per-band martingale test of §9.2 measures.

**Poisson length trap (`set_poisson_traj_length_trap`) does not help for path pieces.** For MD cut
into pieces by a clock independent of the state, a window is kept iff the clock has not rung
before t+Δt, which is independent of Δq, so E[Δq · 1{kept}] = 0. Pieces that end in A/B were not
cut by the clock; the Poisson trap gives them a random exponential continuation so they are
thinned at the same rate. For TIS pieces the other ends (69% of the pieces on the 2D Z) are
stopping times of the dynamics (the M cut, the path end), so by optional stopping the windows
dropped there carry E[(q(τ) − q(t)) 1{τ ≤ t+Δt, free end}] ≠ 0, and the trap only changes the A/B
ends. Test with the exact committor on `istarz_br_g10_reversed` (`examples/figures_by_potential/2d_zpot/brownian_g10/checks/poisson_trap/`),
max_q |Z(Δt) − Z(1)| at Δt = 4, 16, 64, 256, 1024, 4096:

| | 4 | 16 | 64 | 256 | 1024 | 4096 |
|---|---|---|---|---|---|---|
| fixed trap 2^16 (current) | 8.8 | 15.9 | 34.2 | 72.5 | 35.2 | 24.9 |
| Poisson trap (two draws) | 8.8 | 15.9 | 34.2 | 73 | 69 | 21 |
| stopped Z_q | 4.2 | 7.1 | 10.6 | 18.7 | 12.0 | 17.6 |

The Poisson trap equals the fixed trap up to Δt = 64 and is worse at 1024; at 4096 it is flat at 0
only because nearly all windows are dropped (mean continuation 355 frames). The stopped Z_q stays
within |Z/σ| ≤ 2.0 at every lag.

### 6.4 More rigorous checks for path data

No test on the fitted data can detect what the data do not determine (a plateau level that
few pieces fix, §9.2). A rigorous assessment therefore needs either an error bar on q, or
information the fit did not use.

1. **Shooting at sampled frames (the reference standard).** Choose a few hundred frames
   between A and B, run 100–200 new trajectories from each with the engine, and compare:
   χ² = Σ_i (q_fit,i − q_shoot,i)² / se_i², which should be about the number of frames.
   Model-free, with exact error bars, and it checks levels as well as shapes. Cheap for
   toy systems (`toy2d.shoot`: 300 frames × 200 shots in about 5 s); for real systems it
   is a short extra simulation with the same engine.
2. **Error bars by resampling.** Fit independent subsets of the paths (halves, path
   seeds) or blocks of MC cycles (block bootstrap). The spread is the honest uncertainty,
   including the plateau. Costs a few fits.
3. **TIS crossing probabilities as a level check.** For trajectories leaving A, the
   flux-weighted average of q over the points where they first cross λ_i equals
   P_A(λ_B | λ_i), the TIS crossing probability from λ_i to B. TIS estimates it without
   any committor fit, so it pins the levels exactly where the stopped Z_q is blind. The
   first-crossing points from A are directly available in RETIS [i⁺] ensembles; for
   staple data it is implemented with the tistools iSTAR MSM (§6.5), which relies on its
   memory-loss assumption.
4. **The stopped Z_q, improved:** groups = blocks of MC cycles (honest σ); a calibrated
   threshold (the exact or a shooting-checked q on the same data, or about 3–3.5); and
   report it per lag rather than only the maximum. It remains a necessary condition, not
   a sufficient one.

### 6.5 The level check with the iSTAR turn-to-turn MSM (`examples/crossing_check.py`)

**Idea.** By the strong Markov property, the committor averaged over the phase points where
trajectories cross an interface (in a given direction, coming from a given turn) is exactly
the probability that, after such a crossing, B is reached before A. TIS estimates that
probability from the path ensembles without any committor: the tistools iSTAR MSM
(`istar_analysis`) has states "turned at λ_j, heading right/left", estimates from the turn
interfaces of the staple paths
q_t[j][k] = P(reach λ_k | last turn at λ_j, λ_{k∓1} reached), and solves for the
committor z of each state. So a fitted q can be compared with numbers it was not fitted to.
These numbers come from how far whole paths get, which is exactly what fixes the level of q
on a plateau.

**Computation.**
1. *MSM*: `istar_msm`: tistools `compute_weight_matrices` → `get_transition_probs_weights`
   (gives q_t) → `construct_M_istar` → `global_pcross_msm_star` (gives z). Use the tistools
   default **staple** weights here. On the 1D test the rejection weights gave errors up to
   0.015; the staple weights reproduce the exact values. For the frames of the fit it is the
   other way round (§4, §9.3).
2. *Crossings in the committor data*: every piece starts at a crossing of its ensemble's
   middle interface λ_m. The direction is the side of λ_m the start frame lies on. The turn
   the trajectory came from is the extremum of the partner piece (the same path read the
   other way): j with min ∈ [λ_{j−1}, λ_j] for upward crossings, or max ∈ [λ_j, λ_{j+1}] for
   downward ones (`crossings`).
3. *MSM prediction per crossing* (`predicted_committor`), for an upward crossing coming
   from turn j < m:
   C = Σ_{k=m}^{N−2} Π_{l=m+1}^{k} q_t[j][l] · (1 − q_t[j][k+1]) · z[k, heading left]
   + Π_{l=m+1}^{N−1} q_t[j][l]. Downward crossings are the mirror image, with reaching A
   counting 0.
4. *Comparison* (`compare`): per (interface, direction), the path-weighted mean of q over
   the crossing frames against the mean of C. Errors: bootstrap over paths for the means;
   for the MSM, 4 blocks of MC cycles. Summary: χ² of (mean q − MSM) over the cells.

**Results** (`crossing_check/` in `examples/figures_by_potential/1d_flat/brownian_staple/`, `2d_zpot/brownian_g10/checks/` and `2d_curved_channel/brownian_g10/checks/`):

| Run | Exact committor − MSM | What the check can tell |
|---|---|---|
| 1D flat staple (`run_1d.py`), 1000 paths/ens. | ≤ 0.005 at all 15 (interface, direction) cells | memory loss is exact in 1D: the implementation is right, and levels are tested to ~0.005 |
| curved channel, Brownian, 2000-cycle test run (`run_cc.py`) | RMS 0.020, χ² 27 for 17 cells; largest −0.05 at the two interfaces next to the saddle (MSM noise ±0.02 per cell) | the fit (RMS 0.015 vs exact): χ² 20. The exact committor shifted by +0.03 where 0.5 < q < 0.95: χ² 34.5 (not separable from the exact one); shifted by +0.06: χ² 79 (detected) |
| 2D Brownian Z (`run_z.py`), all cycles | up to +0.43 (e.g. at λ = 0.61: exact 0.69, MSM 0.30) | nothing: y-interfaces cut across the 45° ridge, so where a trajectory crosses (x) matters and the turn-to-turn MSM loses it. The MSM, not the fit, is off |

**Use and limits.** This is the only check found so far that tests the level of q from the
path data alone, without extra simulation. Its resolution is the noise of the MSM (it
shrinks with more cycles; ±0.02 per cell for 2000 cycles) plus its memory-loss error,
which depends on how well the order parameter's interfaces separate the dynamics. Where
the MSM is valid (1D, and roughly the curved channel away from the saddle), a fit that
disagrees with it at many interfaces has a level error. Where the MSM is not valid (the Z
potential), disagreement says nothing about the fit. On the Z run this also implies that
the iSTAR crossing probability of that run is probably biased (not checked against the
rate directly).

## 7. Stopped observed-vs-predicted

The usual plot needs an A/B outcome per frame, which most path segments do not have. The
stopped version uses the value where the window stops as the outcome: 0 or 1 if the
segment reaches A or B, else q at the segment end. Bin by $q(x_t)$; for the committor the
mean outcome equals the prediction. When every segment ends in A or B, it reduces to the
usual plot. It is much less sensitive than the z-scored Z_q (both the exact and the fitted
q sat on the diagonal within 0.011), so it is a sanity check, not the criterion.

---

## 8. A/B ends as traps ("padding") and the original Z_q at short lags

The library's own `comp_zq` also drops windows that **reach A or B** near the end of a
segment: path segments end at their first A/B frame, and the A/B term requires the
segment to continue for $\Delta t$ more frames (`delta_i_to_end >= dt`). This produced
steps at q ≈ 0 and q ≈ 1 even at $\Delta t = 2$.

**Fix:** the scripts call the library's existing
`set_fixed_traj_length_trap(boundary0 | boundary1, 2**16)`, which treats segments ending
in A/B as staying there (padding their distance-to-end). This also makes the printed `dr2`
count transitions into A/B.

With that, the original Z_q is plotted at short lags (Δt = 1, 2, 4, 8) next to the stopped
one, each lag labelled with the share of windows it drops (`dropped_fraction`). On
`sim_istar0br10intf` it is usable up to Δt ≈ 2; beyond that the L/R/turn-end bias appears
(−5 at Δt = 4, −18 at Δt = 8).

**First TIS panel vs the `feps` Z_q.** Both use `cut_profiles.comp_zq` (windows past an
interface end dropped, A/B ends kept through the traps; `comp_zq` takes `w_traj` and weights each
window by its start frame). The TIS panel shows lags 1, 2, 4, 8 with the path weights and the
dropped fraction; `feps` shows all lags 1..2^15. Until 2026-11-09 `plots_feps` passed no weights
(and the cupy `plots.plot_zq` did not hand its `w_traj` on to `comp_zq`), so for path data the
`feps` Z_q counted every accepted path once and differed from the TIS panel already at Δt = 1.
Now both `plots_feps` versions pass `path_weights` (None for MD, so MD plots are unchanged), to
the F(q) panels as well. Effect on the saved fits (`examples/feps_weighted.py`, figures
`feps_weighted*.png` next to each `committor.npz`): on the 2D Z the short-lag bump of +50..+60 at
q ≈ 0.85 disappears; on the curved channel the lag 1-8 hump of +80 (Brownian) / +100 (Langevin)
drops to about 0 (±10 / ±25); F(q) hardly changes. With the exact q on the 2D Z data, max |Z| at
Δt = 1 is 69 without and 21 with weights, and the weighted `comp_zq` equals the stopped Z_q at
Δt = 1 (figure `examples/figures_by_potential/2d_zpot/brownian_g10/checks/zq_weights/zpot_exact_q.png`). The long lags (≳ 64) stay large
with or without weights, because of the dropped windows: read those from the stopped Z_q.

### 8.1 Which value Z_q converges to: N_AB, 0, or something else

The criterion is always the same: for the committor, Z_q is **flat in q and the same at every
lag**. The *level* it is flat at is not a property of the method (NPq or NPNEq) but of the
data: which boundary departures the segments contain.

**Why.** Z_q(x, Δt) adds up the forward change of q over windows of length Δt, from all
frames at or below the level x (windows that reach A or B stop there). For the committor:

- A window that starts **outside A and B** has zero expected change (fair bet). Over many
  windows these frames add only noise, whatever their distribution.
- A window that starts **inside A** (q = 0) and runs into an excursion has a nonzero change:
  summed over the windows of one departure, an excursion that reaches B adds **1**, one that
  falls back into A adds 0. These frames are at q = 0, so they count for every level x > 0.
- Frames inside B have q = 1 and only enter at x = 1, so B→A departures do not count.

So the converged value is the **(weighted) number of A→B departures whose last A frame is
in the data**, at every q and lag:

| Data | Converged Z_q of the committor | Why |
|---|---|---|
| Long equilibrium MD, one or several seeds | **N_AB**, the number of A→B transitions (summed over seeds) | every A→B transition starts from an A frame in the data |
| MD cut into excursions (frames outside A/B plus the A/B frame before and after each), with `set_boundary_traps()` | **N_AB**, identical to the continuous run | frames dwelling inside A/B contribute exactly 0, so removing them changes nothing |
| Same, **without** traps | falls below N_AB at large lags (artifact) | the boundary terms of frames within Δt of a segment edge are dropped (§8) |
| TIS / REPPTIS / staple paths cut at t\* | **0** | no segment starts inside A, so only zero-mean terms remain. The stopped Z_q (§5) leaves A/B frames out by construction and is 0 too |
| Uncut paths (`--no-cut`) | some positive value, not a valid test | segments do start at A, but the frames before the M crossing are conditioned on crossing M (§3), so the departures are not a fair sample |
| Short trajectories started from arbitrary points (shooting, swarms) | number of segments that start in A and reach B, usually ≈ 0 | same rule |

With path weights every count is weighted.

**Noise.** The level is a count, so at short lags it fluctuates by roughly its own square
root. With N_AB = 37 the exact committor's Z_q ranged over 25–42 at Δt = 1–256. With a
target of 0, the spread is all there is to judge, which is why path data use the z-score
(§6) and not the raw value.

**Telling a real failure from an artifact.**

- *Converged:* flat in q, all lags at the same level (N_AB, 0, …) within the noise.
- *Truncation artifact:* curves fall towards 0 as Δt grows, more strongly near q = 1 or
  near segment ends, also for the exact committor. Check `dropped_fraction` (path data) or
  use traps (MD excursions, A/B ends of paths).
- *Not the committor:* a slope in q, or lags that disagree beyond the noise, after the
  artifacts above are removed. Examples: `zqs_z` ≈ 10 for q², ≈ 18 for positions-only
  underdamped fits (§10).

**Evidence** (2D Brownian Z potential, 16-seed long MD, A: y ≤ 0.1, B: y ≥ 0.85, 37 A→B and
37 B→A transitions, 4.6M rows in 205k excursions;
`examples/figures_by_potential/2d_zpot/brownian_g10/reference_and_analyses/npq_md/zq_traps.png`):

- Without traps the plotted Z_q sat at 9–36 depending on Δt and dropped towards 0 above
  q ≈ 0.7 for Δt = 4–256.
- With `set_boundary_traps()`: NPq Z_q flat in q, ≈ 30 at Δt = 1 rising to 36.9 at
  Δt = 32768. The exact committor gives 36.8–37.15 at Δt = 32768.
- Excursions with traps reproduce the continuous trajectory's Z_q to every printed digit
  (seed 1, all lags; `tests/test_boundary_traps.py` checks it to 1e-6 in both backends).

**Code.** `CommittorNE.set_boundary_traps(trap_boundary=None)` (both backends) treats every
segment that starts or ends in A/B as continuing there indefinitely
(`FutureBoundary.set_distance_to_end_trap`, `PastBoundary.set_distance_from_start_trap`).
It changes the Z_q-based metrics and plots, not the fit. `set_fixed_traj_length_trap`
(above) pads only the end side, which is enough for paths cut at t\* (they never start in
A/B), but not for MD excursions.

---

## 9. Optional: time-reversed pieces

The cut discards the frames before t\*. For **time-reversible dynamics at equilibrium**
they can be recovered by reading the path backwards: in reversed time the M condition is
met at the **last** M crossing of the core, and the path start is a stopping rule (window
exit, completed turn of the backward extension, or A). So each path gives

```
forward : [first M crossing of the core → end]     read forward
reversed: [start → last M crossing of the core]     read backwards
```

- Both pieces get the path's weight. They share frames, so they form one **independence
  group** (`group_traj`) for the standard error and the random-halves split (without
  grouping the z-scores came out ~10% too large).
- Velocity columns (`v_ord`) are negated in reversed pieces; other CVs must be even under
  time reversal.
- Not valid for driven / non-equilibrium dynamics.

**Evidence** (exact committor and fits, 4 subsets each):

| Run | max \|z\| exact q: forward → +reversed | fit RMS vs exact (mean) |
|---|---|---|
| REPPTIS `sim_repptis0br_ys` | no worse (fwd 1.7–3.5, rev 1.6–2.5) | 0.0128 → **0.0064** |
| staple `sim_istar0br10intf` | 2.1 → 2.9 (size-matched forward-only control: 2.1) | 0.0086 → 0.0066 (mixed) |

The staple row above was on a small subset and is within noise. Larger tests (§9.1)
reverse that conclusion: **use `--reversed` with rejection weights for staple paths as
well**. On the 2D Brownian Z run it is required; on the 1D flat run it is harmless.

**Caveat (§15.2):** the mirrored pieces assume reversible dynamics, and the Euler–Maruyama integrator of the toy runs
is only approximately reversible. With mirrored pieces cut from brute-force curved-channel MD, the exact q fails the
stopped Z_q more strongly the more data there is (max |z| 4.7 → 7.5 at 1.8M → 4.7M frames), and forward pieces pass.
The bias is small, but at millions of frames it is detectable; compare with a forward-only fit there.

### 9.1 Staple paths: forward vs both pieces (2D Brownian Z, `sim_istarz_br_g10`)

> **Revised by §9.2.** The z-score evidence below is weaker than it looks: the test's error
> is dominated by a few heavy paths, and on clean data the exact committor already reaches
> |z| ≈ 3. What holds: adding the mirrored pieces with rejection weights improves the fit,
> and the `staple` weighting is wrong. What changed: the remaining plateau offset is mostly
> statistical (§9.2).

**Symptom.** The staple NPNEq fit (forward pieces only, rejection weights, 3000 paths per
ensemble) put the plateau behind the 45° ridge 0.05–0.07 too high. Shooting with the toytis
engine confirmed the reference committor (1200 trajectories per point, ±0.014). The fit's
stopped Z_q sat at ≈ −3 at the longest lags for every q below the plateau.

**Diagnosis: test the data with the exact committor.** Put the exact committor into the
stopped Z_q z-score of the *data*. If the exact committor fails, the data (weights, cut,
pieces) are biased and no fit can be right. This takes about a minute and needs no fit
(`examples/figures_by_potential/2d_zpot/brownian_g10/reference_and_analyses/staple_check.py`, `staple_split.py`, `staple_wscan.py`,
`staple_reversed.py`).

| Exact committor on the staple data | Worst z, plateau (lags 1, 16, 256, 4096) | Worst z, next to A/B |
|---|---|---|
| rejection weights, forward only (as fitted) | +3.0 +2.8 +3.3 +2.6 | +2.1 +1.9 +1.8 +2.4 |
| **rejection weights, forward + mirrored** | **+1.6 +1.2 +0.7 +1.4** | **−0.9 −1.2 −0.8 +1.3** |
| staple weights, forward only | −2.1 −2.2 +2.3 +1.5 | −3.2 −3.2 −2.6 −1.6 |
| staple weights, forward + mirrored | −3.9 −4.1 −3.9 −1.9 | −5.6 −5.6 −5.0 −2.0 |
| all weights 1, forward only | about +6 | |

(1500 paths per ensemble, seed 0, for the four main rows.)
- Forward pieces only: the excess on the plateau comes from the ensembles past the ridge
  (006–009, M = 0.45–0.69). It is present in both halves of the paths, so it is systematic.
- A high-acceptance factor f on shot LML/RMR paths (about half of the paths in ensembles
  003–009), applied to forward pieces only, moves the result steadily from +3 (f = 1) to −3
  (f = 2); f ≈ 1.25–1.5 nearly passes. Rejection weights with both pieces pass without a
  tuned factor. Reading: each accepted path must contribute both halves around its M
  crossings, and the factor 2 of `get_weights_staple` is the whole-path counterpart of the
  same correction. This reading is not yet derived from the staple move rules.
- 1D flat staple run (`sim_istar0br10intf`, 6000 paths per ensemble, exact linear committor):
  rejection weights pass with and without mirrored pieces (within ±2 at lags ≥ 16; both
  +3.7 at lag 1 right next to A). Staple weights fail either way (+6 to +9).

**Refit** with `--reversed`, rejection weights, 1500 paths per ensemble (20.9M frames),
otherwise the same settings (`examples/figures_by_potential/2d_zpot/brownian_g10/staple/reversed/`). Settings of both
fits: CVs (y, x), library lag-1 update, gamma 0.1, envelope 0.01, ny 6, A/B traps;
`load_tis_data_cupy.py`, no random seed (forward only: 3000 paths/ens.; mirrored: subset
seed 0). The forward-only fit ran twice; 3.23 is the first run, whose q was lost; the q
used for every comparison is the rerun's (`zqs_z` 3.05).

| | Forward only (3000 paths/ens.) | **Forward + mirrored (1500 paths/ens.)** |
|---|---|---|
| `zqs_z` after 10000 iterations | 3.23 (first run; rerun 3.05) | **1.36** |
| RMS − exact per bin | 0.058 | **0.025** |
| mean (fit − exact) on the plateau | +0.061 | **+0.023** |
| q at the shooting points (0.639, 0.664, 0.698, 0.747) | 0.707 0.738 0.754 0.799 | 0.665 0.700 0.715 0.767 |

Continued to 25000 iterations the fit converged at +0.031 (RMS 0.029, `zqs_z` 1.36): §9.2.

**The long MD of the same system** also overshot the plateau (+0.05–0.07 with NPq). There
the cause is the data: 32768 independent GPU walkers give 4.30·10⁷ ± 4% steps per A→B
transition, matching the reference (4.4·10⁷), while the 16-seed MD had 37 A→B transitions
where ~25 were expected (+2.5σ). Fits on the two halves of the MD give +0.031 and +0.079,
independent of the fit lag (1, 10, 50 rows) and of the envelope schedule
(`examples/figures_by_potential/2d_zpot/brownian_g10/reference_and_analyses/lag_md.py`, `rate_walkers.py`). With 37 transitions the
plateau level is uncertain by several hundredths.

**Reproduced from scratch with other seeds (5 Nov,
`examples/base_documented_2d_brownian_staple.ipynb`, figures `examples/figures_by_potential/2d_zpot/brownian_g10/staple/notebook/`).**
Forward pieces only (3000 paths/ens.), 1000 warm-up iterations at envelope 1, then 15000 at
envelope 0.01, gamma 0.1: q at the shooting points 0.718 / 0.749 / 0.763 / 0.807 (shooting
0.639 / 0.664 / 0.698 / 0.747), RMS 0.061 per row: the forward-only overshoot does not
depend on the fit seed or on a warm-up. A later run of the same notebook with mirrored
pieces (2000 paths/ens., path-subset seed 1, 27.9M frames, fit seed 3) shows RMS 0.039 and
`zqs_z` ≈ 1.9 in its saved figures (the notebook outputs were not saved). Note: path seed 1
draws its 2000 paths from the same ~3000-path copy as the other fits, so it is **not an
independent data set**.

**Long MD with NPq, longer and at a smaller envelope (5 Nov,
`examples/base_documented_2d_brownian_md.ipynb`, `examples/figures_by_potential/2d_zpot/brownian_g10/md/seeds/`).**
Same 16 seeds and kept rows as before (4.62M rows, 37 A→B), `set_boundary_traps`, ny 6;
1000 warm-up iterations at envelope 1, then 15000 at envelope 0.001, gamma 0.1 (NPq ignores
gamma). RMS(fit − exact) per row for 0.05 < q < 0.95: 0.053 after the warm-up, 0.062 at
16000 iterations (per bin 0.049; seed 3: 0.050). The plateau stays ~+0.05 above exact, as
with envelope 0.01: a smaller envelope and more iterations do not remove it, consistent
with a fluctuation of this data set (§9.2) rather than a fit problem.

**A new MD run of the same system (6 Nov, same notebook):** 1.06·10⁹ steps generated on the
GPU (one row per 20 steps, 4.46M kept rows), **16 A→B transitions**. NPq (envelope 0.001,
1000 + 15000 iterations, seed 6) gives RMS 0.084 per row against the exact committor, and
here the fit is **below** the exact committor on the plateau. The model-free fractions of
excursions entering a band of exact q that reach B are below the exact values too:

| Band of exact q | Excursions | Reach B (data) | NPq at entry | Exact at entry |
|---|---|---|---|---|
| 0.20–0.40 | 53 | 0.11 ± 0.04 | 0.21 | 0.30 |
| 0.40–0.55 | 39 | 0.33 ± 0.08 | 0.38 | 0.50 |
| 0.55–0.70 | 65 | 0.54 ± 0.06 | 0.56 | 0.65 |
| 0.70–0.85 | 92 | 0.73 ± 0.05 | 0.76 | 0.80 |

So one MD sample overshoots the plateau (+0.05, 37 transitions) and another undershoots it
(−0.09, 16 transitions): the NPq fits follow their data, and a few tens of transitions
pin the plateau level only to about ±0.05–0.1. This confirms the statistical reading of §9.2.

### 9.2 How well do cut path pieces determine the committor? (2D Brownian Z)

Overnight tests (`examples/figures_by_potential/2d_zpot/brownian_g10/reference_and_analyses/synth*`, `martingale_*.py`,
`istarz_br_g10_reversed/half_fits.py`, `lag_halves.py`). Summary first:

- **The method works:** on clean synthetic data (30000 GPU walkers started uniformly between A
  and B, run until absorbed, saved every 50 steps; exact committor known), NPNEq with the
  staple settings converges within 2500 iterations to the exact committor (plateau −0.007,
  the reference's own interpolation error).
- **Pieces that end at interfaces fix the plateau level only weakly.** The plateau is set
  by the pieces that reach A or B, and few do: of the staple pieces entering the plateau,
  3% (q 0.55–0.7) and 19% (q 0.7–0.85) reach A or B. A uniform shift of q on the plateau
  hardly changes the one-step increments of the other pieces.
- **Consequence:** fits of the staple data scatter by about ±0.02–0.03 in the plateau
  level between independent halves of 7500 paths; this is statistical, not a bias of
  the method, and a longer fit lag does not reduce it.

| Plateau (fit − exact) | lag 1 | longer lag |
|---|---|---|
| synthetic walkers, run until absorbed (5.2M frames) | −0.007 | |
| synthetic walkers **cut at interfaces** like path pieces (all, 30000 pieces) | −0.015 | |
| — even half / odd half | −0.040 / +0.009 | −0.031 / +0.031 (lag 10 rows = 500 steps) |
| staple, forward + mirrored, 1500 paths/ens. | +0.031 | |
| — even half / odd half (7500 paths each) | +0.049 / +0.014 | +0.034 / +0.016 (lag 50) |
| staple, forward + mirrored, 2250 paths/ens. (31.5M frames) | | +0.022 (lag 50) |
| staple, forward pieces only, 3000 paths/ens. | +0.061 | |

Settings (all: CVs (y, x), gamma 0.1, envelope 0.01, ny 6; §14): lag-1 fits use the library
update with lazy basis and A/B traps (synthetic uncut 2500, cut 10000 iterations; staple
1500 paths/ens. 25000; staple halves 25000 / 22500, stopped when the plateau changed by
< 0.001); longer lags use the stopped-window update without traps (synthetic lag 10:
7500 iterations; staple lag 50: 3000).

The cut synthetic pieces have no weights, no staple moves and no mirrored pieces, so the
spread there comes from "pieces end at interfaces" alone. (They also have only 10% of the
frames of the uncut walkers; less data adds to the spread.)

**Calibrating the tests.**
- Stopped Z_q z-score of the exact committor on the clean synthetic data: worst |z| 2.8–2.9
  (at q ≈ 0.61, the ridge edge). |z| ≈ 3 is therefore normal here, and the forward-only
  staple value of +3 (§9.1) is not significant on its own.
- On the staple data the z-score's variance is dominated by a few long, heavily weighted
  paths (5 of 12893 carry 41% of it below q = 0.65; each ridge crossing contributes about
  ±0.6 × weight). Subsets (single ensembles, halves) then give heavy-tailed z values (±10).
- **Martingale test at the first entry into a q band**: per piece,
  D = q_exact(stop) − q_exact(first frame in the band), stop = first A/B frame or the end of
  the piece; E[D] = 0 for unbiased data (optional stopping), one value per piece, standard
  error over paths. On the synthetic walkers |E[D]| ≤ 0.010 ± 0.007 in every band. On the staple data
  with rejection weights and both pieces: +0.0015 ± 0.0012 (q 0.55–0.7), +0.0010 ± 0.0018
  (q 0.7–0.85); forward pieces alone +0.004 ± 0.002, mirrored −0.001 ± 0.002; early and late
  halves of the run agree (no equilibration problem). The `staple` weighting gives
  −0.011 ± 0.002 (−6σ): wrong. But the fitted q (+0.031) passes this test just as well
  (E[D] = +0.0001 ± 0.0012), because so few pieces reach A or B: the test cannot measure
  the plateau level either.

**The long MD** of the same system (§I.2 of the results overview) behaves the same way: the
16-seed MD had 2.5σ more transitions than average (GPU walkers: 4.30·10⁷ ± 4% steps per A→B
transition, reference 4.4·10⁷), and its two halves gave +0.031 and +0.079 at every fit lag
and envelope setting.

**Overall estimate.** The fits with both pieces give +0.031 (1500 paths/ens., lag 1),
+0.025 (mean of the two halves at lag 50) and +0.022 (2250 paths/ens., lag 50), against an
expected statistical uncertainty of about ±0.015–0.02. So the remaining offset is about
+0.02 ± 0.015: mostly statistical, but all estimates are positive, so a small residual
bias of order +0.01 (for instance the slight lean of the forward pieces in the martingale
test, +0.004 ± 0.002) cannot be excluded at this sample size.

Figures of all these fits and tests: `examples/figures_by_potential/2d_zpot/brownian_g10/reference_and_analyses/summary_*.png`, per-case
plots in `cases/` (results overview, II.3 "The plateau investigation in figures").

**Per-ensemble and per-block z-scores** (`examples/figures_by_potential/2d_zpot/brownian_g10/reference_and_analyses/staple_cycle_blocks.py`,
`.log`; exact committor on the forward-only data, 29975 paths, rejection weights; no fit).
Stopped Z_q z-score at q = 0.3 / 0.63 / 0.75: all data +1.0 / +1.9 / +2.7 at lag 16
(−1.3 / +1.1 / +3.1 at lag 4096). Per ensemble and per quarter of the MC cycles, single
blocks reach −13 to +7 while the whole ensemble is near 0 (e.g. ensemble 003: −11.0 and
−12.7 in two quarters at lag 4096; ensemble 009: +6.3 / +6.5 in the middle quarters). The
MC chain is strongly correlated from block to block (long-lived heavy paths), so block
z-scores are not independent and their error bars are too small. The pooled z at q = 0.75
is positive in all four quarters (+1.2 to +1.6 at lag 16): weak evidence (about 1 in 16 by
chance) for a small systematic plateau effect. To settle it, repeat on the full run
(~50000 paths per ensemble on the workstation).

**What to do with path data:**
- Use rejection weights with both pieces (`--reversed`), not the `staple` weighting.
- Expect the level of flat regions far from A and B (plateaus) to be uncertain by a few
  hundredths unless many pieces reach A or B; estimate it from independent halves of the
  paths. More paths reduce it as 1/√N.
- The z-score and the obs-vs-pred plot do not detect this uncertainty.
- Open: information that pins the plateau level directly, e.g. the crossing probabilities
  between interfaces that TIS itself provides.

---

### 9.3 Data preparations compared (`examples/staple_data_choices.ipynb`)

Same paths, same fit settings and seed for every preparation; only the weights, the
mirrored pieces, the cut at M and a piece-length limit differ. Settings: `CommittorNE`,
warm-up 1000 iterations at envelope 10⁶ (a flat envelope), then envelope 0.01, gamma 0, ny 6,
lazy basis, A/B traps, fit seed 0. RMS of fit − exact over frames with 0.05 < q_exact <
0.95 (path-weighted) and per bin. Results: `comparison.csv` in the `staple_compare_*` folders of `examples/figures_by_potential/` (`1d_flat/brownian_staple/`, `2d_zpot/brownian_g10/staple/`, `2d_curved_channel/brownian_g10/`).

| Preparation | 1D flat `sim_istar0br10intf` (1000 paths/ens., seed 0, 4000 it.): `zqs_z` / RMS frames | 2D Z `sim_istarz_br_g10` (1000 paths/ens., seed 12, 15000 it.): `zqs_z` / RMS frames / RMS bins |
|---|---|---|
| forward, rejection weights | 1.12 / 0.0068 | 1.76 / 0.045 / 0.046 |
| **both pieces, rejection weights** | **1.42 / 0.0022** | **2.73 / 0.0047 / 0.0135** |
| forward, `staple` weights | 1.63 / 0.0149 | 1.25 / 0.055 / 0.053 |
| both, `staple` weights | 1.37 / 0.0098 | 2.81 / 0.093 / 0.088 |
| forward, no weights | 2.62 / 0.0176 | 1.46 / 0.054 / 0.049 |
| both, no weights | 2.28 / 0.0113 | 3.23 / 0.018 / 0.016 |
| no cut at M, rejection weights | 3.73 / 0.106 | 14.1 / 0.204 / 0.196 |
| both, rejection, **truncated** at 200 frames | 1.46 / 0.0020 (1.24M of 1.27M frames) | **0.70 / 0.075 / 0.073** (3.5M of 14.0M frames) |
| both, rejection, long pieces **discarded** (> 200 frames) | – | 8.5 / 0.380 / 0.381 (0.31M frames, 4172 pieces) |
| both, no weights, truncated at 200 (1D only) | 2.31 / 0.0105 | – |

- **Both pieces with rejection weights is the best preparation on both systems** (2D: 10×
  better than forward-only). The `staple` weighting and no weights are worse; no cut at M
  is wrong (§3).
- **Truncation:** valid in principle (a stopping rule), and harmless on the 1D run, where
  only 2% of the frames are in pieces longer than 200 frames. On the 2D Z run 200 frames
  removes 75% of the frames (and with them, presumably, most of the windows long enough to
  reach A or B; not counted): RMS 0.075, 16× worse,
  while `zqs_z` (0.70) looks best of all (§6.1). Truncate only far in the tail of the
  piece-length distribution, and check it with the exact committor or two limits.
- **Discarding** long pieces selects pieces on their future: strongly biased (RMS 0.38).
- On this subset (1000 paths/ens., path seed 12, gamma 0) the both-pieces fit has RMS 0.0047
  per frame and 0.013 per bin, smaller than the 1500-path fits of §9.2 (0.03 per bin); the
  plateau offset was not printed. It is one subset; the ±0.02 spread of §9.2 applies.
- In the 2D notebook the configuration named `rev_rej_none200` uses rejection weights
  (truncate); in the 1D one it uses no weights.

## 10. Underdamped (low-friction) dynamics

With inertia the state is (position, **current** velocity) and the committor is q(x, v):
two particles at the same x moving in opposite directions can have very different q. A
position-only RC is at best an average over velocities, and the stopped Z_q shows it as
lag dependence.

**Checks** (brute-force reference q(x, v) from shooting with the engine's own integrator,
600 trajectories per grid point; fits compared frame by frame). Settings of all fits in this
table: `CommittorNE`, gamma 0.1, envelope 0.01, ny 6, 4000 iterations, fit seed 0, paths
subset seed 0, rejection weights. `sim_istar0lgv15intf`: CVs x and Δx; the lag-1 row is the
library update (non-lazy basis, A/B traps, 100 paths/ens.), the lag-4 rows the stopped-window
update (no traps; 100 or 30 paths/ens.); the history rows' settings were not recorded.
`sim_istarwell2rv` (`figures_by_potential/1d_cos_well/langevin_staple/checks/well_test.py`): 2000 paths/ens., stopped-window update
also at lag 1, full basis, no traps.

| Run | Setup | Result |
|---|---|---|
| `sim_istar0lgv15intf` (flat, γ = 1, Δt = 2·10⁻⁴, paths ≈ 8000 frames, no velocities in `order.txt`) | `--history 0 1`, `0 8 16 32` | Staircase in q(λ), `zqs_z` ≈ 18: the history basis cannot use the velocity (see below) |
| same | `--fd-velocity`, lag-1 fit | Right for fast particles and near B; **slow particles near A too high by +0.12 to +0.15**. Started at the true committor, NPNEq drifts to the same biased answer |
| same | `--fd-velocity`, lag-4 fit | Near-A bias +0.07 at 100 paths/ensemble (+0.02 to +0.11 on three 30-path subsets), overall RMS 0.046; all lags ≥ 4 pass |
| `sim_istarwell2rv` (cosine well, γ = 1, Δt = 0.005, paths ≈ 220 frames, `v_ord`) | recorded velocity, lag-1 fit | **RMS 0.019, no near-A/B bias, passes every lag** |
| same | `--fd-velocity`, lag-1 fit | RMS 0.032, no near-A bias, but fails lags 2–256 (\|z\| 6–10) |
| same | `--fd-velocity`, lag-4 fit | RMS 0.021, lags ≥ 4 pass |
| same, **+ mirrored pieces** (`--reversed`) | recorded velocity, lag-1 fit | RMS 0.030, fails lags 4–256 (\|z\| 3.4–4.7): worse than forward only |
| same, + mirrored pieces | recorded velocity, lag-4 fit | RMS 0.017 (forward only 0.015), lags ≥ 4 within 2.4 |
| same, + mirrored pieces | `--fd-velocity`, lag 1 and 4 | not run yet (`examples/base_documented_1d_langevin_staple.ipynb`) |
| same, + mirrored pieces, notebook (6 Nov) | recorded velocity, library lag-1 update, gamma 0, envelope 0.01, warm-up 2000 at envelope 10⁶, 10000 it., seed 1 | RMS 0.033 (near A +0.009, near B +0.025); RMS 0.030–0.052 and worst \|z\| 1.2–20 from chunk to chunk, not monotone; the exact q on these data: 19.1 17.6 15.1 4.2 2.5 1.3 at lags 1–256 |

**Mirrored pieces on the well** (`figures_by_potential/1d_cos_well/langevin_staple/checks/run_rev_recorded.log`). Unlike on the 2D
Brownian Z (§9.1), they do not help here. The data test with the exact committor shows no
bias of the forward pieces to remove: it fails at short lags with and without them
(lags 1, 2, 4, 16, 64, 256: 12.0 11.1 9.6 3.5 2.5 2.1 forward only; 15.4 14.2 12.2 5.2 2.4
2.2 with mirrored pieces). That failure grows by about √2 with twice the frames, as a fixed
error does: most likely the interpolation error of the coarse 29 × 29 reference grid,
which short lags see most. At lags ≥ 64 both pass.

**Why histories fail.** The history basis is a polynomial in (x(t), x(t−d)), each scaled to
its range. At low friction and small Δt, x(t) − x(t−d) is ~10⁻⁴ of that range, so the
velocity is only reachable through huge, cancelling coefficients. `--fd-velocity` gives
the same information (the one-frame change of the order parameter, computed before the
cut and negated in reversed pieces) as its own O(1) input. Same information, usable form.

**Why an estimated velocity hurts a lag-1 fit.** NPNEq enforces "q one frame later equals
q now on average", which is exact only if the CVs are the full state. x(t) − x(t−1) is
the velocity of the *previous* step plus that step's random position kick, not the current
velocity. Over one frame these small differences are a sizeable part of the change NPNEq
sees, so the lag-1 equations target a slightly wrong function: consistent one frame ahead,
wrong over longer times. Over several frames the real change dominates, so fitting at lag
~4 removes most of it. A velocity over more frames (`--fd-velocity D` with D > 1) is
staler and makes it worse.

**What is not understood.** On the flat low-friction run the error concentrated near A
(slow particles), on the well it was spread out. The runs differ a lot (Δt 25× smaller,
paths ~40× longer and nearly ballistic, no force), and which of these matters is open.

**Statistics near A.** Few independent paths inform slow particles near A. Fits on
different 30-path subsets differed by ~0.1 there and all passed the stopped Z_q; use
≥ 100 paths per ensemble.

**Test caveat.** A grid reference interpolated linearly fails the stopped Z_q at lags 1–4
even with the exact velocity (well run: \|z\| 12 at lag 1, while the fit passes), because
the short-lag test resolves q on scales finer than the grid. Judge references at lags
≥ 4–16 only.

### 10.1 Full state (x, v): why lag 1 converges so slowly, and the lag-Δ fit

**Test** (`examples/figures_by_potential/1d_cos_well/langevin_md/fits/`): long equilibrium MD of the cosine well
(`md_istarwell2_100M`, γ = 1, kT = m = 1, Δt = 0.005, one frame per step, recorded
velocities), first 6M frames (5007 A→B transitions), A: x ≤ −0.35, B: x ≥ 0.35. CVs (x, v),
`CommittorNE`, ny 6, envelope 0.001, lazy basis. Compared per (x, v) bin with the
brute-force reference q(x, v) (§13) and with the MD-outcome committor (fraction of frames
that reach B first, no fit). The two references differ by RMS 0.012 per bin: the noise
floor of the comparison.

| Fit | Iterations | Cross-entropy | AUC | RMS − exact (bin / frame) | On the band \|E − 0.15\| < 0.05 | Largest bin error |
|---|---|---|---|---|---|---|
| exact reference | | 0.3948 | 0.8735 | | | |
| history `[0, 1]`, CV x only, γ_reg 0.2 | 3000 | 0.3972 | 0.8731 | | | |
| (x, v), lag 1, γ_reg 0.2 | 10000 | 0.3963 | 0.8717 | 0.034 / 0.038 | 0.080 | 0.20 |
| (x, v, E), lag 1, γ_reg 0.2, then 0.05 | 10000 + 5000 | 0.3952 | 0.8730 | 0.020 / 0.024 | 0.045 | |
| (x, v), lag 1, γ_reg 0.1 (stopped by its own criterion) | 95000 | 0.3955 | 0.8727 | 0.022 / 0.027 | 0.064 | 0.17 |
| **(x, v), lag 16, γ_reg 0.1** | **3000** | **0.3951** | **0.8734** | **0.014 / 0.022** | **0.037** | **0.09** |
| **(x, v), lag 16, γ_reg 0.1** | **12000** | **0.3947** | **0.8737** | **0.011 / 0.018** | **0.027** | **0.06** |

(γ_reg is the `gamma` regularization of the fit, not the friction.) The lag-16 fit reaches
the noise floor of the comparison; its cross-entropy and AUC are slightly better than the
grid-interpolated reference's. The lag-1 fits keep their error in two thin bands along the
energy contour E = ½v² + V(x) ≈ 0.15 through the bump tops (the energy a particle needs to
cross a bump), with sharp vertical edges at x ≈ ±0.29 in the (x, v) map that the data do
not have (the MD-outcome committor is smooth there). The lag-1 run's cross-entropy kept
creeping down (2.7·10⁻⁵ per 15000 iterations at the end), so its own metrics cannot tell
this from convergence. (On the iSTAR path data of the same well, a lag-1 fit with recorded v
gave a per-frame RMS of 0.019, §10 table. That number is averaged over path frames, which
weight the region near the bump tops differently, and was not broken down by energy; it is
not directly comparable and should be rechecked with a lag-Δ fit.)

**Why lag 1 is slow even with the full state.** NPNEq solves "q one step later equals q now,
on average". Over one step, low-friction Langevin dynamics is almost Newtonian: the energy
E changes only by about γ·Δt (0.5% here) through friction and noise. An error in q that
depends only on E is therefore nearly invisible to the one-step equations: it is only seen
through the small friction/noise part. In the eigenmodes of the lag-Δ transition operator
P_Δ, such a slowly relaxing error has weight |1 − e^{−μΔ}| ≈ μΔ in (P_Δ − I)q = 0, while
fast modes saturate near 1. The equations are badly conditioned at Δ = 1, and the slowly
relaxing directions are exactly where this committor changes fastest (crossing a bump or
bouncing back at the bump-top energy).

**Why the lag-Δ fit works.** With the full state the dynamics is Markov, so the committor
is a fair bet over any stretch of time: E[q(x_{min(t+Δ, τ_t)}) | x_t, v_t] = q(x_t, v_t),
with τ_t the first A/B frame at or after t (windows must be stopped there, not dropped).
The answer is the same at every lag, but the slow directions become ~Δ times more visible
while the fast ones do not grow, so the conditioning improves by roughly a factor Δ.
Choose γ·Δ·Δt ≈ 0.05–0.1 (here Δ = 16: 0.08), well below the velocity memory
1/(γ·Δt) = 200 frames and the typical time to reach A or B. From a cold start the first
~2000 lag-16 iterations overshoot (error 0.34, then 0.20 per bin) before converging.

**What "lag Δ" means.** It is not subsampling: every frame is still a window start. Each
frame t is compared with the frame Δ steps later, min(t + Δ, τ_t), where τ_t is the first
A/B frame or the end of the piece; the windows overlap. Subsampling every Δ-th frame
would target the same condition with 1/Δ of the windows, and would miss A/B visits between
kept frames. (For the 2D Brownian Z MD, "lag 10 / 50" counts saved rows of 20 steps.)

**Diagnostics of a lag-Δ fit.** It only enforces the Δ-step condition, so q can carry
small wiggles that cancel over Δ steps. Z_q (target N_AB = 5007) was flat at 5005–5020 for
all lags ≥ 16, but overshot at lags 1–8 around q ≈ 0.3–0.6 (up to ~6100 at lag 1), and
`max_sd_zq` rose to ~340 (lag-1 fit: ~50) although q became more accurate. Judge a lag-Δ
fit by Z_q and `zqs_z` at lags ≥ Δ, by cross-entropy, and by obs-vs-pred (on the diagonal,
AUC 87.37 %). A grid reference has the same short-lag artifact (§10, test caveat).

**What did not cure it (lag 1).**
- `gamma` (regularization): only scales the step. At the fixed point the Galerkin condition
  holds whatever its value, so it does not bias the result. γ_reg = 0 diverged from a cold
  start; 0.1–0.2 are stable; lowering it later (two stages) gained little.
- Envelope 0.01 instead of 0.001: same speed early, then stalled at a worse point
  (`sdzq` ~72 vs ~47 at 10000 iterations).
- An extra CV aligned with the slow directions (E = ½v² + V(x)) roughly halved the error in
  the same number of iterations, but did not remove the bands.
- NPq (`Committor`): not valid for (x, v). It minimizes Σ (q(t+1) − q(t))², which gives the
  committor only for dynamics that is reversible in the CVs; under time reversal v → −v and
  q(x, v) ≠ q(x, −v). A larger lag does not change that. NPq at any lag is fine for
  positions-only RCs of reversible (e.g. Brownian) dynamics.

**Histories.** A history pair (x(t−d), x(t)) supplies velocity *information* when v is not
recorded, in a worse form than v itself (a difference of nearly equal numbers, half a step
or more stale); it does not touch the conditioning. The cure for the slow convergence is
the lag of the *fit*, not the lag of the *features*. Coarser histories (d = 4, 8, 16, or
0 1 4 16) on the 2D Langevin Z staple run did not help either: `zqs_z` 30–37 vs 33 for
`[0, 1]` (`examples/figures_by_potential/2d_zpot/langevin_g2/history/`).

### 10.3 Seed and start dependence of the lag-1 (x, v) fit (1D well MD)

Notebooks `examples/base_documented_1d_langevin.ipynb`, `-diff.ipynb`,
`_dt5e-4.ipynb` with the shared loop `examples/seed_runs.py`; figures
`examples/figures_by_potential/1d_cos_well/langevin_md/seeds/`, `langevin_seeds_dt5e-4/`. All: `CommittorNE`, CVs
(λ, recorded v), library lag-1 update, gamma 0.1, envelope 0.01, ny 6, lazy basis, 15000
iterations; the seed sets which CV and envelope centre each iteration draws. RMS per frame
against the brute-force reference:

| Data | Warm-up (1000 it., envelope 1) | Seeds → RMS |
|---|---|---|
| dt 0.005, 6M frames | none | 0: 0.052; 1: 0.019; 2: 0.041; 3: 0.041 |
| same | λ only | 4: 0.031; 5: 0.023 |
| dt 0.0005 BBK, 1 row per 10 steps, 5–7M rows | v only | 4: 0.020; 8: 0.026; 9: 0.022; 10: 0.025 (at 11000 it.) |
| dt 0.005, 6M frames, **gamma 0** in the main run | 1000 or 2000 it. | 99: 0.035 / 0.033 (RMS rises again after 6000 it. with the 1000-it. warm-up: 0.026 → 0.035) |

- **The lag-1 result depends on the start.** Seed 1, whose first iterations drew v, reached
  RMS 0.014 per bin and 0.025 on the E ≈ 0.15 band (`examples/figures_by_potential/1d_cos_well/langevin_md/fits/compare_seed.py`,
  `compare_seed1.png`): as good as the lag-16 fit (0.011 / 0.027), cross-entropy 0.3949
  (exact 0.3948). Seeds that drew λ first keep the sharp edges at λ ≈ ±0.29 and stall.
- A warm-up that updates only along v narrows the spread to RMS 0.020–0.026.
- So the §10.1 statement "lag 1 is impractically slow" holds for unlucky starts; a lucky
  or v-first start converges at lag 1. Treat disagreement between seeds as non-convergence,
  and compare by cross-entropy or `zqs_z`. The lag-16 fit was run with one seed only;
  a multi-seed check is open.

### 10.4 Integrator and time step (1D well MD)

- **10× smaller time step:** a new BBK run with dt 0.0005 (`md_istarwell2_dt5e-4_10M`,
  saved every 10 steps) gives the same MD-outcome committor as dt 0.005: RMS per bin
  0.016 against a combined noise of 0.017 (4211 vs 4162 A→B in 5M rows;
  `examples/figures_by_potential/1d_cos_well/langevin_md/dt5e-4_check/md_committor_check.png`). The integrator step does not
  cause the stalled seeds.
- **Euler–Maruyama vs BBK** (`examples/figures_by_potential/1d_cos_well/langevin_md/fits/compare_md_committors.py`,
  `md_committor_euler_vs_bbk.png`, 3M rows each): MD-outcome committors agree within noise
  (EM − BBK RMS 0.020 vs noise 0.023; each − reference 0.017).
- **Why histories work on Euler–Maruyama data but not on BBK data:** in Euler–Maruyama,
  x(t) − x(t−1) = v·dt exactly, so the history pair (x(t−1), x(t)) is the full state. In BBK
  the position step carries its own noise (~6% of the step) and tracks the half-step
  velocity, so a history fit converges to a slightly wrong fixed point (§10).
- The harmonic walls of the engine outside the well do not affect the results: fit errors
  and MD-outcome − exact (±0.002) do not depend on whether a frame was bounced off a wall
  (chat analysis, no saved script).

### 10.5 Curved-channel toy potential (MD, Brownian and Langevin)

A smooth 2D test system made for checking the method without the Z potential's flat
plateau and hard walls: `toytis/potentials/curved_channel.py`, `CurvedChannelDoubleWell`
(4 kT barrier at kT 0.05; wells at y = 0.1 and 0.9; the channel runs diagonally and bows
out, so the isocommittor lines are curved and tilted relative to y). Tools:
`examples/toy2d.py` (toytis integrators for many walkers, exact overdamped committor,
shooting, lag-Δ update); notebooks `toy2d_md.ipynb` (MD) and `toy2d_staple_analysis.ipynb`
(staple runs). MD (6 Nov, `toy2d_md.ipynb`, `toy2d_md-lgv.ipynb`): 128 walkers × 10⁶ steps,
dt 0.005, saved every 50 steps (2.56M frames), A: y ≤ 0.15, B: y ≥ 0.85.

| Dynamics | Transitions | Fit | Result |
|---|---|---|---|
| Brownian, γ 10 | 494 A→B; MD/TPT rate 0.96 ± 0.04 | NPq on (y, x), envelope 0.01, gamma 0.1, 1000 + 6000 it. | RMS vs exact 0.0067 per bin, 0.0055 per frame; vs shooting 0.011 (shooting error 0.008) |
| Langevin, γ 2 | 1607 A→B | NPNEq on (y, x, v_y, v_x), lag 1 saved frame (γ·dt_saved = 0.5), warm-up at envelope 10⁶ | vs shooting 0.014 (shooting error 0.008); vs MD outcome per bin 0.042, below its own noise (≥ 0.048) |

The Brownian fit is converged after the warm-up; the Langevin fit after ~3000 iterations (vs shooting 0.070 after the warm-up, 0.016 at 3000). Staple runs of this potential (Brownian
and Langevin, launch commands in the notebook header) have not been analysed yet; on
2000-cycle test runs the staple notebook gave `zqs_z` 1.05 and RMS 0.015 vs exact
(Brownian, 1200 iterations) and RMS 0.027 vs shooting (Langevin, lag 5).

### 10.2 2D Langevin Z potential, staple paths, positions only

`sim_istarz_2603` (γ = 2, kT = 0.05, Δt = 0.002, no velocities in `order.txt`), 1000 paths per
ensemble (8M frames), no mirrored pieces, `examples/figures_by_potential/2d_zpot/langevin_g2/fd_velocity/`. Settings: gamma 0.2,
envelope 0.001, ny 6, A/B traps, seed 0; history rows: library update, lazy, 10000
(`[0, 1]`, notebook) or 2000 iterations (coarser, `figures_by_potential/2d_zpot/langevin_g2/history/history_test.py`);
finite-difference rows: 3000 iterations, lag 1 library update, lag 4 stopped-window update
(`fd_test.py`):

| CVs | Fit lag | `zqs_z` (max over lags) | Worst \|z\| at lags 1, 2, 4, 8, 16, 64, 256, 1024 |
|---|---|---|---|
| y, x with history `[0, 1]` | 1 | 33 | (lag 1 fine, lags ≥ 2 fail) |
| y, x, Δy, Δx (finite differences) | 1 | 29 | 4.3 6.1 11.8 17.2 21.6 21.8 16.9 28.9 |
| y, x, Δy, Δx | 4 | 30 | 3.4 5.2 6.4 7.5 8.6 11.7 23.7 30.2 |
| y, x, Δy, Δx, **y + x, Δy + Δx** | 4 | **14** | 2.3 1.3 2.1 3.7 6.8 14.1 10.7 8.2 |

The one-frame change of a position is ~4·10⁻⁴ of its range here (1D well: 2·10⁻³), so a
history basis barely reaches the velocity. The 45° ridge needs y and x combined: with
the ridge-normal coordinate and velocity as CVs the stopped Z_q stays within ±2.5 except
at the plateau level (q ≈ 0.73, up to +14 at lags 16–1024). Not converged at 3000
iterations; no exact reference for this run.

**Mirrored pieces with the best setup** (finite-difference velocities, y + x, lag 4): not run
yet. `examples/base_documented_2d_langevin.ipynb` now runs exactly this setup with
`REVERSED = True` (switches `FD_VELOCITY`, `ADD_DIAG`, `FIT_LAG`); compare its worst |z| per
lag with the last row of the table.

**Recommendations**

1. **Record velocities** (`v_ord = True`) and train `CommittorNE` on the full state (x, v)
   (no history). Not NPq.
2. **Fit at lag Δ with stopped windows**, γ·Δ·Δt ≈ 0.05–0.1 (§10.1); judge `zqs_z` / Z_q at
   lags ≥ Δ. A lag-1 fit has the right answer but converges impractically slowly at low
   friction. `lazy_basis=True` (much faster and less GPU memory on millions of frames).
3. **Positions only:** finite-difference velocities as explicit CVs (`--fd-velocity`, which
   now adds one per position column), with a lag-Δ fit; no histories. In 2D, add CVs aligned
   with sharp features (ridge-normal coordinate and velocity).
4. The lag-Δ fit (Σ f_k(t)[q(min(t+Δ, τ_t)) − q(t)] = 0) is not in the library yet: it
   exists only in test scripts (`examples/figures_by_potential/1d_cos_well/langevin_md/fits/lag_xv.py`,
   `examples/figures_by_potential/2d_zpot/langevin_g2/fd_velocity/fd_test.py`, `examples/figures_by_potential/1d_cos_well/langevin_staple/checks/well_test.py`).
5. Not helpful (tested): smaller friction γ, higher basis degree, a joint (r, x, v) basis,
   extra CVs (x + v/γ, arrival time at A), coarser histories, envelope 0.01, lowering the
   `gamma` regularization (§10.1).

---

## 11. What was dropped or is still open

- **ROC/AUC, cross-entropy, mse:** no longer printed or plotted for path data; they need a
  real A/B outcome per segment. Possible fix (not implemented): use the iSTAR committor of
  the (interface, direction) state where each segment ends as an RC-independent soft
  outcome; mse/ce then remain fair, ROC via sample weights y and 1−y. Valid under iSTAR's
  memory-loss assumption.
- **`feps.png`:** F(q) reflects path-sampling density, not equilibrium; its Z_q panel is
  the old all-lag version. Use `tis_diagnostics.png` instead.
- **Staple weights:** rejection weights with both pieces pass on the 2D Brownian Z and 1D
  flat staple runs (§9.1). Why (the relation to the high-acceptance factor) is not yet
  derived from the staple move rules. Check other staple systems with the exact-committor
  test before relying on it.
- Validated on 1D toy systems with a known committor: flat overdamped, flat underdamped,
  and an underdamped cosine well.
- **Lag-Δ fit (`fit_lag`) and `zqs_z` from lag Δ on:** needed for every low-friction system,
  also with the full state (x, v) (§10.1); only in test scripts, not yet in the library.
- **Seeds:** the lag-1 (x, v) fit depends on the start (§10.3); check the lag-16 fit with
  several seeds.
- **Mirrored pieces on underdamped staple data:** recorded v on the well done (§10 table);
  finite-difference velocities on the well and the best 2D Z setup (fd, y + x, lag 4) not run
  yet (notebooks `base_documented_1d_langevin_staple.ipynb`, `base_documented_2d_langevin.ipynb`).
- **2D Brownian Z staple:** repeat the per-block z-score test on the full run (§9.2), and
  fit an independent subset (the path-seed-1 subset is not independent).
- **A convergence test that sees levels** (§6.1): `zqs_z` only checks self-consistency;
  combine it with shooting at a few hundred frames, independent halves, or the TIS
  crossing probabilities.
- **Curved-channel staple runs** (§10.5): the Brownian infretis run (`loop_cc`) is analysed in §15.2 (full run,
  forward pieces: RMS 0.016); still to do: the Langevin run, and a full-run fit with both pieces.
- **Error bars of short staple chains** (§15.2): the standard error treats paths as independent, but consecutive MC
  paths share segments. A block or chain-autocorrelation correction of the stopped Z_q's standard error is not
  implemented.
- **Memory index of underdamped staple runs** (§15.4): with an (x, v) coordinate the index of the 1D well is 95–150 %
  even for the exact committor (arrival overshoot of q at the interfaces). Open: a smoother λ or a smaller time step
  that brings it down, and whether the index can be corrected for the overshoot.

---

## 12. Code map

**Library (both backends: `optimalrcs/` TensorFlow, `optimalrcs-cupy/` CuPy)**

| File | What |
|---|---|
| `metrics_tis.py` | `stop_index`, `comp_zq_stopped`, `comp_zq_stopped_zscore`, `comp_obs_pred_stopped`, `dropped_fraction`, metrics `max_z_zq_stopped` / `max_sd_zq_stopped` |
| `plots_tis.py` | `plot_zq_stopped`, `plot_zq_short_lags`, `plot_obs_pred_stopped` |
| `nonparametrics.py` | `npneq(..., w_traj=)` per-step weights |
| `optimalrcs.py` | `CommittorNE(..., path_weights=, group_traj=)`, `fit_transform(save_min_metric=)`, `plots_tis()`, `set_boundary_traps()` (§8.1), metric registry includes `metrics_tis` |
| `boundaries.py` | `FutureBoundary.set_distance_to_end_trap`, `PastBoundary.set_distance_from_start_trap` |

**Examples (`examples/`)**

| File | What |
|---|---|
| `tis_data.py` | shared loader: interfaces, run settings (`dim`, `v_ord`), weights, cut at M (`first_frame_past_m`), reversed pieces (`last_frame_before_m`), data preparation, figures |
| `infretis_data.py` | infretis runs (RETIS, REPPTIS, StapleTIS; load folder or h5 archive): settings, `infretis_data.txt`, path_f / path_w weights, staple cores, `weight_consistency` test (§15), correction of the last-ensemble B-to-B weight bug of older infretis versions (`find_bb_weight_bug`, `--bb-weight-fix`, §15.1); used by `tis_data.prepare_data` |
| `load_tis_data.py` / `load_tis_data_cupy.py` | fit scripts (TF / CuPy) |

**Tests:** `tests/test_metrics_tis.py`, `tests/test_boundary_traps.py`, plus CuPy-vs-TF checks in `tests/test_cupy.py`.

**Command-line options added**

| Option | Default | Meaning |
|---|---|---|
| `--weights rejections\|staple\|none` | rejections | MC path weights |
| `--no-cut` | off | keep whole paths (comparison only, biased) |
| `--reversed` | off | add the mirrored pieces; recommended for REPPTIS and staple (§9, §9.1) |
| `--fd-velocity [D]` | off (D = 1 if given) | add the change of the order parameter over D frames as a velocity CV (§10) |
| `--burn-in N` | 0 | skip the first N cycles per ensemble |
| `--paths-per-ensemble N --seed S` | all | random subset, weights kept |
| `-a/-b`, `--interfaces-file` | first/last interface | state definitions |

**Figures:** `tis_diagnostics.png` (original Z_q at short lags with dropped share, stopped
Z_q / std. error, stopped obs-vs-pred), `metrics.png` (`dr2`, `zqs_z`, `|dx|`),
`committor_vs_order.png`, `committor_on_potential.png` (1D curve or 2D contours).

**Example**

```bash
conda activate test
cd examples
python load_tis_data_cupy.py /path/to/sim --paths-per-ensemble 2000 --seed 0 \
    --max-iter 2000 --print-step 250 --figure-dir figures_cupy/mysim
```

---

## 13. How the checks were done

- Toy runs with a **known committor**: flat 1D potential, overdamped Langevin. The
  exact committor is linear, corrected for the discrete time step (absorption is only
  checked at saved frames): $q(\lambda) = (\lambda - \lambda_A + s)/(\lambda_B - \lambda_A + 2s)$,
  $s = 0.5826\,\sigma$, $\sigma = \sqrt{2D\,\Delta t}$ (Siegmund correction).
- Underdamped runs: no closed form, so a brute-force q(x, v) from shooting on a grid
  (600 trajectories per point, the engine's integrator and force), interpolated at each
  frame's (x, v); finer grid near A where q changes fast.
- Each variant on several independent random path subsets, to separate effects from noise;
  size-matched controls where a difference could be due to data size.
- A metric is trusted only if the **exact** committor passes it and a wrong RC fails it.
- 1D overdamped MD: the engine has harmonic walls (k = 100) outside [−0.2, 0.4], so the FEP
  rises beyond them; this does not change the committor between A and B.

### 13.1 The reference ("exact") committors: how they were obtained and checked

| System | Reference | How it was checked |
|---|---|---|
| 1D overdamped, flat (`sim_istar0br10intf`, long MD) | analytic: linear in λ, with the boundaries shifted out by s = 0.5826 σ (σ = √(2 kT Δt/γ)), the mean overshoot of a discrete Brownian step when absorption is checked every step (Siegmund) | long-MD NPq agrees to RMS 0.002; staple fits to 0.002–0.005; the MSM level check to ≤ 0.005 (§6.5) |
| 1D overdamped, two bumps (long MD) | the 1D formula q(λ) = ∫ e^{V/kT} / ∫ e^{V/kT} on a fine grid, same shift (`longmd_npq/npq_longmd.py`) | long-MD NPq per 5M-frame block: RMS 0.0015–0.013 (mean 0.0054), no shooting |
| 1D underdamped, flat (`sim_istar0lgv15intf`) and cosine well (`sim_istarwell2rv`, well MD) | **shooting**: a grid in (x, v) (29 × 29, refined near A for the flat run), 600 trajectories per grid point with the engine's BBK integrator, each run until it reaches A or B (`lgv_check/reference_fine.py`, `well_check/reference_well.py`); interpolated to every frame | its own binomial error (≈ 0.02 per point); against the model-free MD-outcome committor of the well MD: RMS 0.012 per bin (= the noise floor). Caveat: the grid is coarse, so the interpolated reference fails the stopped Z_q at lags 1–4 (§10) |
| 2D Brownian Z (`sim_istarz_br_g10`, MD) | finite-volume solution of the backward equation div(e^{−V/kT} ∇q) = 0 on a grid (h = 0.001–0.002), boundaries shifted as in 1D (`z_brownian/committor_reference.py`) | (a) GPU shooting with a vectorized copy of the force (checked against the potential class), 4000 trajectories at 6 points, run to absorption: agrees within 1σ at 5 points; at (0.45, 0.15), right on the ridge, the saved grids give 0.300 vs shooting 0.317 ± 0.007 (the log's 0.273 is from an earlier version; see below); (d) 200 path frames × 2000 trajectories over the whole q range: χ²/dof 0.92, RMS 0.008 = the shooting error (below); (b) shooting with the toytis engine itself, 1200 trajectories at 4 plateau points (`shoot_engine.py`): 0.639/0.664/0.698/0.747 vs PDE 0.638/0.671/0.693/0.748; (c) the TPT rate from the PDE (4.4·10⁷ steps per A→B) against 32768 independent GPU walkers (4.30·10⁷ ± 4%) |
| 2D curved channel (`toy2d.py`) | same finite-volume solver (`exact_committor_brownian`, h = 0.004) | shooting at 5 points (4000 trajectories each): all within 1σ; MD rate / TPT rate = 0.96 ± 0.04 (494 transitions); shooting at 300 random MD frames × 200 trajectories in `toy2d_md.ipynb`; 200 path frames × 2000 trajectories: χ²/dof 0.84, RMS 0.008 = the shooting error (below) |
| 2D underdamped Z (`sim_istarz_2603`) | none | – |

So the references are of three kinds. Closed forms (1D overdamped) need no check
beyond the discretization shift. PDE solutions (2D overdamped) were checked by shooting
to absorption at a few points and by the rate. Underdamped references are themselves
shooting on a grid. In every shooting run the trajectories were run **until they reached A or B**,
from chosen grid points or points of interest, with the run's own integrator. They were
not started from random path frames, and not run for a fixed length. Fits were then
compared with the reference by interpolating it to the frames.

#### How the 2D overdamped reference is computed, and how exact it is

**What the runs simulate.** The toytis engine with `high_friction` integrates the overdamped
dynamics with the Euler–Maruyama step x_{n+1} = x_n + (Δt/γ) F(x_n) + σ ξ_n, σ = √(2 kT Δt/γ),
ξ_n standard normal per coordinate (mass 1). A trajectory is absorbed at the first frame with
y ≤ λ_A or y ≥ λ_B (checked every step). The true committor of the data is therefore the
committor of this **discrete-time Markov chain**: q_Δt(x) = P(the chain started at x reaches
y ≥ λ_B before y ≤ λ_A). It depends on the position only, so a committor in (y, x) is complete.

**What the reference solves.** The committor of the continuous diffusion
dx = (1/γ) F dt + √(2kT/γ) dW, F = −∇V: the backward equation div(e^{−V/kT} ∇q) = 0, with
q = 0 for y ≤ λ_A − s and q = 1 for y ≥ λ_B + s, and no flux through the outer box (the walls
make V large there anyway).
- **Discretization:** finite volumes on a cell-centred grid of spacing h. Neighbouring cells
  i, j are coupled with the weight e^{−(V_i + V_j)/2kT}, a discrete version of the flux
  e^{−V/kT} ∂q at the face. The sparse linear system for the free cells is solved directly
  (`scipy.sparse.linalg.spsolve`). The result is interpolated bilinearly to the frames.
- **V must be the potential of the engine's force.** The Z potential class leaves its gravity
  force (−0.2 along y) out of `potential()` and adds it only to the force. Its
  `effective_potential` = potential + 0.2 y is the one consistent with the force.
  `z_brownian/committor_reference.py` uses it. `toy2d.exact_committor_brownian` did **not**
  (it took `potential_and_force`): for the Z potential its committor was off by up to 0.23 and
  its rate 6 times too fast. Fixed on 2026-11-09 (`toy2d.potential_grid` uses
  `effective_potential` when the class has one). It now agrees with the reference to 0.002, the
  difference of the grids h = 0.004 and 0.002. No reported result used the unfixed version: the
  `toy2d` notebooks were only run on the curved channel, whose class has no separate force term.
- **Boundary shift s.** The chain jumps over λ_A/λ_B and is absorbed a little past them, which
  the diffusion does not. To leading order this is the same as absorbing the diffusion at a
  boundary moved outwards by s = −ζ(1/2)/√(2π) σ = 0.5826 σ (Siegmund's correction for a flat
  boundary, one check per step; √stride σ for a check every `stride` steps). Z: σ = 0.0045,
  s = 0.0026; curved channel (Δt = 0.005): σ = 0.0071, s = 0.0041. Without it the reference
  would be off by about s |∇q| near the states.
- **What is not modelled:** the O(Δt) bias of Euler–Maruyama in the interior, and the next
  order of the boundary correction. On the Z potential, V has kinks (the ridge force jumps from
  its maximum 9.4 to 0 at the ridge edge, and so do the well forces and the piecewise-constant
  slope). A step (σ = 0.0045, drift ≤ 0.002) straddles a kink without seeing it exactly. The
  PDE handles the kinks (V is continuous), but the chain feels them slightly differently. These
  errors are not computed. They are measured below by shooting with the chain itself.
- The TPT rate k_AB = (kT/γ) Σ e^{−V/kT} |∇q|² / Σ e^{−V/kT}(1 − q) comes from the same grid.

**How exact it is: shooting with the engine's own update** (`reference_check/` in `examples/figures_by_potential/2d_zpot/brownian_g10/checks/` and `2d_curved_channel/brownian_g10/checks/`,
2026-11-09). 200 path frames, 20 in each of 10 bins of the PDE committor, 2000 trajectories
each with the Euler–Maruyama step and the run's absorption, run until A or B (vectorized force,
checked against the potential class). Grid convergence: the PDE committor at the path frames
for two spacings.

| System | grid h vs h/2 at the path frames | PDE − shooting at 200 frames | χ²/dof (p) | frames with \|z\| > 3 |
|---|---|---|---|---|
| 2D Brownian Z (h = 0.002 / 0.001) | RMS 0.0001, max 0.0005 | mean +0.001, RMS 0.008 (shooting s.e. 0.0085) | 0.92 (0.78) | 0 of 200 |
| Curved channel (h = 0.004 / 0.002) | RMS 0.0005, max 0.004 | mean +0.000, RMS 0.008 (s.e. 0.0086) | 0.84 (0.95) | 1 of 200 (z = −3.2) |

So on the frames the fits are judged on, the PDE committor equals the committor of the engine's
dynamics within the shooting error: its systematic error is below about 0.002 on average (mean
over 200 frames) and below 0.01 at any single frame. This is far smaller than the fit errors
discussed in these notes (plateau offsets 0.02–0.07, RMS per bin 0.005–0.075).

**The ridge of the Z potential.** The one place where the reference is less certain is the
ridge top itself. At (0.45, 0.15), on the ridge line, the saved grids give q = 0.300 (both h),
shooting 0.317 ± 0.007 (2.4σ; `z_brownian/run.log` reports 0.273 there, apparently from an
earlier version of the script; the saved grids give 0.300). The committor changes by about
0.013 per 0.001 in y across the ridge, so a difference of 0.017 is a shift of the isocommittor
by about 0.0013, a third of a step. This is where the kinks and the step size matter most.
Only 0.01% of the path frames lie within 0.005 of the ridge line, so it does not affect the
comparisons. Together with the rate (TPT 4.43·10⁷ steps per A→B against 4.30·10⁷ ± 4% from
32768 independent walkers, A: y ≤ 0.1), the 2D overdamped references can be taken as the true
committor of the simulated dynamics to about 0.01.

### 13.2 Validating a fit with new trajectories from path frames

Proposed for systems without a reference: take random frames of the path data and run new
trajectories from them. Two versions:

**A. Run to absorption** (what the references above did, and `toy2d.shoot`). From each of
M frames x_i run n trajectories until A or B; q̂_i = fraction ending in B, with
s.e. √(q̂_i(1 − q̂_i)/n). Test: χ² = Σ_i (q_fit(x_i) − q̂_i)² / se_i² ≈ M, or the mean
of (q_fit − q̂) per bin of q (a calibration curve with error bars). It is model-free and
tests levels as well as shapes, but each trajectory runs for a full commitment time. That
is long from a plateau or a metastable intermediate, which is exactly where the fit is
uncertain. Precision: with n = 200, se ≈ 0.035 per frame. A level shift δ in a region with
M_r frames has a standard error of about 0.035/√M_r: with 100 frames, shifts of about 0.007 are seen at 2σ.

**B. Fixed length L** (the PI's suggestion). From each frame run n trajectories for at
most L steps, stopped earlier at A or B. Score the end point with the fitted committor
itself: 0 or 1 if absorbed, else q_fit(x_end), with the CVs computed for the end frame
exactly as in the fit (positions, and velocities if q depends on them). For the committor,
E[q(x_{min(L, τ)}) | x_0] = q(x_0) (optional stopping). So the residual per frame,
r_i = mean over shots of q_fit(end) − q_fit(x_i), averages to 0. That is the stopped Z_q
test (§5), but on **new, unbiased trajectories** started from frames chosen freely.
- It catches what the stopped Z_q on the fit data cannot. The fit data may be biased
  (wrong weights, forward pieces only, no cut at M, §6.1); new trajectories from any start
  distribution are not, so a fit that has absorbed a bias in the data fails the test.
  It also catches CVs that are not Markovian over L.
- It does not fix levels better than the stopped Z_q: an end point that is not absorbed
  is scored with the fit itself. A uniform shift of q in a region that trajectories do not
  leave within L cancels exactly, as on the Z plateau. L must be comparable to the time to
  reach A or B from the region tested. In that limit version B becomes version A.
- It is much cheaper than A for short L, and less noisy, since q_fit(end) varies far less
  than a 0/1 outcome (a control variate): fewer shots per frame are needed.
- Choose the start frames spread over the q range (e.g. equal numbers per q bin), not
  weighted by the path density, which crowds near the interfaces. For Langevin dynamics,
  start with the frame's velocity. Redrawing velocities tests the velocity-averaged
  committor instead, and the fit must then be averaged over Maxwell velocities too.

Recommended combination: version B with L of the order of the typical piece length (data
bias, Markovianity), plus a few frames of version A in the regions the data pin down
worst (levels), or the MSM level check (§6.5) where its memory-loss assumption holds.

### 13.3 High-accuracy exact committors of the discrete-time dynamics (2026-11-10)

Code: one script per system in the `exact/` folder of each potential in `examples/figures_by_potential/` (`1d_flat/`, `1d_two_bumps/`, `1d_cos_well/`, `2d_zpot/`, `2d_curved_channel/`), with its figures,
logs and solved grids; the shared helpers `exact_tools.py` are in `_shared/exact_committors/`.

**What is computed.** The committor of the Markov chain the engine actually runs, not of the
continuous dynamics: q(s) = P(the chain from state s reaches B before A), with A and B checked
on every saved frame as in the data, i.e. q(s) = E[Q(s')] with Q = 0 in A, 1 in B and q
elsewhere, s' one saved frame later. No continuous-time limit and no boundary-shift
approximation. Engines: toytis Brownian step, toytis BBK Langevin step (checked against
`LangevinEngine.step` with the same random numbers: identical to 4·10⁻¹⁶), and the
Euler–Maruyama step of the user's script. Forces vectorized and checked against the potential
classes (CosWellWalls exactly, Z potential to 2·10⁻¹⁴).

**Grid solvers.** q = E[Q(s')] is a linear equation for q on a grid; off-grid values by cubic
splines; solved with matrix-free GMRES on the GPU to residual ~10⁻¹³. Every detail that was
needed for convergence:
- **Absorption is integrated exactly.** Whether s' lands in A or B jumps with the noise;
  Gauss–Hermite integrates a jump poorly and the error spreads inward. The absorbed
  probability is computed with erfc, the inside part on the truncated noise interval.
- **Every row sums to exactly 1.** A probability excess of even 10⁻³ per step adds up over
  the 10²–10⁵ steps a trajectory takes to be absorbed (it gave errors of 0.1 in a first
  version). Weights are rescaled to the exact piece probabilities, and kept in double
  precision.
- **Moments of the noise are exact.** Gauss–Legendre in the probability variable gets the
  mass right but the variance a few per cent low, which weakens the diffusion every step.
  Truncated intervals are therefore split into short pieces (cuts at z = ±1.5, ±3) with
  Gauss–Legendre in z, each rescaled to its exact mass; uncut intervals use Gauss–Hermite.
- **Underdamped: the one-step exit layer is taken out analytically.** Next to A and B a
  state either leaves within one step or not, depending on x + v·dt; this gives a real layer
  ~3·10⁻⁴ wide, narrower than any practical grid. Writing
  q = pB + (1 − pA − pB)·m, with the exact next-step exit probabilities pA, pB, the solver
  works on the smooth m. The later layers (leaving in 2, 3, … steps, sloped lines
  x ≈ B − k v dt, widths 10⁻⁴–10⁻³ within ~0.02 of A and B) are resolved by an x grid that
  is 9 times denser at A and B than in the middle.
- **2D Brownian: discontinuous forces.** Where the force jumps (Z potential: ridge edges
  x + y = 0.6 ± 0.071 from 9.4 to 0, state-well edges y = 0.075, 0.825, slope ends), the mean
  of the next step jumps by μΔF ≈ 0.002 and the **exact committor itself jumps** (by up to
  ~0.02 where q is steep). The solver therefore works on the smooth field
  w(r) = E[Q(r + σz)], with q(s) = w(s + μF(s)) exactly, and splits the noise integral at the
  known jump lines (along y, or along the ridge normal for points near a ridge edge).
- Tests with known answers: 2D solver on a y-only problem with force jumps against the exact
  1D chain: agreement to 8·10⁻⁵ (within the 1D reference's own uncertainty, 1.7·10⁻⁴).

**Shooting checks.** GPU shooting with the same one-step update, 1–4 million trajectories
per point, each run until A or B; standard error √(p(1 − p)/N). An earlier version of the
shooting code kept absorbed trajectories moving until a clean-up every 100–200 steps, and some
of them reached the other state and were relabelled: a bias of ~10⁻³ near the boundaries.
Fixed (absorbed trajectories are removed at once); all numbers below are from the fixed code.

**Results.**

| System | Grid error estimate | Against shooting | Old reference − exact |
|---|---|---|---|
| 1D overdamped: long MD flat, two bumps (γ 5, dt 2·10⁻⁴); staple flat `sim_istar0br10intf` (γ 1) | ≤ 5·10⁻⁶ (Richardson, h = σ/40; second order) | 21 points × 4M trajectories: all within 2.2 s.e. (s.e. 0.7–2.5·10⁻⁴) | continuous formula with the 0.5826 σ shift: max 2.7·10⁻³ (next to A and B), RMS 3–5·10⁻⁴ |
| 1D well, BBK (γ 1, dt 0.005) | max 3·10⁻⁶ for frames > 0.02 from A/B (96% of the frames); up to 7·10⁻⁴ within 0.02 of A/B; RMS 2·10⁻⁶. Symmetry q(x,v) + q(−x,−v) = 1 to 2·10⁻⁷ | 10 points × 2M: χ² 16.4/10; 9 within 1.3 s.e., the point 0.001 from A at −3.2 s.e. (−2·10⁻⁴) | old 600-trajectory 29 × 29 grid: RMS 0.012 per frame, max 0.05; per bin 0.009. The MD-outcome committor (no fit) differs from the new exact by RMS 0.0091 per bin, below its own noise 0.0107 |
| 1D well, Euler–Maruyama | max 5·10⁻⁶ (> 0.02 from A/B), 1.7·10⁻⁴ overall | 10 points × 2M: χ² 11.7/10, all within 2.4 s.e. | — ; EM exact − BBK exact: RMS 0.0036, max 0.016 (different dynamics) |
| 2D Brownian Z, staple definition (A: y ≤ 0.05, B: y ≥ 0.85, every step; γ 10, kT 0.05, dt 0.002) | h 0.002 → 0.001: RMS 2·10⁻⁵, 99% below 5·10⁻⁵, max 6·10⁻⁴ | 7 points × 1M: χ² 6.6/7, all within 1.7 s.e. (s.e. ≤ 5·10⁻⁴); the ridge crest (0.45, 0.15): 0.2996 ± 0.0005 vs grid 0.2990 | old PDE (continuous + shift): RMS 8·10⁻⁴, max 3.5·10⁻³; +0.001 on the plateau |
| 2D Brownian curved channel, staple definition (`sim_istar_cc_br`: A: y ≤ 0.15, B: y ≥ 0.85, every step; γ 10, kT 0.05, dt 0.005; smooth force) | h 0.004 → 0.002: max 4·10⁻⁶; 0.002 → 0.0015: max 2·10⁻⁷, RMS 2·10⁻⁸ (where V < 10 kT) | 9 points × 1M: χ² 8.4/9, all within 2.3 s.e. (s.e. ≤ 5·10⁻⁴) | `toy2d.exact_committor_brownian` (h 0.004, continuous + shift; used by the toy2d notebooks): RMS 6·10⁻⁴ (Boltzmann-weighted 6·10⁻⁴), max 6·10⁻³ in a strip within ~σ of A; ≤ 10⁻³ at the shooting points |

So the 1D committors are exact to ~10⁻⁵ (overdamped) and to ~10⁻⁵ in the bulk / ~10⁻³ in a
0.02-wide band next to A and B (underdamped); the 2D Brownian Z committor (staple definition) to
~10⁻⁴ (6·10⁻⁴ at worst); the curved-channel committor (smooth force) to ~10⁻⁶. The Z MD definition (A: y ≤ 0.1, checked every 20 steps) was not computed.

**Consequences.** (1) The earlier ridge-crest discrepancy (PDE 0.300 vs shooting 0.317 ± 0.007, §13.1) was
the shooting: that script also left absorbed trajectories moving between clean-ups. With the fixed shooting
the ridge crest is 0.2996 ± 0.0005, and the PDE was right to 0.001. (2) The plateau overshoot of the staple
NPNEq fit is real: against the exact committor, per bin RMS 0.058, mean +0.055; at the four plateau points
0.707/0.738/0.754/0.799 vs exact 0.637/0.672/0.692/0.747. The old references were good to ~3·10⁻³
(1D overdamped), ~0.01–0.05 (well) and ~10⁻³ (curved channel, staple definition: the staple-fit errors of §10.5, RMS 0.008–0.015
vs exact, and the χ²/dof 0.84 against shooting stand). The curved-channel MD definition (A/B checked on the saved frames, every 50 steps)
was not computed; the solver supports it (`stride=50`).

### 13.4 2D Langevin references by shooting (2026-11-13)

For underdamped dynamics the committor depends on (y, x, v_y, v_x); a grid solve as in §13.3 would be 4D and does not
fit the 8 GB GPU at useful resolution. The references are therefore GPU shooting with the run's own BBK step
(`figures_by_potential/_shared/exact_committors/lgv2d_tools.py`; identical to toytis' ndLangevinEngine / `toy2d.Integrator`),
absorption checked every step, absorbed trajectories removed at once: exact in expectation, standard error
√(q(1−q)/N) given everywhere. Forces: curved channel exact (0 difference), Z = `exact_tools.zpot_force` (the Langevin run
`sim_istarz_2603` uses the original `sjoelbak.RectangularGridWithBarrierPotential`, which takes (x, y) and gives the same
force to 0), staggered channels a new vectorized force (1e-13 against the toytis class). Script `lgv2d_exact.py <cc|zpot|stag>`,
results in `<potential>/exact/langevin_g<γ>/`.

| System | Settings | Computed | Cost |
|---|---|---|---|
| Curved channel | γ 2, kT 0.05, dt 0.005; A y ≤ 0.15, B y ≥ 0.85 | q̄(y, x) (Maxwell velocities, 20000 shots), q(y, x \| v_y = −s, 0, +s; v_x = 0) (10000), 300 frames of `test_cc_lgv` with their own velocities (20000); s.e. ≤ 0.005 | 2 min |
| Z potential | γ 2, kT 0.05, dt 0.002; A y ≤ 0.05, B y ≥ 0.85 | q̄(y, x), 10000 shots (no velocities in the run) | 11 min (mean 6900 steps to absorption) |
| Staggered channels | `staggered_channels_run.py` defaults: friction 0.1, kT 0.25, dt 0.02; A x ≤ −1.6, B x ≥ 1.6 | q̄ and the three fixed-velocity maps on a 0.1 grid (10000), fine cuts through both barrier tops (`cuts.png`) | 45 min |

Findings. Curved channel: the velocity matters, RMS(q(frame) − q̄(position)) = 0.12 over the 300 frames, so the position-only
fit target and the full-state committor differ by that much. Staggered channels: at friction 0.1 the committor is a
near-step at each channel's barrier top (−0.6 upper, +0.6 lower): q̄ rises from 0.1 to 0.9 over ~0.3 in the order parameter,
at fixed velocity over ~0.02–0.05, shifted by ±0.2 by v_op = ±√(kT/m); past the barrier q ≈ 1. The mirror symmetry
(x → −x, channels swapped, A ↔ B: q_upper(x, v) = 1 − q_lower(−x, −v)) holds within the statistics (χ² 124 for 100 points
for q̄, max difference 0.015 ≈ 2 s.e.), a check of force, integrator and absorption together. Z: q̄ jumps across the ridge
to a plateau of 0.75–0.85 and reaches 0.9 near y = 0.8.

**F(q) of the Langevin systems** (`lgv2d_fq.py`, `lgv2d_fq_zpot_refine.py`, `lgv2d_fq_stag_refine.py`; `fq.png`, `fq.npz` next to the
maps). p(q) is the equilibrium density of q(y, x, v_y, v_x) between A and B: phase points are drawn from the tempered position density
exp(−0.35 V/kT) with Maxwell velocities, shot N times each (1000–2000, so q-hat has s.e. ≤ 0.016, which smears the bins next to 0 and 1) and
reweighted by exp(−0.65 V/kT) to the Boltzmann density. The transition region is so rare (Z: weight 1e-2, stag 8e-5) that a second batch was
added around the ridge (Z, |x + y − 0.6| < 0.12) and the barrier tops (stag), merged with mixture weights exp(−V/kT)/m (unbiased); bin
errors are sqrt(Σw²)/Σw. Results (F relative to the q ≈ 0 and 1 bins, in kT): curved channel dome, maximum 6.5 (F(y) peaks at 3.9),
20000 points; Z plateau ≈ 15 ± 1 over 0.1 < q < 0.7, minimum 5 near q = 0.85 (the plateau behind the ridge), 18000 points; staggered
channels flat plateau ≈ 15 over 0.1 < q < 0.9 (the committor is a step), 18000 points. Caveat: for stag 90% of the transition mass comes from a
few low-energy points (channel mouths) with large weights, so the plateau level has an uncertainty of 1–2 kT beyond the error bars, and
the single-bin dips (q ≈ 0.21, 0.81, 0.91) are not real. The Brownian F(q) plots are in `2d_zpot/exact/fq_exact.png` and
`2d_curved_channel/exact/fq_and_cuts.png`.

## 14. Fit settings of the runs

**Defaults** (checked in `optimalrcs-cupy/optimalrcs.py`): `envelope_scale` 0.01 (module
global); `CommittorNE.fit_transform`: `gamma` 0, `ny` 6, `lazy_basis` False,
`gamma_all_frames` False. NPq (`Committor`) ignores `gamma`. `save_min_metric` only stores an
extra copy of q that no script reads: every reported q is the last iterate.
`load_tis_data_cupy.py` defaults: gamma 0.1, ny 6, 10000 iterations, `min_delta_x` 1e-6, no
history, envelope 0.01, A/B traps, rejection weights, cut at M, forward pieces, no seed.

**Terms.** *Update*: "library" = the library's lag-1 NPNEq/NPq step; "stopped Δ" = the
hand-written stopped-window update Σ_t w_t f_k(t)[q(min(t+Δ, τ_t)) − q(t)] = 0 (§10.1), also
used at Δ = 1 in some scripts. *Basis*: lazy = `lazy_basis=True`; chunked = the scripts'
`LazyRY`; full = `basis_poly_ry` (same numbers, more memory). *Traps*: FTL =
`set_fixed_traj_length_trap(A|B)`, BT = `set_boundary_traps`; both change only the metrics.
"fwd" = forward pieces only, "+mir" = with mirrored pieces (`--reversed`). Paths are subsets
of each ensemble drawn with seed 0 unless noted.

| Run (section) | Data | CVs | Update, lag | gamma | Envelope | ny | Iterations | Basis | Traps | Seed | Source |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1D overdamped MD, flat / two bumps (overview I.1) | 50M frames, 5M-frame blocks | λ | NPq library, 1 | – | 0.01 | 6 | 1500 per block | full | – | block | `figures_by_potential/1d_flat/brownian_long_md/npq/npq_longmd.py` |
| 1D flat staple `sim_istar0br10intf` (II.1) | 12000 paths/ens., rej., fwd | λ | library, 1 | 0.1 | 0.01 | 6 | 3000 | lazy | FTL | 0 | `figures_by_potential/_shared/overview_plots_scripts/regen_all.py flat` |
| 1D flat staple, §3/§4 fits; REPPTIS and small staple subsets (§9 table) | not recorded | | | | | | | | | | no script found |
| 1D well MD, x + history `[0, 1]` (§10.1) | 6M frames | x, `y(t-d),y(t)` | library, 1 | 0.2 | 0.001 | 6 | 1500 (overview) / 3000 (§10.1, not recorded) | lazy | – | 0 | `regen_all.py hist01` |
| 1D well MD, (x, v) (§10.1) | 6M frames | (x, v) | library, 1 | 0.2 | 0.001 | not recorded | 10000 | not recorded | – | not recorded | earlier `base_documented_1d_langevin.ipynb` |
| 1D well MD, (x, v, E) (§10.1) | 6M frames | (x, v, E) | library, 1 | 0.2, then 0.05 | 0.001 | 6 | 10000 + 5000 | lazy | – | 0 per stage | `figures_by_potential/1d_cos_well/langevin_md/fits/energy_cv.py` |
| 1D well MD, (x, v), long (§10.1) | 6M frames | (x, v) | library, 1 | 0.1 | 0.001 | 6 | 95000 (stop: cross-entropy gain < 3e-5 over 3 × 5000) | lazy | – | chunk | `long_xv.py` |
| **1D well MD, (x, v), lag 16** (§10.1) | 6M frames | (x, v) | stopped Δ = 16 frames | 0.1 | 0.001 | 6 | 12000 | chunked | – | chunk | `lag_xv.py` |
| Flat low-friction staple `sim_istar0lgv15intf` (§10 table) | 100 or 30 paths/ens., rej., fwd | x, Δx | library, 1 / stopped Δ = 4 | 0.1 | 0.01 | 6 | 4000 | full | FTL / – | 0 | `figures_by_potential/1d_flat/langevin_staple/lgv_check/fit_and_test.py`, `lag_fit.py`, `lag4_stats.py` |
| 1D well staple `sim_istarwell2rv` (§10 table) | 2000 paths/ens., rej., fwd or +mir | (x, v) recorded or fd | stopped Δ = 1 or 4 | 0.1 | 0.01 | 6 | 4000 | full | – | 0 | `figures_by_potential/1d_cos_well/langevin_staple/checks/well_test.py` |
| 1D well staple, library refit (overview II.2) | 2000 paths/ens., rej., fwd | (x, v) recorded | library, 1 | 0.1 | 0.01 | 6 | 4000 | lazy | FTL | 0 | `regen_all.py wellpath` |
| 2D Brownian Z MD, NPq (overview I.2) | 16 seeds, rows every 20 steps, excursions (4.6M rows) | (y, x) | NPq library, 1 row | – | 0.01 | 6 | 8000 | full | BT | 0 (halves 1, 2) | `figures_by_potential/2d_zpot/brownian_g10/reference_and_analyses/npq_md.py` |
| 2D Brownian Z MD, NPNEq lag fits (I.2) | seeds 1–8 (2.4M rows) or 9–16 | (y, x) | stopped Δ = 1, 10, 50 rows | 0.1 | 0.01 | 6 | 5000 (seeds 9–16: not logged) | chunked | – | chunk | `lag_md.py` |
| 2D Brownian Z MD, envelope schedule (I.2) | seeds 1–8 | (y, x) | stopped Δ, value not logged | 0.1 | 1 → 0.1 → 0.01 → 0.001 | 6 | 1000 + 1000 + 1000 + 2000 | chunked | – | stage | `lag_md.py`, `env_sched.log` |
| 2D Brownian Z staple, fwd (§9.1, II.3) | 3000 paths/ens. (subset seed not recorded), rej., fwd, 20.8M frames | (y, x) | library, 1 | 0.1 | 0.01 | 6 | 10000 | not recorded | FTL | none | `load_tis_data_cupy.py`, `istarz_br_g10/run.log` |
| 2D Brownian Z staple, y + x (II.3) | the fwd fit's frames | (y, x, y + x) | library, 1 | 0.1 | **1** | 6 | 22752 (stopped by hand) | lazy | FTL | 0 | `base_documented_2d_brownian_staple_diag.ipynb` |
| **2D Brownian Z staple, +mir** (§9.1, §9.2, II.3) | 1500 paths/ens., rej., +mir, 20.9M frames | (y, x) | library, 1 | 0.1 | 0.01 | 6 | 10000 + 15000 | not recorded, then lazy | FTL | none, then 100 + chunk | `load_tis_data_cupy.py`, `istarz_br_g10_reversed/continue_fit.py` |
| 2D Brownian Z staple halves, lag 1 (§9.2) | even / odd paths of the +mir data | (y, x) | library, 1 | 0.1 | 0.01 | 6 | 25000 / 22500 (stop: plateau change < 0.001 and \|dx\| < 2e-4) | lazy | FTL | chunk | `half_fits.py` |
| 2D Brownian Z staple, lag 50 (§9.2) | halves of 1500 paths/ens., or 2250 paths/ens. (31.5M frames) | (y, x) | stopped Δ = 50 frames | 0.1 | 0.01 | 6 | 3000 | chunked | – | chunk | `lag_halves.py` |
| Synthetic walkers (§9.2) | 30000 walkers, every 50 steps (5.2M frames), uncut or cut at interfaces (0.5M) | (y, x) | library, 1 / stopped Δ = 10 rows | 0.1 | 0.01 | 6 | uncut 2500, cut 10000, lag 10 7500 | lazy / chunked | FTL | chunk | `figures_by_potential/2d_zpot/brownian_g10/reference_and_analyses/synth_fit.py` |
| 2D underdamped Z staple, history (§10.2) | 1000 paths/ens., rej. (`[0, 1]`: possibly +mir, see II.4) | y, x, history | library, 1 | 0.2 | 0.001 | 6 | 10000 (`[0, 1]`), 2000 (coarser) | lazy | FTL | 0 | `base_documented_2d_langevin.ipynb`, `figures_by_potential/2d_zpot/langevin_g2/history/history_test.py` |
| 2D underdamped Z staple, fd (§10.2) | 1000 paths/ens., rej., fwd, 8M frames | y, x, Δy, Δx (+ y + x, Δy + Δx) | library, 1 / stopped Δ = 4 | 0.2 | 0.001 | 6 | 3000 | lazy / chunked | FTL | 0 | `figures_by_potential/2d_zpot/langevin_g2/fd_velocity/fd_test.py` |
| 1D well MD, seed runs (§10.3) | 6M frames (dt 0.005) or 5–7M rows (dt 0.0005) | (λ, v) | library, 1 | 0.1 (warm-up 0.1) | 0.01 (warm-up 1) | 6 | 15000 (+ 1000 warm-up) | lazy | – | 0–10 | `base_documented_1d_langevin*.ipynb`, `seed_runs.py` |
| 2D Brownian Z MD, NPq seed runs (§9.1) | as NPq above | (y, x) | NPq library, 1 row | – | 0.001 (warm-up 1) | 6 | 15000 + 1000 | full | BT | 3, 6 | `base_documented_2d_brownian_md.ipynb` |
| 2D Brownian Z staple, notebook seed runs (§9.1) | fwd 3000 paths/ens., or +mir 2000 paths/ens. (path seed 1) | (y, x) | library, 1 | 0.1 | 0.01 (warm-up 1) | 6 | 15000 + 1000 | lazy | FTL | 0, 3 | `base_documented_2d_brownian_staple.ipynb` |
| Data preparations (§9.3) | 1D flat 1000 paths/ens. (seed 0); 2D Z 1000 paths/ens. (seed 12) | λ / (y, x) | library, 1 | **0** | 10⁶ (warm-up 1000), then 0.01 | 6 | 1D 4000, 2D 15000 | lazy | FTL | 0 | `staple_data_choices.ipynb` |
| 2D Z MD, new 1.06·10⁹-step run (§9.1) | 4.46M kept rows, 16 A→B | (y, x) | NPq library, 1 row | – | 0.001 (warm-up 1) | 6 | 1000 + 15000 | full | BT | 6 | `base_documented_2d_brownian_md.ipynb` |
| Curved channel MD (§10.5) | 128 × 10⁶ steps, every 50 (2.56M frames) | (y, x) / (y, x, v_y, v_x) | NPq / NPNEq library, 1 | 0.1 | 1 or 10⁶ (warm-up 1000), then 0.01 | 6 | 1000 + 6000 | full / lazy | BT | 0 | `toy2d_md.ipynb`, `toy2d_md-lgv.ipynb` |
| Notebooks for the +mir tests (not run yet) | well: 2000 paths/ens.; 2D Z: 1000 paths/ens.; +mir | as above | stopped Δ = 4 (or library, 1) | 0.1 (well) / 0.2 (2D Z) | 0.01 / 0.001 | 6 | 4000 / 3000 | full / chunked | FTL | 0 | `base_documented_1d_langevin_staple.ipynb`, `base_documented_2d_langevin.ipynb` |

## 15. infretis runs: loader and path weights (2026-11-13)

**Loader.** `examples/infretis_data.py`; `tis_data.prepare_data` switches to it when `tis_dir` holds an
`infretis.toml`, so `load_tis_data_cupy.py` and the notebooks take infretis runs unchanged. New options:
`--h5 FILE` (order parameters from an `inft store_txt -order` archive instead of `load/<pnr>/order.txt`)
and `--data-file`. Read with infretis/inftools: interfaces and modes from `infretis.toml`; order
parameters with `inftools.istar.reading.OrderSource` (load folder or h5); staple cores with infretis'
`StaplePath.get_sh_region` for the ensemble's window (L, M, R) as `initiate_ensembles` sets it up.
`infretis_data.txt` is read row by row on tabs (the staple move column holds a tuple with spaces); the
inftools readers each handle only one of the two layouts (RETIS: pnr, len, max OP, f, w; staple: plus
min OP, ptype, and move and ensemble after f and w).

What a piece is does not change (§3, §9): every (path, ensemble) pair with a nonzero weight gives the path
cut at its first frame past the ensemble's M (searched from the core start), and with `--reversed` the part
before its last M crossing, read backwards. M of ensemble column e is λ_max(e−1, 0), as in the toytis
folders. RETIS/REPPTIS paths are all core. Burn-in, `--thin` and `--paths-per-ensemble` act per ensemble on
the rows of `infretis_data.txt` in file order (the order in which paths ended); the initial load paths are
skipped. The path number of a piece is the infretis path number, shared by its pieces in different ensembles.
Checks: the RETIS example `F_cond_analysis/1D_ASE_infretis/flat_lgv/gamma5` gives identical arrays from
`load/` and from an h5 archive; on 735 random (path, ensemble) pairs of the KCl staple run every core lies
inside (L, R), is entered and left at L or R, and crosses M (the toytis core convention).

**Weights.** Per (path, ensemble), infretis writes path_f (occupancy summed over the cycles the path was
alive: the infinite-swap fraction, or 1 per cycle without it) and path_w (the entry of the W matrix: 1 for a
valid path, the high-acceptance weight for wire fencing, and for StapleTIS 0.5 for LML/RMR paths in the inner
ensembles). infretis/inftools analyse with path_f / path_w. `--weights rejections` = path_f, `staple` =
path_f / path_w (the same factor 2 as the toytis staple weights), `none` = 1.

*Which is right depends on how the sampler used w.* A weight that undoes a sampling factor is right; one
that adds a factor the sampler did not apply biases the pieces, because LML vs LMR is decided after the cut
(the future of the piece). toytis staple: shooting and swaps never use w, the plain repeat counts gave the
exact committor and the factor 2 did not (§9.3). infretis StapleTIS:
- the permanent (infinite swap) uses W with the staple w; the nearest-neighbour `staple_swap` accepts with
  min(1, w_i(X_j) w_j(X_i) / (w_i(X_i) w_j(X_j))). Both target ∏ w P;
- `staple_sh` accepts every valid path, with no min(1, w_new / w_old) (unlike the high-acceptance wire
  fencing). It targets P.

*Test on the data* (`infretis_data.weight_consistency`, needs no committor). With correct weights, a path
valid in ensembles e and e′ has weight_e / weight_e′ = C_e / C_e′, the same for every path. So the ratio
Σ weight_e / Σ weight_e′ over the paths of a class (w_e, w_e′) must not depend on the class. On the two KCl
staple runs (infinite swap, 30643 and 56958 paths, 27–28 ensemble pairs), relative to class (1, 1):

| Class (w_e, w_e′) | path_f | path_f / path_w |
|---|---|---|
| (0.5, 1) | 0.497 ± 0.006, 0.502 ± 0.005 | 0.994 ± 0.013, 1.004 ± 0.011 |
| (1, 0.5) | 1.986 ± 0.032, 1.977 ± 0.020 | 0.993 ± 0.016, 0.989 ± 0.010 |

(χ² against 1: path_f 1000–8300, path_f / path_w 19–36, for 27–28 pairs.) So the occupancy of each path is
split over its ensembles in proportion to w, and **path_f / path_w is the right weight for these runs**;
path_f alone would bias the pieces by a factor 2 for the 42% of the occupancy with w = 0.5. That is the
loader's default for every infretis run, except StapleTIS with shooting only (no infinite swap and
`staple_swap_frac = 0`), where nothing uses w and path_f is right.

*What is left.* The test sees only how a path's occupancy is split over its ensembles, not which paths are
present: those come from shooting, which accepts LML/RMR paths (w = 0.5) as readily as w = 1 paths. For a
chain with the swaps' target ∏ w P, the shooting acceptance would need min(1, w_new / w_old). Without it,
paths that are LML/RMR in the ensemble that generates them are over-generated by up to a factor 2 relative
to that target, and no weighting of the output undoes this. The size of the effect is not known. It is
largest where w changes between the old and new path of a shooting move. Two ways to make the sampler
consistent: add the factor to `staple_sh` (like wire fencing; path_f / path_w is then exact), or use
w = 1 in W and the staple swaps and apply the staple factor only where the crossing probability is computed
(path_f is then exact). A run of a toy system with a known committor (the flat Brownian staple test of §9.3,
in infretis with turtlemd) would measure the effect; not done yet.

### 15.1 Flat Brownian staple test in infretis, and the last-ensemble B-to-B weight bug (2026-11-17)

That test is now done with the ASE engine instead of turtlemd: `examples/data/infretis_inputs/flat1d_br` (flat
potential with walls, overdamped, kT = 1, γ = 5, A: λ ≤ −0.1, B: λ ≥ 0.3, interfaces −0.1, 0, 0.1, 0.2, 0.3),
StapleTIS with infinite swap, 50 000 cycles, 37 964 paths (`infretis_data.txt` and `archive.h5` copied from the
workstation). Fit: `infretis_staple_1d.ipynb` (A/B traps, stopped ends; burn-in 0.3, 5000 paths per ensemble);
reference: the exact committor of the discrete chain (linear to 3·10⁻⁶ here). Max over λ bins of fit − exact:

| weighting | mirrored pieces too | forward pieces only |
|---|---|---|
| path_f / path_w ('staple') | +0.063 (RMS 0.049 over frames) | |
| path_f ('rejections') | +0.017 | +0.022 |
| path_f, rows 30–65 % only | +0.015 | +0.022 |
| path_f, rows 65–100 % only | +0.029 | +0.033 |

Both halves of the run are biased upward with path_f, so this is not noise. For scale: the same fit on the six
older 20 000-cycle runs of the same system (`op_loop/staple_weights`: shooting only, infinite swap,
nearest-neighbour swaps, two seeds each) gives |fit − exact| ≤ 0.018 with both signs, also for shooting only,
where nothing uses w and path_f is exact by construction: that is the noise level of these runs (TIS paths are
strongly correlated, and `zqs_z` (1.2–2.6 everywhere) cannot see a smooth tilt of q along λ).

**Cause: the B-to-B paths of the last ensemble.** In the last ensemble (0.1, 0.2, 0.3) the RMR paths (ptype
`4RMR3` / `3RMR4`) start and end in B, with only those two frames in B: a core from B below M and back, with
nothing to extend, so the coin flip of `staple_extender` gives the same path either way and w must be 1.
infretis commit 1ed2805 (2026-11-16 19:26) sets exactly this case to 1.0 (`calc_cv_vector` /
`staple_pptype_weight`; the current checkout gives 1.0 for these paths). This run was made with an infretis
version without that fix and stored path_w = 0.5 for them (the older local runs stored 1.0). Rescaling only
these pairs' weight (full run, forward pieces):

| weighting | B-to-B pairs | max fit − exact | RMS per bin |
|---|---|---|---|
| path_f | × 1 (as stored) | +0.022 | 0.016 |
| path_f | × 2 | +0.066 | 0.047 |
| path_f | **× 0.5** | **+0.003 / −0.013** | **0.007** |
| path_f / path_w | × 0.5 | +0.041 | 0.024 |

So with the wrong w = 0.5 the B-to-B paths carry twice the path_f they should, and their pieces, which all end in
B, pull q toward B; halving them brings path_f to the noise level of the older runs. The mechanism is not
derived here. A plausible one: under infinite swap each path's occupancies over its ensembles sum to 1 per cycle,
so a path valid in only one ensemble keeps its full occupancy whatever its w, while the sampler's other moves
generate it as if w were 1. path_f / path_w stays biased even after the correction: that is the doubling of the
genuine LML/RMR staples (`docs/op_loop_report.md`), with the same S shape as on the older runs (+0.025 / −0.019
there).

**Loader correction.** `infretis_data.find_bb_weight_bug` finds the affected pairs: path_w = 0.5 in the last
ensemble and the path starts and ends at or beyond λ_B (794 of the 5000 selected last-ensemble paths here).
`load_infretis_data(bb_weight_fix='auto')` (the default; command line `--bb-weight-fix auto|on|off`) halves
their 'rejections' weight when it finds such pairs and says so; runs made with a fixed infretis (or the older
runs with w = 1) have none and are unchanged (checked on `staple_weights/inf`). The 'staple' weighting is not
corrected. Checked: the corrected weights equal the ones of the fit test above. Runs made after updating the
workstation's infretis to 1ed2805 or later need no correction.

Scripts of these tests: `examples/figures_by_potential/1d_flat/infretis_staple/flat1d_br/bb_weight_test/`.

### 15.2 Curved-channel staple run: RPE weights, short chains and brute-force MD pieces (2026-12-11)

**Question.** Do RPE path weights (the staple RPE of `inftools.istar.rpe`) give a better committor fit than the
Monte Carlo weights? The question came up on OAH–G5, where the NPNEq fit and the n_deep-split staple MSM disagree at
λ 0.45–0.75. It turned into a check of the whole staple pipeline.

**Run and reference.** `op_loop/loop_cc/production`: the curved channel (§10.5), Brownian, infretis StapleTIS with
infinite swap and a learned λ whose A and B equal the state CV (y ≤ 0.15, y ≥ 0.85), 8302 rows after a burn-in of 0.3.
Reference: the discrete-time exact committor `2d_curved_channel/exact/q_exact_h0.0015.npz`. It agrees with
1M-trajectory shooting to ~10⁻³ (`exact/shooting_check.png`). The run's dynamics match it: per step, RMS 0.00707
(reference √(2μkT) = 0.00707), mobility along y 0.00050 (reference 0.0005) and kT 0.050 (`dyn_check.py`). Short runs
are emulated by taking the first N rows after the burn-in, as one consecutive stretch of the chain. The loader is
the same as in the notebooks (rejection weights, A/B traps, stopped ends). The fits use 1000 + 6000 iterations,
envelope 1 then 0.01, gamma 0.1. Scores are taken against the exact q, with the same weights for every fit.

**1. RPE weights do not help.** Per frame, the RPE weight is the sum of F over the hops that contain the frame, as in
the G5 notebook's `rfit_weights` cell. Variants: A+B equilibrium ('rpe'), and the same rescaled per λ bin to the MC
total ('rpe_lambda'). For comparison, 'pcross' rescales each ensemble's pieces to its crossing probability.

| rows | weights | RMS of the λ-profile vs exact | max error | exact q under these weights, max \|z\| |
|---|---|---|---|---|
| 300 | MC | **0.041** | +0.073 | 2.5 |
| 300 | pcross | 0.047 | +0.075 | 1.8 |
| 300 | RPE / RPE per λ | 0.054 / 0.056 | −0.113 / −0.116 | 4.1 |
| 1500 | MC | 0.095 | +0.151 | 5.1 |
| 1500 | RPE / RPE per λ | **0.042** / 0.043 | +0.075 / +0.076 | 9.3 |

- **The RPE weights cut the effective sample size 10–19×**: 5.4k against 102k effective frames at 300 rows, and still
  2–5× within a single λ bin. Hop weights F vary a lot between paths.
- **At 300 rows the error flips sign** (+0.07 MC, −0.11 RPE).
- **At 1500 rows RPE only looks better.** Under its own weights the exact q scores worse (9.3 against 5.1 under MC), so
  the closer fit comes from errors cancelling.
- **Per-λ rescaling makes no difference**: the problem is within the bins.
- **Use the MC weights.** The RPE weights belong in the free energy (`npneq_tis_free_energy.md`), not in the fit.

**2. Short chains bias the fit while `zqs_z` looks converged.** In the table above, the MC fit gets *worse* with more
rows: λ-profile RMS 0.041 at 300, 0.095 at 1500, both too high at λ ≈ 0.7. Forward pieces only did not fix it
(1500 rows: max +0.152). On the full run (forward pieces, MC weights) both the exact q and the fit are fine:

| data (forward pieces, MC weights) | exact q, max \|z\| (all; ensembles 1, 2, 5, 8) | fit `zqs_z` | fit RMS of the λ-profile | max error |
|---|---|---|---|---|
| 1500 rows | 3.39; 5.00, 0.93, 3.15, 1.50 | 1.54 | 0.100 | +0.152 |
| full run, 8302 rows (3.6M frames) | **2.41; 2.33, 0.97, 1.92, 1.91** | 0.99 | **0.016** | **0.026** |

On short stretches of the chain the exact q fails and the fit sits 0.15 off with `zqs_z` 1.5–2.0. The sampling itself
is right:
- **Overall crossing probability:** P(B | A exit) is 6.50 ± 0.10 ·10⁻⁴ in brute-force MD (7.2M A exits,
  `md_pcross.py`), against 5.9, 7.6 and 8.2 ·10⁻⁴ from the 300-row, 1500-row and full runs.
- **Ensemble [0+]:** the MC-weighted fraction of forward pieces that reach each interface before their stop agrees
  with MD pieces cut by the same rule in the learned λ, within 1σ at every interface (full run, 1451 pieces, bootstrap
  over pieces; `ens1_check.py`). With uniform weights these fractions are 2–20× too high.

Most likely cause: consecutive MC paths share segments, while the standard error treats paths as independent, so a
short stretch of the chain carries far less information than the error bars claim. This adds to §6.1 and §15.1 (the
noise level of short runs): **for staple data, the run length decides how far a fit can be trusted, not `zqs_z`.** As a
side note, the λ-only staple MSM's A-side committor is 2–3× above the exact one at λ 0.5–0.75 (1500 rows,
`msm_vs_exact.py`). With the crossing probability right, that is most likely memory in the λ-only MSM (λ is a 2D
coordinate here), not a sampling error.

**3. Brute-force MD pieces** (`md_staple.py`).
- **MD:** stride-1 Euler–Maruyama exactly as the reference (μ = 0.0005, kT = 0.05), 1024 walkers × 250k steps.
- **Pieces:** started at random crossings of each interface (the loop_cc interface values, applied to y), forward
  from the first frame past the crossing. Mirrored pieces run backwards from the frame before it. Each piece stops at
  the first completed staple turn (an extremum at least 2 interfaces past the start, then recrossing the
  second-to-last of them), at A/B, or after 20 000 frames.
- **Weights:** 1 per frame. Every start depends only on the past, so the exact q must pass.

| exact q, max \|z\| | K = 300 pieces/interface (1.8M frames), seeds 1 / 2 | K = 800 (4.7M frames) |
|---|---|---|
| plain MD windows (null level) | 1.56 | 1.67 |
| forward staple pieces | 2.43 / 4.15 | 2.13 |
| mirrored staple pieces | 4.70 / 5.50 | **7.54** |
| time-reversed plain MD windows | 2.50 | 3.07 |
| control: q + 0.05 sin(πq), all pieces | 6.07 / 6.60 | 9.57 |

- **Forward pieces pass.** The cut, the stopped ends, the traps and the criterion are right on staple-shaped data.
  Seed 2 (4.15) shows that the max over bins and lags is heavy-tailed.
- **Mirrored pieces fail more strongly the more data there is.** Euler–Maruyama is not exactly time-reversible, and
  time-reversed plain windows fail too. Mirrored staple pieces start at interface crossings, where q is steepest, so
  the bias shows more there than in random windows. It appeared at ~10⁶ frames. Whether it matters for a fit depends
  on the trade-off with the extra data (§9.1). On the 1500-row loop_cc data, forward-only and both pieces gave the same
  error, so the mirrored pieces were not the cause there.
- **Weights alone don't inflate the criterion.** Random lognormal weights per piece, independent of the trajectories
  (forward MD pieces, p95/p5 up to 140×, ESS down to 8%), give max |z| 1.5–2.6 for the exact q, the same as unweighted
  (2.1; `zq_weight_calib.py`).

**Consequences.**
- Fit with the MC weights, not the RPE ones.
- On short staple runs, expect errors of order 0.1 in q at mid-λ even when `zqs_z` ≲ 2. Check them with an
  independent reference (shooting, independent halves of the chain), and prefer longer runs over reweighting.
- For Euler–Maruyama toy runs with many millions of frames, check the mirrored pieces against a forward-only fit.

Scripts, logs and the fit-vs-exact plot: `examples/figures_by_potential/2d_curved_channel/brownian_g10/staple_checks_2026-12-11/`.
`rpe_toy.py` does the fits (`<rows> <seeds>`; environment variables `RPE_TOY_WEIGHTS`, `NO_REVERSED`, `WEIGHTING`,
`TAG`) and `evaluate.py` the scores. The `zq_*.py` scripts compute the exact q's stopped Z_q per subset or weighting.
The fit results (`results/*.npz`, 440 MB) were not kept.

### 15.3 OAH–G5: direct shooting tests of the committor (2026-12-11/12)

**Question.** On OAH–G5 the NPNEq fit and the staple MSMs disagree, near A and again at λ 0.45–0.75 (λ = d_ring, nm;
A: λ ≤ 0.05, B: λ ≥ 2.0). Unbiased shooting from stored frames tests them without either method.

**Method** (`examples/systems/octa_acid/runs/g5_tis/shoot_band.py`, `select` / `run` / `summary`).
- **Frames:** taken from `seed_staple/load` paths whose trr files still exist, stratified over λ bins, at most two per path.
- **Shots:** each frame gets 16 shots with fresh Maxwell–Boltzmann velocities. The MD uses infretis' own GROMACS engine,
  order parameter and `gen_vel`, exactly as in a shooting move. Frames are written every 1 ps (500 steps).
- **Outcome:** a shot counts as a hit if it reaches the target before falling back to λ ≤ 0.1. It is undecided at
  6000 frames; none was.
- **What is tested:** with B beyond the target, P_hit ≥ q(x). The lower level 0.1 instead of λ_A skips the slow
  last part of rebinding and costs ~1e-4 in q.
- **Comparing models:** each model's q is converted to the same quantity as p = (q − q_lo)/(q_hi − q_lo), with q_lo
  and q_hi its own q at the lower level and at the target.

| batch | frames (wet / dry) | band λ | target | shots | hits | P_hit | shot length (median / max) |
|---|---|---|---|---|---|---|---|
| 1 (`shoot_band/`) | 12 (8 / 4) | 0.15–0.45 | 0.6 | 192 | 51 | 0.266 | 98 / 3339 ps |
| 2 (`shoot_band2/`) | 16 (13 / 3) | 0.50–0.70 | 1.0 | 256 | 116 | 0.453 | 169 / 2791 ps |

"Wet" means the deep pocket holds a water (n_deep ≥ 0.5).

| λ bin | 0.15–0.25 | 0.25–0.35 | 0.35–0.45 | 0.50–0.55 | 0.55–0.60 | 0.60–0.65 | 0.65–0.70 |
|---|---|---|---|---|---|---|---|
| P_hit (64 shots each) | 0.17 | 0.22 | 0.41 | 0.38 | 0.33 | 0.47 | 0.64 |

**1. Water in the pocket is a hidden coordinate (both batches).**
- **Batch 1:** at the same λ, wet frames escape 6× more often than dry ones: 47/128 = 0.37 against 4/64 = 0.06.
- **Batch 2:** the gap is smaller but the same way round: 0.51 (106/208) against 0.21 (10/48).
- **Per frame**, P_hit at one λ ranges from 0 to 0.38 (λ 0.21–0.26), more than the ±0.12 of 16 shots.

**2. Near A (batch 1), the fit without histories is right, and so is the MSM split by n_deep. The λ-only MSM and the
lagged-history fit fail.**

The fit and the MSMs come from the notebook `examples/infretis_oah_g5_npneq_cvs.ipynb` (shooting-test cell). The q at
the shot frames is taken from the 10 nearest loaded band frames in 8 CVs; that kNN reproduces the fit's q to RMS 0.006.

| model | lnL | expected hits, wet (47 observed) | expected hits, dry (4 observed) |
|---|---|---|---|
| observed per frame (best possible) | −88.0 | 47 | 4 |
| **MSM split by n_deep** | **−96.2** | 53.4 | 4.1 |
| fit, no histories | −101.3 | 65.1 | 6.6 |
| one P_hit for every frame | −111.1 | – | – |
| MSM, λ only | −155.8 | 13.4 | 4.6 |
| fit, histories [0, 1] | −167.2 | 105.8 | 12.6 |

- **The λ-only MSM averages the wet and dry turns together.** On wet frames its q is ~80× too low (0.002 against
  0.15–0.16).
- **The fit and the split MSM agree** at the shot frames: q 0.161 against 0.151 on the wet frames at λ 0.21–0.26. They
  differ only through q_hi (0.34 against 0.43 at λ 0.6).
- **The lagged-history fit is about 2× too high** everywhere in the band. Lagged histories are dropped for this system.

**3. Mid-λ (batch 2): the split MSM overpredicts. The fit and the λ-only MSM are acceptable.** This comparison is
**approximate**:
- each model's q(λ) was read off the notebook's `msm_split_vs_fit.png` curves (wet/dry averaged), not taken per frame;
- p uses q_lo at λ 0.1 and q_hi at λ 1.0, where the models agree (q ≈ 0.78–0.80).

The exact per-frame comparison (the notebook cell with `SHOOT_DIR = .../shoot_band2`) has not been run yet.

| λ bin | observed | split MSM | λ-only MSM | fit |
|---|---|---|---|---|
| 0.50–0.55 | 0.375 | 0.44 | 0.34 | 0.40 |
| 0.55–0.60 | 0.328 | 0.53 | 0.44 | 0.46 |
| 0.60–0.65 | 0.469 | 0.61 | 0.53 | 0.49 |
| 0.65–0.70 | 0.641 | 0.69 | 0.63 | 0.52 |
| lnL (constant 0.45: −176.3) | – | −175.8 | −169.0 | −172.4 |
| expected hits (116 observed) | – | 145 | 124 | 120 |

- **The split MSM's excess is the one firm result:** 145 expected against 116 hits (about 3.5σ), mostly at λ 0.55–0.65.
  The n_deep split fixes the low-λ range but overshoots here.
- **The observed curve** is flat at ~0.35 up to λ 0.6, then rises steeply. That is the split MSM's shape, about
  0.15 lower.
- **The fit is below the data at λ 0.65–0.70** (0.52 against 0.64, ~2σ). This rests on the read-off curve, which jumps
  from 0.42 to 0.79 between λ 0.7 and 0.8.
- **The differences between models are small:** 0.05–0.2 per bin against ±0.06 shot noise. All three lnL are within 7
  of the constant model.

**Consequences.**
- At λ < 0.45, the near-A result of the fit without histories stands independently. This agrees with §15.2's toy
  result, where short-chain errors stay ≤ 0.02 at low λ.
- At mid-λ, an error of ~0.1–0.15 in either method is plausible with ~1750 staple paths (§15.2: short chains). The shots
  rule out neither the fit nor the λ-only MSM there.
- For a sharper test, run the notebook's per-frame comparison on batch 2. More frames at λ 0.55–0.75 would also help,
  since 16 shots per frame are enough and the frames limit the test.
- Cost: about 1.3 s of wall time per MD frame per worker. Batch 1 took ~4 h with 8 workers; batch 2 took ~6.5 h with 5
  workers on the workstation.

Files: `shoot_band*/frames.json` and `settings.json` (the setup), `results_*.jsonl` (one line per shot),
`summary_frames.csv` (P_hit and the CVs per frame) and `shoot_band2/shoot2_pred.png` (the batch-2 read-off comparison).

### 15.4 1D Langevin well: the memory index of the staple productions, and why even the exact committor is not memoryless (2026-12-17)

**Question.** The tistools memory analysis of a StapleTIS production gives, per target interface k, a noise-corrected
memory index: the spread of q(i,k) over the starting interfaces i (in % of √(q̄(1−q̄))). It is 0 for a Markov
interface sequence. For the 1D well with ASE Langevin (`well_lgv`: kT 1, γ 1, dt 0.005, CVs (x, v), A: x ≤ −0.35,
B: x ≥ 0.35) the productions of `loop_well_lgv` gave indices far above the Brownian controls.

| run | λ | cycles | paths (after 10 % burn-in) | forward index max / mean | backward index max / mean | rate (reference 0.3370) |
|---|---|---|---|---|---|---|
| `production` | learned λ₇ (x, v) | 100 000 | 35 829 | 220 / 122 | 51 / 18 | 0.328 ± 2.5 % |
| `production` (first 20 000 cycles) | learned λ₇ | 20 000 | 7 105 | 185 / 95 | 60 / 25 | 0.340 ± 6 % |
| `production_seed` | seed λ = x | 100 000 | 52 258 | 57 / 27 | 57 / 26 | 0.339 ± 1.6 % |
| `production_seed`, trimmed | x | 20 000 | 10 451 | 58 / 30 | 59 / 30 | 0.331 ± 6 % |
| `loop_well_lgv_exactq/production_exactq` | **exact q(x, v)** | 20 000 | 3 467 | **452** / 156 | 37 / 22 | 0.377 ± 7.3 % |
| `loop_cc/production` (Brownian) | learned | – | 11 859 rows | 22 / 12 | 17 / 11 | – |
| `loop_z_dp/production_exactq` (Brownian) | exact q | – | 23 083 rows | 50 / 14 | 19 / 10 | – |

The forward index of the learned λ per target k = 3…7 is 173, 220, 129, 54, 37 (100 000 cycles; 20 000 cycles gave
185, 76, 142, 34, 37), so more data does not remove it. Values above 100 % occur because k = 3 has only two starting
interfaces (i = 0, 1): q(0→3) = 0.95 (weight 15 167) against q(1→3) = 0.27 (weight 475, error ≈ 0.02). The rates are
all within 2σ of the reference.

**What was ruled out (the sampler and the order parameter).**
- **How infretis computes λ on reversed paths.** The ASE engine stores phase points without `pos` and `vel`
  (`snapshot_to_system` resets them); `Path.reverse` copies each phase point, toggles `vel_rev` and calls the order
  function again; `infretis_orderp._ensure_phase_point` then reads the frame from the trajectory file and applies the
  sign, so a reversed path gets λ(x, −v).
- **The stored data.** On 987 sampled paths (159 457 frames) of the learned-λ production the recorded λ equals
  λ₇(x, v) to 5·10⁻⁶ (no frame off by more than 10⁻⁴), and the recorded v correlates with the finite-difference
  dx/dt at 0.995 on average (minimum 0.951, no path below 0.2) in every path type, including the reverse-orientation
  types (RML, RMR, nRML0).
- **The quality of λ₇'s surfaces.** The loop's own diagnostic (spread of the exact logit q over each λ₇ isosurface,
  pass 7) is 0.02–0.07 for q between 0.045 and 0.95 and 0.6–2.4 only for q ≤ 0.01.

**A check that does not work here: q_exact at the interface crossings.** The exact q at the first frame past each
interface has a logit spread of 0.3–2.3, strongly different for upward and downward crossings, for the learned λ, for
the seed λ and also **when the exact q itself is used as λ on the same stored paths** (level 0.01: sd 2.2; level 0.5:
sd 0.49, mean q_up 0.55 against q_down 0.47). It therefore cannot tell a good λ from a bad one in this system. The
reason is in the per-step jumps of the exact q along the stored paths:

| q range | 0.001–0.01 | 0.01–0.05 | 0.05–0.2 | 0.2–0.5 | 0.5–0.8 | 0.8–0.95 | 0.95–0.999 |
|---|---|---|---|---|---|---|---|
| median abs. step in logit q | 0.51 | 0.33 | 0.21 | 0.023 | 0.037 | 0.20 | 0.38 |
| 90th percentile | 1.60 | 0.88 | 0.60 | 0.27 | 0.24 | 0.58 | 1.06 |
| fraction of steps above 1 logit | 0.20 | 0.07 | 0.01 | 0.001 | 0.000 | 0.018 | 0.11 |

**The exact-q production is not memoryless.** Its forward q(i,k) matrix is saturated: most entries are 0.8–1.0, row 0
(excursions from A) is 1.00, 1.00, 0.998, 0.999, 0.978, 0.908, 0.883 for k = 2…7. For an exact committor and
continuous crossings one expects q(·,k) = (q_{k−1} − q_{k−2}) / (q_k − q_{k−2}) = 0.186, 0.162, 0.302, 0.364, 0.667,
0.283 for the interfaces at q = 0.003, 0.0161, 0.084, 0.241, 0.5157, 0.6528. The Brownian exact-q control has
q(i,k) flat at 0.25–0.30 over all i, as it should.

**Brute-force MD, no path sampling** (`memory_checks_2026-12-17/milestone_md.py`, `milestone_md2.py`). 2000 walkers
of the same chain (`exact_tools.vec_step_xieta`), 300 000 and 100 000 steps, q from the exact grid. Milestones at fixed
q levels L; a walker's milestone c changes when q ≥ L_{c+1} or q ≤ L_{c−1}. Counted: the next milestone, given the
milestone c and the direction it was reached from. For a memoryless chain P(up) does not depend on the arrival
direction.

| levels | c | q-theory P(up) at q = L_c | P(up), arrived from below | P(up), arrived from above |
|---|---|---|---|---|
| 0.003, 0.0161, 0.084, 0.241, 0.5157, 0.6528 | 1 | 0.186 | 0.93 | 0.08 |
| | 2 | 0.162 | 0.48 | 0.09 |
| | 3 | 0.302 | 0.60 | 0.21 |
| | 4 | 0.364 | 0.56 | 0.30 |
| | 5 | 0.667 | 0.74 | 0.52 |
| | 6 | 0.283 | 0.43 | 0.21 |
| 0.1, 0.3, 0.5, 0.7, 0.9 | 1 | 0.333 | 0.81 | 0.23 |
| | 2 | 0.500 | 0.64 | 0.40 |
| | 3 | 0.500 | 0.61 | 0.39 |
| | 4 | 0.500 | 0.60 | 0.36 |
| | 5 | 0.667 | 0.77 | 0.18 |

**Why: arrival overshoot.** The exact q is a martingale of the chain, but it is not continuous at the scale of the
interface spacing. A thermal velocity kick of about 0.1 per step times a steep ∂q/∂v moves q by about ±0.04 at q = 0.5
and by ±0.8 in logit at q = 0.1. The first frame past a level therefore lies beyond it, on the side the walker came
from (mean overshoot in logit q: +0.17 from below and −0.17 from above at level 0.5; +0.27 / −0.23 at 0.3; +0.80 /
−0.31 at 0.1). The probability to reach the upper neighbour next is the martingale value of the *arrival* point,
P(up) = (q_arrival − L_{c−1}) / (L_{c+1} − L_{c−1}). With the measured mean overshoot this gives 0.65 / 0.39 at level
0.3 (observed 0.64 / 0.40) and 0.60 / 0.40 at level 0.5 (observed 0.61 / 0.39). The memory index of the staple
analysis measures this direction dependence.

**Conditioning on the arrival point (2026-12-18; `milestone_md3.py`, `mil3_an.py`, logs `milestone_conditional_on_qarrival.out`,
`milestone_sparse_conditional.out`).** Recording the q of the first frame past each level, the next milestone depends
on the *arrival side* only through that q: in 8 bins of q_arrival the observed P(up) follows
(q_arrival − L_{c−1}) / (L_{c+1} − L_{c−1}) within about 0.02 at every interior level (levels 0.3, 0.5, 0.7; levels
0.1 and 0.9 deviate by 0.05–0.15 because the lower end of the window is the A / B plateau, where q jumps). The
only bins reached from both sides (q_arr within 0.005 of the level) give the same P(up) (0.488 / 0.496 at level
0.3, 0.503 / 0.492 at level 0.7). Arrivals from below have q_arr > L and from above q_arr < L, and q_arr is the only
thing that carries the direction. The arrival jumps are far larger than the typical per-step jump, because a crossing
selects the large steps: for arrivals at q = 0.5 from the milestone below, |Δq| over the crossing step has median 0.083
and 90th percentile 0.30 (the 100 k-step median over all steps is 0.006). Widening the levels does **not** reduce
the effect (levels 0.1 / 0.5 / 0.9: P(up) 0.68 from below, 0.32 from above at level 0.5, difference 0.365 against
0.222 for the 0.2-spaced levels). Split by the previous milestone (`milestone_sparse_by_previous.out`), arrivals at
level 0.5 have q_arr median 0.53 (5–95 %: 0.50–0.72, P(up) 0.56) from the milestone at 0.1, but 0.725 (0.53–0.88, P(up)
0.77) from the A plateau (q ≡ 0, x ≤ A), and 0.47 / 0.274 (P(up) 0.44 / 0.23) from the milestone at 0.9 / the B plateau:
a walker leaving A or B carries a large velocity and lands far past the level. So the answer to "are the turns at the same interface
different" is yes: the states at which a path reaches interface i are different depending on where it came from, and
q differs between them by much more than the interface spacing allows for.

**Consequences.**
- The index of 95–122 % of the learned λ is **not** a defect of λ₇ and **not** of the sampler or of the path
  reversal: the exact λ is just as bad, and plain MD without path sampling shows the effect.
- A memory index of 0 requires that λ changes by much less than the interface spacing per step. That holds for the
  overdamped Brownian runs (the index of the exact-q Z run is 3–18 % except at the last two interfaces: 26 and 50 %) and not for the
  underdamped chain at dt = 0.005 with an (x, v) coordinate. The seed λ = x has small jumps (dx = v·dt ≈ 0.005 against
  an interface spacing of 0.1), which is why its index (27 %) is lower although x is the worse coordinate.
- The rates in the table agree with 0.3370 within 2σ (the exact-q run is +12 %, with 3 467 paths and a 7 % error).
  Whether the overshoot biases the rate was not tested.
- Not tried: a smoother λ (q on velocity-averaged or coarse-grained coordinates), a much smaller time step (the
  jumps scale as √dt), or interfaces only in q = 0.2–0.8 with wider spacing (the effect is still 0.2–0.24 in P(up) at
  spacing 0.2).

**Caveats.**
- The exact-q production has only 3 467 paths (20 000 cycles, error of the rate 7 %); its matrix entries with weights
  below ~500 are noisy and the 452 % at k = 3 rests on two starting interfaces.
- The milestone chain of the MD test is not identical to the staple q(i,k) (no ensembles, no path weights); it tests
  the property that makes the index zero, not the index itself.
- `mean |q − q_diffusive|` printed during this investigation (0.39 learned, 0.38 trimmed seed, 0.44 full seed) is not
  the memory index: the diffusive reference of the script is a crude free-energy and spacing estimate, and a Markov
  chain that is not diffusive differs from it too.
- The first 20 000 cycles of the learned production cost 1.67 M MD steps (84 per cycle; seed λ 117 per cycle; exact-q
  λ 34 per cycle, 0.68 M for 20 000 cycles), from `rates.json` / `restart.toml` (`tsubcycles`). The MD-step axis of the
  convergence plots used accepted paths times the mean MD steps per path of the run.

**Code and files.**
- `examples/param_lambda/loop/exact_lambda_lgv.py` builds the exact q(x, v) of the ASE chain as an `ExactLambda` grid
  (`infretis_orderp.ExactLambda` is now velocity-aware); config `configs/loop_well_lgv_exactq.toml`; run in
  `op_loop/loop_well_lgv_exactq/production_exactq`, prepared with the same six q levels as λ₇'s interfaces.
- `examples/figures_by_potential/1d_cos_well/memory_checks_2026-12-17/` holds the scripts and logs of this section:
  `milestone_md*.py` (the brute-force test), `mem_idx.py` (the noise-corrected index of any production directory),
  `well_vsign.py` (λ and v-sign check of stored paths), `well_step.py` (per-step jumps of the exact q),
  `well_cross*.py` (crossing checks), `qmat_*.py` (printing q(i,k) and its weights).
- The memory and convergence plots of the three well productions: `memory_analysis/` of each production directory and
  `loop_well_lgv/figures/convergence_100k/`, `convergence_seed_20k/`.

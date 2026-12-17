# The learning loop with dp2 placement: plan, hard checks, warnings (state of 2026-12-16)

`[interfaces] method = "dp2"` (`examples/param_lambda/loop/dp2.py`, wired in `loop/passes.py`) replaces the older dp of
[`op_loop_placement.md`](op_loop_placement.md) (Part 2). It runs in `configs/loop_oah_g5.toml` (OAH-G5, laptop) and
`configs/loop_z_dp2.toml` (Brownian Z, workstation). This note describes the loop as implemented now, with the **hard checks**
first (what each one measures, its limit, why it exists, what happens when it fails), then the checks that only warn, then the
data behind the placement, the config keys and the evidence for the choices.

Notation: λ is the learned order parameter, λ_A and λ_B the state boundaries, λ_0 = λ_A < λ_1 < … < λ_{n-1} = λ_B the
interfaces. A *window* (L, M, R) is three consecutive interfaces and belongs to the ensemble of its middle interface M; a *pair*
is two neighbours. fw = P(reach R before L | crossed M upwards), bw = P(reach L before R | crossed M downwards), p0 = P(reach λ_1
| excursion from A) (the [0+] pair). P_A = p0 × (a product over the windows), so one window with p near 0 zeroes everything
beyond it.

## 1. The loop in one picture

```mermaid
flowchart TD
    P0["Pass 0: infinit (RETIS), seed lambda = state CV<br/>combo table over all iterations"] --> T
    subgraph PASS["pass k = 1 .. max_passes"]
        T["Teacher: NPNEq committor fit<br/>3 seed trials x 1000 it, best one continued"] --> S["Student: MLP of logit q, exported as lambda_k"]
        S --> D["Diagnostics: SD(Z_q), stability vs lambda_k-1,<br/>prospective SD(Z_q), OOD fraction"]
        D --> PL["Placement (dp2): one dynamic program on the<br/>history replayed under lambda_k"]
        PL --> R["Sampling run: staple TIS, lambda frozen,<br/>cycles = 200 x ensembles"]
        R --> RC{"Re-check on the run's own paths<br/>(section 3.2: HARD)"}
        RC --> ST{"Stop test<br/>(section 3.4, from pass 2)"}
    end
    ST -- "all criteria met, or budget reached" --> F["Freeze: lambda fixed"]
    ST -- "continue" --> T
    F --> G{"last pass's re-check OK?"}
    G -- yes --> PR["Production set = that pass's interfaces"]
    G -- no --> V["Verification round (re-place, run, re-check),<br/>up to verify_rounds"]
    V --> VC{"re-check OK?"}
    VC -- yes --> PR
    VC -- no --> V
    VC -- "rounds used up" --> X["freeze REFUSED (nothing written)"]
    PR --> PROD["Production run: P_cross and rate from iSTAR"]
```

A failing re-check does **not** stop the learning loop: the next pass places its interfaces from the new data. Re-check failures
matter at the end: the production set must be one whose re-check passed (section 3.3).

What a pass writes, in order: teacher (`pass_k/teacher.json`), student and export (`models/`), `fit.json` (lambda, interfaces,
diagnostics: a restarted loop resumes from it), `placement.json`, the run (`pass_k/run`, resumable from `restart.toml`), the pool
entry, `state.json`.

## 2. How the interfaces are placed

```mermaid
flowchart TD
    H["History: every stored path of the pool,<br/>stored CVs replayed under the NEW lambda<br/>(+ long unfinished moves)"] --> TB
    TB["Tables on a grid of candidate levels<br/>passages fw/bw, p0, window times T90, skips, empty regions"] --> DP
    DP["DP over chains 0 -> ... -> N-1 (pairs of interfaces)<br/>cost = pair terms + window terms"] --> E{"windows with empty<br/>shooting regions > cap?"}
    E -- yes --> BAN["ban those windows, solve again (<= 25 rounds)<br/>unless a ban pushes a window below p_min"]
    BAN --> DP
    E -- no --> OUT["interfaces + per window fw, bw, measured?, T90<br/>+ lists below_floor, below_min, skip_charged, empty_accepted"]
```

**History and tables** (`passes._exit_history`, `interfaces.build_exit_data`, `dp2.passage_tables` …):

- The candidate levels are `dp2_grid_q` (100) levels equally spaced in logit q plus `dp2_grid_frames` (60) quantiles of the
  history's frames (candidates where frames, hence traps, crowd) plus `dp2_grid_a` (4) extra nodes between λ_A and the first
  node.
- **Passages (fw, bw):** per window, first passages after crossings, counted by `passage_first = "all"` (an event starts at the
  first crossing of M since the path touched L resp. R and ends only at R resp. L), restricted to *free* frames (the stored path
  already crossed the middle of every ensemble it holds weight in; before that its future was selected). Counts are per
  crossing, not per series (per series gave 0.17–0.34 for pairs that ran at 0.02–0.09).
- **p0:** from the stored [0+] ensemble weights, only paths that start in A (down-coming paths in [0+] inflated p0 7×).
- **Window times T[l, r]:** the `duration_q` (0.9) quantile of the time to leave the window from frames inside it, **by
  Kaplan–Meier** (`duration_km`): a series that ends inside a window (staple paths end at their own narrow windows) is censored,
  not an exit at the cut. The plain q90 was 3–20× low in wide trap windows. With `duration_pass0` pass 0's long RETIS paths enter
  the duration table as well (`ed.dur_ed`, barely censored). Durations are unweighted frames: path weights hide traps.
- **Skips and empty regions:** every series weighted once (a few series dwelling at a level otherwise dominate).
- **Pass 1 (no staple history):** pass 0's combined table is the history. The iterations have different interface sets, so
  p0, fw and bw come from **joint WHAM path weights** (`inftools.tistools.path_weights.get_path_weights` on the combo file; one
  weight per path, the natural ensemble of A excursions), passages weighted by them, counts capped by the weights' effective
  sample size. Looser gates apply in pass 1 only: `wham_min_events` 20 and `wham_min_series` 15 (elsewhere `dp2_min_events` 100
  and `skip_min_series` 50), first-pair floor `wham_p_floor_first` 0.15 (elsewhere `p_floor_first` 0.25). From pass 2 the
  staple history is used with the MC weights.
- A window is *measured* when it has ≥ `dp2_min_events` passages from ≥ `skip_min_series` series. Otherwise fw/bw come from the
  model's martingale value fw = (h_M − h_L)/(h_R − h_L), bw = 1 − fw. The log prints `measured: mm….`.

**The program** (`dp2.solve`, O(N³)): minimise Σ pair costs + Σ window costs.

| term | form | kind |
|---|---|---|
| pair crossing probability | ln(p/p*)², p* = `target_p` 0.3 (measured p0 for the [0+] pair) | soft |
| fw below `p_floor` (0.25) | `dp2_w_fw` (10) × ln(floor/fw)² | soft (priority: P_A) |
| bw below `p_floor_bw` (0.25) | `dp2_w_bw` (3) × ln(floor/bw)² | soft (P_B and RPE need it) |
| min(fw, bw) below `place_p_min` (0.15) | `dp2_w_min` (1000) × ln(p_min/p)² | stiff, yields only where no set avoids it (reported as `below_min`) |
| T[L, R] > `duration_budget` | infinite | **hard** |
| end pairs: p0 < `p_floor_first`, last pair < `p_floor_last` | infinite | **hard** |
| skips of a pair above skip_eps/`place_margin` (measured on ≥ 50 series) | `dp2_w_skip` (3) × ln(rate/limit)², up and down | soft; unmeasured pairs use the gap rule gap ≥ c × margin × δ |
| empty regions above `duration_max_empty` (0.15) (≥ 20 excursions) | window banned, re-solve | hard except that p_min outranks it |

## 3. The hard checks

"Hard" here means: the check can fail a pass's re-check, constrains the placement without a penalty, or gates the production
set. The rules are the same ones the placement optimised, measured again on the run's own paths. The remedies are not.

### 3.1 In the placement (hard constraints of the program)

1. **Window duration: T90[L, R] ≤ `duration_budget`.** Why: wall time per cycle. G5's committor is flat in two metastable
   basins (λ ≈ 1.76 and 1.943); before the rule moves stayed there for 20,000–70,000 frames and passes did not finish. A budget
   splits such a window until the exit time is bounded (inside a basin λ changes ~3×10⁻⁴ per frame, so interfaces 10⁻⁴ apart are
   possible). With `duration_rel` (Z) the budget is k × the median window q90 of pass 1 (frozen in `state.json` as `duration_ref`),
   capped by the absolute `duration_budget`: it catches traps, an absolute ceiling covers uniform slowness (a relative rule cannot:
   if every window is slow, the median is too).
2. **First and last pair: p ≥ `p_floor_first` / `p_floor_last`.** Why: p0 is a factor of P_A and is estimated from the fewest
   paths. A first pair at 0.05 dominates the error of the rate. Pass 1 uses 0.15 (`wham_p_floor_first`) because its p0 comes from
   WHAM on pass 0's few paths and with 0.25 the Z pass 1 found no feasible set (measured p0 0.236, WHAM 0.253).
3. **min(fw, bw) ≥ `place_p_min`** (stiff penalty 1000×). Why: a window with fw or bw near 0 zeroes P_A or P_B beyond it
   (bootstraps of G5 verify_1). Placed above the verification's p_min (0.15 vs 0.1) because windows placed at 0.12–0.16 measured
   0.04–0.10 (martingale fallback off by 1.4–1.6×).
4. **Empty shooting regions ≤ cap.** A window above the cap is banned and the DP re-solved. An empty region means infretis
   rejects the move (NSG), so cycles are wasted but nothing is wrong with the sample. Therefore p_min outranks this: if the bans
   would push a window below p_min the previous set is kept and the windows are recorded in `placement.json: empty_accepted`.

### 3.2 The re-check after every pass (`passes._dp2_recheck`, `_duration_check`, `_frame_spacing`)

Run on the pass's **own** accepted paths (and, for durations, the long unfinished moves). The result is `recheck["fails"]`,
printed in the log as `CHECK SUMMARY` with a plain-language line per failure.

| failure kind | measured | limit (key) | why | what follows |
|---|---|---|---|---|
| `p0_low` | measured local p of the [0+] pair | p_min (0.1) | P_A is proportional to p0; a first pair that rarely leaves its start state ruins the rate | next pass re-places |
| `p_fw_low` | local forward p of window m (L → R after crossing M up) | p_min (0.1) | fw zero ⇒ nothing reaches B through this window | next pass re-places |
| `p_bw_low` | local backward p | p_min | bw zero ⇒ P_B / RPE are undefined beyond | next pass re-places |
| `duration` | q90 of the exit time from window m on own paths + long moves | `duration_check_factor` (2) × budget | moves too long for the wall-time plan; factor 2 so that a window placed at the budget does not fail on its own noise | window is split next pass |
| `empty_region` | share of excursions through the window that cross M and have no frame strictly inside (L, R) | `max_empty` (Z 0.2); [0+] skipped when `empty_region_first = false`; windows in `empty_accepted` skipped | infretis rejects these moves | narrower window next pass |
| `frame_spacing` | time between the first two frames of the stored trajectory files | = `frame_ps` | a second engine rewriting the shared mdp gave 1 ps frames instead of 0.1 ps (G5 pass 3, 2026-12-11) and every frame-based check mixed both | stop and fix; durations would be mis-scaled |

How the p checks are evaluated (`_p_floor`): only windows measured by ≥ `p_floor_min_paths` (20) paths count. With
`p_check = "upper"` a window fails only if the **upper 95% bound of a block bootstrap** (`p_check_q`, `p_check_boot` 400, block 20
paths) is below p_min. Why: iSTAR's per-window effective sample sizes are 2–60, so the point value of a healthy window falls
below the limit regularly (G5 run 3: every failure was a window placed at 0.12–0.16 that measured 0.04–0.10). Only *confident*
failures are hard.

Which estimator measures local p matters: the own-run estimate must be iSTAR with the **A-side turn labels corrected**. infretis
mislabelled a path that jumps from beyond λ_2 into A in one frame as a failure (fixed in `repex_staple._a_side_offsets`; test
`test_a_side_turn_offsets.py`; `rates.relabel_a_side` corrects older runs in memory). A replay of a run's own paths through the
placement tables is biased (conditioned on the run's windows) and must not be used as the re-check; history replay of *earlier*
runs is accurate (brute-force Brownian Z: mean |error| 0.04–0.07 on measured windows).

### 3.3 The freeze gate (`passes.freeze`)

The production set must be exactly the interface set of a run with the frozen λ whose re-check on its own paths passed.

- If the last learning pass's re-check is OK, its interfaces are the production set.
- Otherwise up to `production.verify_rounds` (3) verification rounds with λ frozen: re-place (dp2, on the history, the failing
  run's own paths for the thinning), run `verify_cycles` (3000 Z), re-check. The first passing round is the production set.
- If no round passes: `freeze REFUSED`, only `freeze.json` is written. Nothing is started.

Why: a production run on a set that fails its own rules produces a rate with an unquantified bias (the old dp's verify_1–3 all
failed and the freeze was refused on 2026-12-12; that was the reason for dp2).

### 3.4 The stop test (`passes.stop_test`, from pass 2)

All criteria must hold to stop learning; otherwise another pass, at most `max_passes` (7) or `max_md_steps`. Each unmet criterion
is printed with its meaning (`stop test: CONTINUE, n of m criteria not met`).

| criterion | quantity | limit | reasoning |
|---|---|---|---|
| stability | max over committor levels of the variance of logit λ_new on the slabs of λ_old, and the reverse (`diagnostics.stability`, 10 levels from q = 10⁻³ to 0.95) | `stop.stability` = 0.2 (default 3 × floor = 0.04, floor = 0.2²/3 = 0.0133 is the slab width alone); only slabs with ≥ `stop.stability_min_n` (100) frames in the model's own set count | λ must have stopped moving between passes. 0.2 is a variance, SD ≈ 0.45 in logit, a factor ≈ 1.6 in odds: the MLP error alone is that large (Z pass 3: logit RMSE against the exact committor 0.70). 0.04 was unreachable and the thin-slab values (27 frames) were noise |
| prospective SD(Z_q) | the previous model on the newest data vs the refit | ≤ (1 + `zq_tolerance` 0.2) × the refit's | the old model must predict new data as well as the refit does |
| re-check | the pass's own re-check of 3.2, no unverified interface | all pass | the set must hold on its own paths |
| OOD | share of the newest pass's frames outside the new model's training region (any CV outside its training range or Mahalanobis distance above the threshold) | ≤ `stop.ood` 0.01 (the earlier clause "may not rise by more than 1.5×" was dropped 2026-12-16: 0.0021 → 0.0043 failed it though far below the limit) | frames outside the training region mean λ is an extrapolation |
| (plan method only) interfaces unchanged | within `interface_tol` | | dp2 places afresh every pass; the re-check stands in |

The test is applied only from pass 2; at pass k = `max_passes` the loop ends and freezes whatever the criteria say.

## 4. What only warns

None of these fails a pass. They appear as `REPORTED ONLY` in the `CHECK SUMMARY` or as `WARNING` lines (with a meaning line
under each in the `warnings of this pass` block), and are summarised in the health table of the pass.

| item | meaning | notes |
|---|---|---|
| `skip_up` / `skip_dn`, `skip2_up` / `skip2_dn` | share of crossings that jump over the next one (two) interfaces | efficiency loss. dp2 charges skips softly: at a trap's top the exit jumps over every interface the time rule allows, so the time rule wins (`skip_charged`) |
| `gap_low`, `gap`, `gap_a`, `gap_b`, `dist_a`, `dist_b` | gap between interfaces / of the end pairs to the states against the typical step δ of λ | a stand-in for the skip rate where it is unmeasured; in dp2 reported only |
| `single_step_turns` | share of turns one frame after a crossing | high = interfaces too close for the step |
| `bandwidth` | the 90% span of paths in ensembles | above 10 infretis can no longer use the exact permanent (infinite swap); no placement rule (user's choice) |
| `region_frames` and the per-ensemble shooting-region table | few frames strictly inside (L, R) | few distinct shooting points; max/median across ensembles is printed |
| `WARNING: fewer than n accepted paths in ensembles …` | estimates of those ensembles are noisy | extend the run or accept the noise |
| `WARNING: max_cycles / hard path stop reached` | the pass hit its cycle cap | |
| `WARNING: placed set still fails …` | the set does not satisfy the spacing rules on the stored paths | used anyway; the re-check shows whether it matters |
| `WARNING: figure failed`, `shooting-region frames failed` | reporting could not be computed | no effect on the loop |
| `WARNING: move durations: long moves not read` | unfinished long moves could not be read | the duration check only sees accepted paths |
| `measured: mmm…` in the placement line | which windows rest on data rather than on the model | `.` windows use the martingale value |
| `below the floor`, `below p_min`, `skip_charged`, `empty_accepted` in the placement line | where the program could not meet a soft rule | `below_min` and `empty_accepted` are the two places where a hard-ish rule yielded |

## 5. Passes, cycles and memory

- Cycles per pass = `cycles_per_ensemble` (200) × the number of ensembles; `cycles_factor` is 1 (set back 2026-12-16: Z pass 2 with
  3600 cycles and pass 3 with 8000 both had a mean |log(measured fw / predicted fw)| of 0.37–0.38, so the prediction error is a model
  bias, not sampling noise: the new λ is predicted from data taken under the old one).
- Teacher: histories on by default (`history_delta_t` [0, 1], `r(t-d),y(t-d)`, shift `r(t0)`); 3 seed trials of `seed_iters` 1000
  iterations, scored by the minimum over their checkpoints of `max_z_zq_stopped` (max |Z/SE| of Z_q, a consistency statistic, not an
  error against the truth); the best seed's committor is the `seed_r` of a continued fit for the remaining iterations.
- Frame budget (`[pool] max_frames`, `[teacher] max_frames`, Z 4M, G5 3M): the thinning keeps **the staple passes first** and fills the rest with pass 0's infinit iterations (`staple_first`, default on; `pool.thin_tiers`, `pool.Pool.select`, `teacher.select_frames`). Before 2026-12-16 the thinning was uniform over all passes: a G5 staple pass (0.2M frames) next to 11M frames of pass 0 survived at about 27%. Within a tier the B-reaching stratum still gets at most half the tier's budget and every stratum keeps at least 2%; kept pieces carry their inverse inclusion probability as before.
- Memory: `common.mem()` logs RSS (anon / file / shm) and the peak at the stage boundaries and trims after each stage. G5 pass
  peak 10 GB with trimming (cap 14 GB); the earlier out-of-memory kills were untrimmed retained memory after the teacher.
- Pass 0: `max_iter` default 40 infinit iterations (`pass0.max_iter`).

## 6. Config keys

Defaults in `loop/inputs.py` (the input table printed at the start of a loop shows each value and where it came from).

| group | keys |
|---|---|
| program | `method="dp2"`, `target_p` 0.3, `dp2_grid_q` 100, `dp2_grid_frames` 60, `dp2_grid_a` 4, `dp2_w_fw` 10, `dp2_w_bw` 3, `dp2_w_min` 1000, `dp2_w_skip` 3 |
| floors | `p_floor` 0.25, `p_floor_bw` 0.25, `p_floor_first` 0.25, `p_floor_last` 0.25, `place_p_min` 0.15, `p_min` 0.1 (re-check) |
| measured vs model | `dp2_min_events` 100, `skip_min_series` 50; pass 1 (WHAM): `wham_min_events` 20, `wham_min_series` 15, `wham_p_floor_first` 0.15 |
| passages | `passage_first="all"`, `passage_weights = "wham"` (pass 1) / mc, `pass0_combo_iters` 0, `rpe_min_ess` 20 |
| re-check | `p_check="upper"`, `p_check_q` 0.95, `p_check_boot` 400, `p_floor_min_paths` 20, `max_empty` (Z 0.2), `empty_region_first=false`, `duration_check_factor` 2 |
| duration | `duration_budget` (Z 4000 frames, G5 500 frames = 50 ps), `duration_rel` (Z 25), `duration_min_len`, `duration_q` 0.9, `duration_km`, `duration_pass0`, `duration_history`, `duration_max_empty` 0.15 |
| stop | `stop.max_passes` 7, `stop.stability` 0.2, `stop.stability_min_n` 100, `stop.ood` 0.01, `stop.zq_tolerance` 0.2, `stop.max_md_steps` |
| freeze | `production.verify_rounds` 3, `production.verify_cycles`, `production.verify_prefix = "dp2_"` |

## 7. Evidence behind the choices (2026-12-12 … 12-16)

- **Why one DP with one rule per concern** (G5, 2026-12-12): the older dp's verification rounds all failed; offline replays of
  dp2 beat it on every pass.
- **Duration under-prediction** (Z, 2026-12-16): staple paths end at their own narrow windows, so exit times from wider windows are
  right-censored. Kaplan–Meier + pass-0 durations bring predicted/measured q90 to 0.8–1.1 in trap windows (run 4 pass 2:
  1966/2161 predicted vs 1777/1987 measured; 3–20× low before).
- **Pass-1 "no feasible set"** (Z, 6 iterations): the hard first-pair floor on measured p0 (0.236 < 0.25), not the durations.
  WHAM p0 0.253, extra grid nodes near A, `wham_p_floor_first` 0.15. Replay vs brute force: |error| 0.07 on measured windows.
- **WHAM weights for durations** (G5): gave a degenerate 7-interface set with gaps > 1.2 because the joint weights hide rare traps;
  durations therefore stay unweighted.
- **Z pass 3** (8000 cycles, 20 interfaces): one hard failure, `p_fw_low` in window 7, 0.036 measured against 0.26 predicted
  (95% upper bound 0.080: real); durations fine (largest q90 1335 against the limit 2950); stability 0.265, OOD 0.0043.
- **Known limits:** windows 1–3 and 8–9 of Z pass 1 stay unmeasured (ESS 10–30); the B-side turn labels are unverified (the A-side
  fix is in the checkouts of both loops, not in the site-packages copies or the trypsin run); the seed-selection metric `zqs_z`
  does not necessarily track the error against the true committor (toy test: lower `zqs_z`, slightly higher RMS); the stability limit
  0.2 is a judgement, the seed-to-seed spread of a full-length fit has not been measured.

## 8. Code map

| what | where |
|---|---|
| program, tables, `place_dp2`, `check2` | `loop/dp2.py` |
| exit history, KM quantile, WHAM weights of the combo, long moves | `loop/interfaces.py` (`build_exit_data`, `km_quantile`, `pass0_combo`, `wham_path_weights`), `passes._exit_history` |
| re-check, freeze, stop test | `loop/passes.py` (`_dp2_recheck`, `_duration_check`, `_frame_spacing`, `_p_floor`, `freeze`, `stop_test`) |
| local p of a run (iSTAR with the A-side relabelling), bootstrap bounds | `loop/rates.py` |
| plain-language failure / warning / stop report | `loop/explain.py` |
| teacher, student, memory | `loop/teacher.py`, `loop/student.py`, `common.py` |
| duration units (ps → frames) | `loop/controller.py` (`duration_units`, `frame_ps`) |
| configs | `configs/loop_oah_g5.toml`, `configs/loop_z_dp2.toml` (comments with dates) |

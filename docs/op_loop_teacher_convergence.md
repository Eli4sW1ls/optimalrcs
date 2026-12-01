# Teacher convergence on the Z pool (2026-11-30 / 12-01)

Experiment: `loop/experiments/teacher_convergence.py` on `loop_z_dp` (the pool's exact committor is known). One continuous
NPNEq fit of 24 000 iterations, labels scored against the exact committor every 1000 iterations (RMS and logit RMSE,
path-weighted; logit over 1e-4 < q_exact < 1 - 1e-4). Single seed. The pool has 43M frames; the teacher fits the
3.86M frames of its cap (`[teacher] max_frames` 4M), whole pieces dropped at random.

Inputs: d2 = (y, x); d4 = + (u, v); d8 = d4 + the pool CVs 5 and 20 frames back within the piece.
Start: cold = linear ramp in the state CV (pass 1); warm = the previous teacher's labels.
Files: `<loop_z_dp>/experiments/teacher_convergence{,_d4warm,_d8,_1M}.{json,png}`.

## Result (labels returned = state of min stopped-Z_q)

| run | inputs | frames | RMS | logit RMSE |
|---|---|---|---|---|
| d2 cold | 2 | 3.86M | 0.057 | 0.43 |
| d2 warm | 2 | 3.86M | 0.083 | 0.62 |
| d4 cold | 4 | 3.86M | 0.055 | 0.57 |
| d4 warm | 4 | 3.86M | 0.066 | 0.62 |
| **d8 cold** | 8 | 3.86M | **0.025** | **0.32** |
| d8 warm | 8 | 3.86M | 0.109 | 0.70 |
| d4 cold, cap 1M | 4 | 0.95M | 0.171 | 1.98 |
| d4 warm, cap 1M | 4 | 0.95M | 0.234 | 2.93 |

## Figures

Panels: RMS(q - q_exact) against iterations; logit RMSE against iterations per input; the library's stopping metric
(max z of the stopped Z_q) against iterations per input. Dashed = cold start, solid = warm start.

d2 cold, d2 warm, d4 cold (3.86M frames):

![d2 and d4 cold, d2 warm](../examples/figures_by_potential/_shared/param_lambda/op_loop/loop_z_dp/experiments/teacher_convergence.png)

d4 warm:

![d4 warm](../examples/figures_by_potential/_shared/param_lambda/op_loop/loop_z_dp/experiments/teacher_convergence_d4warm.png)

d8 (histories, lags 5 and 20), cold and warm:

![d8 cold and warm](../examples/figures_by_potential/_shared/param_lambda/op_loop/loop_z_dp/experiments/teacher_convergence_d8.png)

d4 with the frame cap at 1M, cold and warm:

![d4, 1M frames](../examples/figures_by_potential/_shared/param_lambda/op_loop/loop_z_dp/experiments/teacher_convergence_1M.png)

## What the curves show

1. **Cold converges in the RMS within ~1000-2000 iterations and then stays flat.** d2 and d4 cold drop from 0.17 to
   ~0.053 by iteration 1000-1500 and sit there for the rest of the 24 000. The 500 iterations per input of the
   loop's budget (`iters_per_cv`) is therefore enough for the RMS; 12 000 iterations per input (d2) bring nothing.
2. **Warm start gets worse with iterations.** d2/d4/d8 warm start at RMS 0.06 (the previous labels) and climb to
   0.083 / 0.066 / 0.109; the NPNEq fixed point is not the exact committor, and starting from labels does not
   move it closer. The logit error of warm is sometimes lower early on (d2 warm 0.42 at iteration 0) but it
   drifts up. This is why the loops fit from the ramp (`warm_start = false`).
3. **Histories help, and only from a cold start.** d8 cold falls to 0.04 within 1000 iterations and keeps improving
   to 0.022 around 11 000 (1400 per input), then creeps up to 0.025: half the RMS of d2/d4. The logit error is
   0.2-0.6, noisy (the logit RMSE weights the tails). d8 warm is the worst full-data run.
4. **The library's stopping metric does not see this.** max z of the stopped Z_q ends at ~1.2-1.25 for d8 cold and
   ~1.17 for d8 warm although their RMS differs by a factor of four. It is a fixed-point diagnostic, not a
   measure of the distance to the committor, so it cannot choose between runs or inputs.
5. **The frame cap matters a lot.** With 0.95M frames the RMS is 0.17 (cold) / 0.23 (warm), 3-4x worse than with
   3.86M, and the logit error rises with iterations (1.4 -> 2.5): too few paths cover the rare regions and more
   iterations fit that coverage more tightly (cold has its best RMS, 0.095, at iteration 1000). Do not lower
   `max_frames`; whether raising it above 4M helps is untested.

## Caveats

- One seed, one system. The ordering is larger than the snapshot noise, small differences are not.
- Z is a 2D system whose state CV is nearly a function of the inputs; the history gain on a system with hidden slow
  modes (wq22, MD) is the open question, not answered here.
- The d8 runs use lags 5 and 20 frames; other lags and the effect on the student are untested. The student sees
  only the CVs at t, so the gain exists only if the better labels survive the 2D fit.

## Using it

`[teacher] history_lags = [5, 20]` (off by default, `loop/teacher.py`): the teacher's CVs (`[screen] cvs` or all
pool CVs) lagged within each piece become extra inputs; the iteration budget `iters_per_cv` counts them. Use with
`warm_start = false`. Pass `--sets cfg` to the experiment to run the loop's own inputs, `--lags` for other lags.

# Wolfe-Quapp 22D OP loop with CV screening off (superseded, 2026-11-30)

This directory was called `archive_2026-11-30`. It holds one run, `loop_wq22_noscreen`: the 22D Wolfe-Quapp loop of `configs/loop_wq22.toml` as of 2026-11-30. It was moved aside when `../loop_wq22` was restarted with the later protocol.

The full directory was deleted on 2026-12-02 and restored the same day from git (commit `a6765b47`). Only the tracked small files survive: configs, `fit.json`/`manifest.json`, `freeze.json`, `state.json`, `rates.json`, logs and PNGs. The models, pool `*.npz`, `archive.h5` and `load/` path data are gone, so the loop cannot be resumed, refitted or re-analysed.

## Setup

- **System:** `wq22_br`, the Wolfe-Quapp plane plus 20 uncoupled harmonic dimensions. The fits used all 22 positions.
- **Screening off:** `[screen] enabled = false`. On 2026-11-30 the energy screen first kept x4.. and dropped x0 and x1, then dropped every CV. The config comment in `loop_wq22.toml` records this.
- **Teacher:** `warm_start = false`, so every pass fits cold from the linear ramp.
- **Placement and gates:** otherwise the `loop_wq2` protocol of that date.

## Result

- **Passes:** 10 passes, with 22 CVs in every fit, and 4.7e5 MD steps in the loop (`state.json`).
- **Frozen interfaces (λ):** 0, 0.157, 0.269, 0.359, 0.459, 0.574, 0.718, 0.897, 0.946, 0.972, 0.986, 1 (12 interfaces). Three verification rounds were run.
- **Production:** 20,000 cycles gave a rate of 8.48e-5 ± 46 %, against 6.116e-5 from MD (1.4× high, within 1σ). See `production/rates.json`, `figures/production_*.png`.
- **Experiments:** `experiments/student_variants.json` compares student settings on the final pool against the exact committor, and `experiments/teacher_convergence_wq22.*` shows teacher convergence on the 22 inputs.

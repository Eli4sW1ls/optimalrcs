# Wolfe-Quapp OP loops: strict and loosened interface gates (superseded, 2026-11-27/28)

This directory was called `archive_2026-11-28`. Its runs were superseded by the current `../loop_wq2`, which uses `place_margin = 1.2` and a loosened skip and gap gate.

The full directory was deleted on 2026-12-02 and restored the same day from git (commit `e6d7e0b`). Only the tracked small files survive: configs, `fit.json`/`manifest.json`, `freeze.json`, `state.json`, `rates.json`, logs and PNGs. The models (`lambda_*.npz`), pool `*.npz`, `archive.h5` and `load/` path data are gone, so these loops cannot be resumed, refitted or re-analysed.

## The system

The Wolfe-Quapp model of Breebaart et al. 2025 is simulated as an overdamped Euler-Maruyama chain. A and B are circles of r = 0.25.

The references are in `../../../../2d_wolfe_quapp/exact/`:
- **MD rate:** 6.116e-5 per time unit.
- **Channel split:** 74.8 % of transitions go x1-first.

## Runs

| dir | config at the time | what it tested | frozen interfaces (λ) | production rate (exact 6.12e-5) |
|---|---|---|---|---|
| `loop_wq2` | `loop_wq2.toml`: 2D, `plan` placement with the strict Z gate | strict gate in 2D | 0, 0.308, 0.883, 0.983, 1 (one window spans q ≈ 0.002–0.99) | 1.11e-5 ± 70 %, about 6× low |
| `loop_wq22` | `loop_wq22.toml`: 22D simulation and fit | strict gate in 22D | 0, 0.34, 0.794, 0.909, 0.985, 1 | 2.0e-4 ± 84 %, about 3× high |
| `loop_wq22_fit2` | `loop_wq22_fit2.toml`: 22D simulation, fit on x0 and x1 | fit on the 2 relevant CVs | 0, 0.378, 0.693, 0.985, 1 | no production |
| `loop_wq2_loose` | `loop_wq2_loose.toml`: eps 0.05, skip_eps 0.05, skip2_eps 0.01, max_empty 0.05, c 0.5, n_a 1.5, n_sh 1 | first loosened gate | 7 interfaces, 0.268–0.993 | no production |
| `loop_wq2_margin1.0` | `loop_wq2.toml` with `dp` placement and `place_margin = 1.0` | placement right at the gate limits | 14 interfaces, 0.238–0.999 | none: own-path and verification checks failed |

The `.out`/`.err` files next to the directories are the loop logs. `*_prod.*` are the production logs, and `loop_wq22.try1.*` is a first attempt that crashed with "Too many workers defined!".

## Findings

- **Strict gate:** with skip 0.05/0.01, c 0.6, `place_margin` ≥ 1.25, n_a ≥ 1.5 and n_sh ≥ 2, the coarse dynamics (RMS step 0.2) leave one giant window. Production is then biased by several times, even though the final λ is good (RMS dq ≈ 0.02–0.03 against the exact committor, `analysis/metrics.json`).
- **Margin 1.0:** placement exactly at the gate limits gives a dense set that fails its own-path re-check and the verification rounds.
- **Margin 1.2:** the current `../loop_wq2` sits between the two, passes its freeze, and matches the MD rate (6.02e-5 ± 11 % at 100k cycles). Its channel split is wrong, though: about 0.51 against 0.75.

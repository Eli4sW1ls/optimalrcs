# Seed-λ StapleTIS, trypsin–benzamidine (first draft, 2026-12-04)

Pass 0 of the loop and the control run of [trypsin_strategy.md](../../../../docs/trypsin_strategy.md), phase 1:
StapleTIS with the infinit λ (pocket-Cα – ligand COM distance, Å), the extended OP_npneq CV pool recorded, fixed
interfaces. Same engine, λ and states as `new2026/infinit` (λ_A = 1.0, λ_B = 15.0), so infinit's paths seed it.

| file | what |
|---|---|
| `infretis.toml` | the run (23 interfaces, `mode = "staple"`, sh moves, 8 workers, `keep_maxop_trajs = false`) |
| `OP_npneq.py` | the order parameter with the extended pool (123 columns; copy of `DATA/APPTIS/simulations/trypsin_benz/OP_npneq.py`) |
| `make_seeds.py` | one valid staple path per ensemble, cut from infinit's stored paths (port of `param_lambda/loop/seed.py`) |
| `AIRE.md` | how to run this on Aire (Leeds HPC): build, transfer, env, node layout, test, chained job |
| `check_interfaces.py` | crossing probability, gap and path-length check of an interface set on the infinit paths |
| `check_cv_signal.py` | per window: how well the recorded CVs predict R-before-L after a crossing of M (AUC, path-grouped CV) |
| `check_plocs.py` | local crossing probabilities p+ / p- of every staple window on the infinit paths, at 0.1 and 0.2 ps |

## Interfaces

Checked on the 5111 unique infinit paths (λ column of `load/*/order.txt`, 2026-12-04):

* **RMS λ step per frame = 0.135 Å** (0.1 ps, flat from 1 to 15 Å). The staple gap gate wants ≥ 1.5–2 steps
  between interfaces, i.e. ≥ 0.2–0.27 Å.
* **infinit's set fails it**: all 26 gaps up to 3.24 Å are 0.3–1.0 steps (0.04–0.12 Å), and full A-paths in
  its upper ensembles cross 20–29 interfaces. Its top gap 4.06 → 15 has P = 0.13 and 18k-frame paths.
* **Draft set**: 0.25–0.3 Å spacing up to 3.35 (1.85–2.2 steps, P = 0.40–0.87), then 3.7, 4.06, 4.5, 4.9, 5.3, 5.7
  through the intermediate (P 5.3 → 5.7 = 0.50 is the bottleneck), then 6.2, 6.8, 7.5, 8.3, 9.3, 10.5, 12, 15.

| a → b | 1.0→1.25 | 1.85→2.15 | 2.75→3.05 | 3.05→3.35 | 4.9→5.3 | 5.3→5.7 | 5.7→6.2 | 6.2→6.8 | 6.8→7.5 | 7.5→8.3 | ≥ 8.3 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| P(b \| a) | 0.87 | 0.59 | 0.40 | 0.46 | 0.70 | 0.50 | 0.79 | 0.73 | 0.88 | 0.86 | 1.0 |
| paths reaching a | 4595 | 2078 | 384 | 155 | 40 | 28 | 14 | 11 | 8 | 7 | 6 |

* **Why levels where P ≈ 1 (≥ 7.5 Å)**: the staple windows stay short. The 6 reactive paths fall back by 2–6 Å
  after first reaching 8–12 Å (6029: back to 5.95 after reaching 12), so a window 6.8 → 15 would hold
  nanosecond staples. Same reason for 4.5 inside the 4–5 Å intermediate (P = 0.98 alone).
* **Statistics above 5.7 Å are thin** (≤ 14 paths, about 6 independent reactive ones), and λ_B stays at 15: the
  re-entry above means moving B to 10 Å is not supported yet.
* **Local crossing probabilities** (`check_plocs.py`, crossings after the path reached its highest possible
  ensemble interface): p+ = 0.23–0.75, p- = 0.27–0.95, all windows between p = 0.25 and 0.75 except
  [4.06, 4.5, 4.9] (p+ = 0.23; add 4.7 if it stays there) and the first window (p- = 0.95, next to A). At 0.2 ps
  resolution (every 2nd frame) they change by <= 0.03 except the first and the last window, so subcycles = 50 is
  fine-grained enough; above 5.7 Å they rest on 6–14 paths.
* Recheck after the first few hundred cycles with the run's own paths (P per window, gap, staple lengths, turns).

## CV pool (OP_npneq.py, extended 2026-12-04)

The first 84 columns are unchanged (bit-identical to infinit's OP on the 5662 xtc). Appended after the atom
coordinates (`EXTRA_NAMES`), chosen from `check_cv_signal.py` (the recorded pool predicts the local window outcome
with AUC 0.65–0.92 near A but only 0.63–0.80 at 3.3–6.8 Å, where the channel choice happens) and from where the
reactive paths leave the S1 mouth (Gln192, Gly216–Cys220):

| columns | what |
|---|---|
| `w_gate_loop`, `w_gate_cat`, `d_gate_loop`, `d_gate_cat` | waters within 5 Å of, and ligand distance to, the two exit gates: loop side (CA 217, 220, 146, 151: paths 5662, 6181) and catalytic side (CA 57, 99, 214, 215: 6029, 4895, 4894, turned-back 4857, 4736) |
| `d_amN_S190`, `d_amN_G219` | the other two S1 H-bonds of the amidine (Ser190 OG, Gly219 O) |
| `d_57 … d_220` | closest ligand – residue distance (side chain; backbone for Gly216/219) for 57, 99, 192, 195, 214–217, 219, 220 |
| `n_contacts` | protein heavy atoms within 4.5 Å of the ligand (burial; 34 bound, 0 out) |
| `cos/sin_<res>_chi<k>` | χ angles of Ser190, Gln192 (χ1, χ2), Ser195, Trp215 (χ1, χ2), His57 (χ1, χ2), Leu99 |
| `v_lambda`, `v_x`, `v_y`, `v_z` | dλ/dt and the ligand COM velocity relative to the protein core in the pocket frame (Å/ps) |

**Velocity sign**: the columns hold the velocities as stored in the trr (infretis hands the order parameter the raw
file velocities, also on backward segments), so the OP is not velocity dependent and is never recomputed. Velocity
along the path's time = value × the `vel` column of traj.txt (checked on path 6181: correlation with the
finite-difference dλ/dt +0.50 / +0.78 on the backward / forward segment with the flag, −0.50 without on the
backward one). Mirrored (time-reversed) pieces: negate them (`--odd-columns`). xtc input gives NaN.

Cost: 1.6–1.75 ms per frame on the workstation (was 1.2 ms).

## Seeds

```
cd /home/simulations/trypsin_ben/new2026/seed_staple    # next to infinit/, gromacs_input/
/home/software/venvs/rctis/bin/python make_seeds.py --src ../infinit --max-len 3000 --dry      # report only
/home/software/venvs/rctis/bin/python make_seeds.py --src ../infinit --max-len 3000 --compact  # load/0..22
```

* **Cutting**: per ensemble, a window segment that crosses M, extended both ways until infretis' turn rule fires
  or A / B is reached, then validated with infretis' own `StaplePath` (`check_turns`, `get_pptype`,
  `get_sh_region`) and the [0*]/[1*] rules of `load_paths`. [0-] gets a stored [0-] path. Source paths are found
  automatically (infinit's active ones first, up to 500 window crossings per path).
* **`--max-len 3000`**: every seed a short cut-out (2026-12-04: all 23 found, 4–977 frames, 2.5k frames in total).
  Without it some ensembles fall back to whole paths of 6–37k frames.
* **`--compact`**: each seed's frames copied into its own `accepted/seed_<e>.trr` in path order, velocities as stored
  (traj.txt `vel` flags kept), `.g96` frames copied as files. 2.7 GB in total, portable (HPC). Checked: infretis'
  `read_trr_frame` reads x, v and box identical to the originals within float32 rounding (5e-7 nm). Without it the
  seeds hard-link whole infinit trr files (103 GB for the first 15 seeds of the whole-path set).
* **Order rows** are recomputed from the seeds' own files with this run's OP (123 columns), checking λ against
  infinit's value to 1e-3 Å (`--keep-order` copies infinit's 84 columns instead). No energy.txt (optional in
  infretis). Takes about 1 min.
* A tested set exists on the workstation: `new2026/seed_staple_test/load` (made with the command above).

## Start (workstation)

```
cd /home/simulations/trypsin_ben/new2026/seed_staple
source /usr/local/gromacs/bin/GMXRC
source /home/software/venvs/rctis/bin/activate
export OPENBLAS_NUM_THREADS=1      # never OMP_NUM_THREADS next to gmx
screen -S staple
infretisrun -i infretis.toml 2>&1 | tee run.out
```

## Disk

A trr frame is 0.76 MB (x and v at every 0.1 ps frame). 1 ns of path = 7.6 GB. With `keep_maxop_trajs = false`
and `delete_old = true` only the 23 active paths keep files. `maxlength = 200000` (20 ns) caps one path at 150 GB:
keep ≥ 300 GB free, or lower it. To keep reactive staples for later analysis, use `../watch_reactive.sh` on this
directory with a lower `MINFREE_GB`.

## v2 interfaces (2026-12-09): `infretis_v2.toml`

The first Aire run (23 levels, 0.25–0.3 Å steps in the pocket) showed local p+ of 0.04, 0.08, 0.01, 0.02, 0.00, 0.01, 0.04
in the windows around 1.25–3.05 Å (path types LMR/(LMR+LML) in `infretis_data.txt`), so P(λ) dropped about 10³ per window and
the pcross/rate errors (rel. 0.13 on the rate, 1.1 on P(1.55..2.15)) were dominated by the first ensembles. The earlier
check on the infinit paths (p+ 0.4–0.75) was biased by the conditioning on the infinit ensembles. The pocket is steep,
about 15–18 kT/Å in ln P(λ), so p+ ≈ 1/(exp(g s) + 1) needs s ≈ 0.1 Å for p ≈ 0.15–0.25. The RMS step per frame in the pocket
is 0.2 Å (1–2.5 Å; 0.14 Å above 3.4 Å), not 0.135, so these windows are narrower than 1 RMS step: NSG rejections are accepted.
39 levels: 1.0 to 3.3 in 0.1 Å steps, then 3.5, 3.75 and the old levels from 4.06 on (local p 0.2–0.4 there).
Seeds: `make_seeds.py --src ../infinit --toml infretis.toml --max-len 3000 --compact` finds a valid seed for all 39 ensembles.

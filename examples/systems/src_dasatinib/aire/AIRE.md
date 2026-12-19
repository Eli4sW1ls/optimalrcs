# c-Src/dasatinib on Aire

Set up 2026-12-08, modelled on `../../trypsin/seed_staple/AIRE.md` (same access, conda env, GROMACS module and node layout). Every run uses **one λ**, the global λ of the README ("One λ for the whole unbinding", `lam = "global"`). The per-basin infinit runs and the final StapleTIS run therefore share one axis.

Model: the OPLS-AA/L + TIP4P build (`../opls/`, README "OPLS-AA/L + TIP4P build"). The scripts also take the AMBER build (`runs/equil1`).

| stage | here | status |
|---|---|---|
| 0. bound basin, 100 ns | `../opls/equil_opls.sbatch` | ready to run |
| 1. per-basin infinit runs: b1 = bound → level 1, then b2, b3, … | `prep_infinit.sh` + `infinit.sbatch` | ready after stage 0 |
| 2. one StapleTIS run, state 1 → committed unbound (λ ≥ 5) | `staple.sbatch` + `infretis_aire.toml` | after stage 1: seeds from the infinit paths |

## Why separate infinit runs, and how many

infinit runs full TIS paths: every path ends in A (λ < λ_A) or B (λ > λ_B). A path that enters a metastable basin between them stays there for its lifetime:

| state | lifetime (Tiwary) |
|---|---|
| 2 | 1.2 s |
| 3 | 4.4 ms |
| 4 | 71 µs |
| 5 | 99 µs |

All four are ≥ 10⁴ times a barrier crossing, so one infinit run can span **no** metastable basin.
- The skips in Table S2 (1 → 3/4/5) do not change this. A skip avoids one basin and lands in another long-lived one.
- Every exit passes through state 5.
- A short `maxlength` does not help either. It rejects exactly the paths that make progress, so infinit stalls, and with `allowmaxlength` it would bias P_cross.

What the skips do change is the **definition of B**. Each run's B is "the next level or anything beyond", so a jump to 3, 4 or 5 also ends the path as B. The number of runs is therefore the number of basins **actually visited**, at most five. A basin that turns out not to be metastable in this force field merges with its neighbour: the run before it simply gets a larger λ_B.

The whole process in one run comes afterwards, in **StapleTIS**: staples end at turns, not at A or B. The interfaces inside the basins (λ moves there, slope ε) keep every staple short.

## Stage 0: the 100 ns bound basin

See README "OPLS-AA/L + TIP4P build". It produces `cvs_prod.txt`, which `prep_infinit.sh … auto` uses for λ_A, and `prod.cpt`, the start frame of b1.

## Stage 1: infinit, basin b1

**What it is:**
- A = λ < λ_A: the bound basin. λ_A = p95 of λ after the first 10 ns (OPLS 500 ns run: −0.32; README "Calibration on the OPLS bound basin"). Inside the basin, so crossings are frequent and the [0−] paths stay short; the rate does not depend on where λ_A sits in the basin.
- B = λ > 0.80: the salt bridge is open, or any other pocket event has happened.
- 6 workers, 2 per L40S, 3 cores each. Frames every 0.2 ps, path cap 10 ns. md-vv, so no GPU update.
- infinit places the interfaces itself (pL = 0.3) over `steps_per_iter` = 60, 150, 300, 600 infretis steps.
- Disk: x+v trr of 69k particles is about 8 GB per ns of path. Run on `$SCRATCH`.

### 1. Build (laptop or WS, after stage 0 has been copied back)

```
rsync -a aire:$SCR/src_opls_eq/ runs/opls_build/            # prod.cpt, prod.tpr, cvs_prod.txt, ...
aire/prep_infinit.sh runs/opls_build runs/src_infinit b1 auto 0.80
cat runs/src_infinit/b1/lam_check.txt                       # lambda_A, crossings per ns, lambda of the start frame
```

Look at `lam_check.txt` before submitting:
- λ_A should be crossed at least a few times per ns (counted at 100 ps frames, so this is a lower bound).
- If it is crossed less, take a lower λ_A, e.g. p90: `aire/prep_infinit.sh … b1 <value> 0.80` in a fresh `b1`.

### 2. Copy, test, submit

```
SCR=$(ssh aire 'echo $SCRATCH')
rsync -a runs/src_infinit/ aire:$SCR/src_infinit/
# env check (interactive, ~5 min): inft, MDAnalysis and the OP
srun --partition=gpu --gres=gpu:1 --cpus-per-task=8 --time=00:30:00 --pty bash
module unload gromacs; module load miniforge/24.7.1 gromacs/2024.4/gcc-13.2.0_cuda-12.6.2 && conda activate infretis
cd $SCRATCH/src_infinit/b1 && which inft && python -c "import MDAnalysis, sys; sys.path.insert(0, '..'); import src_orderp; print('ok')"
exit
ssh aire "cd $SCR/src_infinit && sbatch --export=ALL,RUN=b1 infinit.sbatch"
```

- If `inft` is missing from the `infretis` env, install inftools there: `pip install -e <inftools checkout>`. The laptop uses `DATA/APPTIS/inftools`.
- Each job queues its follow-up (afterany). The follow-up reruns `inft infinit`, which continues the current iteration from `restart.toml`.
- The chain stops on its own: when all of `steps_per_iter` are done, on `touch b1/STOP`, or after a job without a single new cycle (a crash: read `b1/infinit_<jobid>.log`).

Tested on the laptop (8 Dec 2026, OPLS test frames):
- `prep_infinit.sh` builds the run.
- infretis' own set-up accepts it (1 worker, as infinit's first step). Its grompp with md-vv, C-rescale and TIP4P makes the tpr, and the OP returns λ + 146 CVs (25 core + the wide pool).
- A 200-step mdrun of that tpr is clean.
- Not tested: a whole infinit iteration (too slow on the shared laptop GPU).

### 3. Monitor

```
ssh aire "cd $SCR/src_infinit/b1 && tail -3 infretis_init.log && grep -m1 interfaces infretis.toml && tail -2 infretis_data.txt"
```

`infretis_init.log` has the interfaces of each iteration. The highest interface should move up towards 0.80.

### 4. Afterwards: the next basin

1. **Reactive paths of b1:** the stored paths that reach λ > 0.80, labelled by their end frame (λ level and stage CVs). That gives the branching, including the skips:
   ```
   ssh aire "cd $SCR/src_infinit && module load miniforge/24.7.1 && conda activate infretis && python basin_check.py list . b1"
   ```
   - Only rows with `files yes` can be started from. infretis' `delete_old` removes the trajectories of replaced paths (their `order.txt` stays), so **start the checks while b1 is still running or right after**, and pick ends from each level and from each event order that occurs.
2. **Basin check** (`basin_check.py` + `basin_check.sh` + `basin_check.sbatch`, copied into the campaign by `prep_infinit.sh`): unbiased MD **continued from the path's end frame with its own velocities**, using the engine settings of the infinit runs (md-vv, V-rescale, C-rescale).
   ```
   ssh aire
   cd $SCRATCH/src_infinit && module load miniforge/24.7.1 && conda activate infretis
   python basin_check.py start . b1/load/<p> b1_check/p<p>         # per chosen path: hard-links its files, writes start.trr
   sbatch --export=ALL,CHECKS="b1_check/p<p1> b1_check/p<p2> ..." basin_check.sbatch   # up to 6 per job, ~3 h for 10 ns
   cat b1_check/*/summary.txt
   ```
   - seg1: the first `TRR_NS` = 1 ns with x+v every 0.2 ps, the infretis frame stride (~8 GB per check). seg2: up to `TOTAL_NS` = 10 ns, xtc every 1 ps.
   - Verdict from `summary.txt`: stays at the level (λ p5–p95 inside it in the second half): a metastable basin, which gets its own run. Falls back below λ_A(1) or moves on within ns: not a basin. Merge it, i.e. raise λ_B of the run before it.
   - **Seeds:** `b1_check/p<p>/path/` is the source path followed by the check's seg1, stored in infretis' load format. It is one continuous MD trajectory (frame 0 of seg1 is the path's end frame, checked on packaging). It crosses λ_B(1), relaxes into the next basin and turns inside it, which covers the λ range that no infinit run covers: b1 stops at 0.80 and b2's [0−] only reaches down from λ_A(2).
3. **Next run:** `aire/prep_infinit.sh runs/opls_build runs/src_infinit b2 <λ_A> <λ_B> <check>/seg2.gro`, run where the campaign is (on Aire: copy `prep_infinit.sh`, or build on the laptop after `rsync` of the check's `seg2.gro`).
   - Start frame: the end of a basin check that stayed (`seg2.gro` carries velocities).
   - λ_A(2) = p95 of λ in the second half of the checks of that level (in `summary.txt`); λ_B at the edge of the next level.
   - `gromacs_input/` is shared and not rebuilt.
4. Repeat up to the last run, whose λ_B = 5 (committed unbound, `d_clear` ≥ 0.80 nm).
   - Before that run: the commitment test for B. Count rebinding from frames at λ ≈ 5 in 10–50 ns of unbiased MD.

## Stage 2: StapleTIS, the whole process

- `staple.sbatch` is the trypsin job unchanged except for the names: `src-staple`, `$SCRATCH/src_staple`, and `src_orderp.py` as the OP file that `RESTART` copies in.
- It keeps the flash staging, hourly sync back, the `RESTART`/`STOP` control files, automatic retries and the chained follow-up (cancelled by job ID).

Layout (as trypsin):

```
$BASE/gromacs_input/     = src_infinit/gromacs_input
$BASE/staple/            infretis.toml (from infretis_aire.toml), src_orderp.py, load/0..n
$BASE/staple.sbatch, patch_restart.py
```

- **Interfaces:** from λ_A(b1) to 5, with a spacing of about 1.5–2 RMS λ-steps per frame, and interfaces inside every basin.
  - Build them from the union of the infinit interfaces, then check them on the infinit paths as for trypsin (`../../trypsin/seed_staple/check_interfaces.py`, `check_plocs.py`).
- **`load/`:** one staple per ensemble, cut from the infinit paths and the basin-check paths together (`../../trypsin/seed_staple/make_seeds.py`, `--src` repeated):
  ```
  python make_seeds.py --toml infretis.toml --src ../src_infinit/b1 --src ../src_infinit/b2 ... \
      $(for d in ../src_infinit/b*_check/*/path; do echo --src $d; done) --dry
  ```
  - Coverage per λ range: b_i's paths from λ_A(i) up to λ_B(i); the check paths from λ_B(i) through the next basin; b_{i+1}'s [0−] and higher ensembles from inside that basin upward. Every interface of the full run must lie inside one of them; `--dry` reports a missing ensemble by name.
  - The paths need no re-evaluation: they are already on this λ.
- `infretis_aire.toml` holds the settings; its interfaces are placeholders until stage 1 is done.
- Test it as in the trypsin AIRE.md §6, with `steps = 20` in an interactive session.

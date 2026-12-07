# Seed-λ StapleTIS for trypsin–benzamidine on Aire

Adapted (2026-12-04) from the earlier place_run plan, to the hand-checked setup in this directory (README.md).

## What changed from the place_run plan

| | place_run plan | now |
|---|---|---|
| interfaces | loop dp placement (`place_run.py`) | 23 levels checked by hand on the infinit paths (README: gap gate, P, local p±) |
| CV pool | OP_npneq, 84 columns | extended OP_npneq, 123 columns (gates, contacts, χ angles, velocities) |
| OP module | `../OP_npneq.py` (infinit's) | `staple/OP_npneq.py` (own copy; infinit's stays at 84 columns) |
| seeds | hard links to whole infinit trr (~100 GB+) | `make_seeds.py --max-len 3000 --compact`: own trr per seed, 2.7 GB, no hard links |
| `maxlength` | 800000 (80 ns, ~600 GB of trr) | 200000 (20 ns, ~150 GB worst case; staple windows are short) |
| `keep_maxop_trajs` | true (decide later) | false (it filled the WS disk) |
| `wmdrun` | `-update gpu` | **no `-update gpu`**: infretis.mdp uses `integrator = md-vv`, which GROMACS cannot update on the GPU |
| Python deps | + scikit-learn, matplotlib (place_run) | not needed; infretis, inftools, MDAnalysis, numpy, ASE (patched) |

Versions on the WS (checked 2026-12-04): GROMACS 2026.4; infretis installed from `/home/software/infretis`
(branch staple @ 4c8feca per the earlier check); Python 3.12, numpy 1.26.4, MDAnalysis 2.11.0, ASE 3.30.0 + patch.

## 1. Build the run directory on the WS

The tested set already exists: `new2026/seed_staple_test/` holds `infretis.toml`, `OP_npneq.py`,
`make_seeds.py` and `load/0..22` (compact seeds). Use it as is:

```
cd /home/simulations/trypsin_ben/new2026
mv seed_staple_test staple && rm staple/make_seeds.log
du -sh staple/load                      # ~2.7 GB
```

or rebuild it from the repo copy:

```
# laptop
rsync -a examples/systems/trypsin/seed_staple/{infretis.toml,OP_npneq.py,make_seeds.py} \
    root@100.105.195.24:/home/simulations/trypsin_ben/new2026/staple/
# WS
cd /home/simulations/trypsin_ben/new2026/staple
/home/software/venvs/rctis/bin/python make_seeds.py --src ../infinit --max-len 3000 --compact   # ~1 min
```

Layout (the same on Aire): `gromacs_input/` one level above the run; `OP_npneq.py` inside it. The toml has
`input_path = "../gromacs_input"`, `module = "OP_npneq.py"`, and TrypsinCVs finds `../gromacs_input/conf.gro`
relative to the working directory. Nothing to rewrite. Set `steps` in `staple/infretis.toml` (5000 now; e.g. 20000).

## 2. Access and transfer

As before (KB0018284 login host, KB0014674 gateway, control socket in `~/.ssh/config`). Then:

```
ssh aire 'mkdir -p $SCRATCH/trypsin_staple'
cd /home/simulations/trypsin_ben/new2026
rsync -a --info=progress2 --exclude old_layout_20261201 gromacs_input staple aire:<scratch>/trypsin_staple/
```

No hard links any more, so `-H` is not needed for the transfer (keep it in the job's syncs: infretis hard-links
frame files between paths).

## 3. Python env on Aire

As before, without the place_run extras:

```
name: infretis
channels: [conda-forge]
dependencies:
  - python=3.12
  - numpy=1.26.4
  - mdanalysis=2.11.0
  - ase=3.30.0
  - scipy
  - matplotlib      # imported at the top of infretis/classes/repex_staple.py (not declared by infretis)
  - debugpy         # imported at the top of infretis/bin.py on the staple branch (not declared)
  - psutil
  - pip
  - pip:
      - git+https://github.com/Eli4sW1ls/infretis.git@4c8feca
      - git+https://github.com/Eli4sW1ls/inftools.git@ee35014
```

```
module load miniforge/24.7.1
conda env create -f environment.yml && conda activate infretis
SP=$(python -c 'import ase,os;print(os.path.dirname(ase.__file__))')/md
scp ws:/home/software/venvs/rctis/lib/python3.12/site-packages/ase/md/{overdamped_langevin.py,__init__.py} $SP/
python -c "import infretis.bin, infretis.classes.repex_staple, inftools, MDAnalysis; from ase.md import OverdampedLangevin; print('ok')"
cd <scratch>/trypsin_staple/staple && python -c "from OP_npneq import TrypsinCVs; print(len(TrypsinCVs().names))"   # 123
```

Check that the installed infretis is the same code as the WS one (`/home/software/infretis`, `git -C
/home/software/infretis log -1`); if the repos are private, `git archive` on the WS and pip install the tarball.

## 4. GROMACS on Aire

Unchanged: 2026.4 (the WS version), module if available, else the CUDA build into `$HOME` (sm_89 for the L40S).

## 5. Node layout

3 × L40S, 24 cores: 2 workers per GPU, 3 threads each, 6 cores left for the Python side (OP 1.7 ms per frame
plus infretis' trr reading). **Without `-update gpu`** (md-vv):

```
[runner]
workers = 6
wmdrun = [
  "gmx mdrun -ntmpi 1 -ntomp 3 -nb gpu -pme gpu -bonded gpu -gpu_id 0 -pin off",
  "gmx mdrun -ntmpi 1 -ntomp 3 -nb gpu -pme gpu -bonded gpu -gpu_id 0 -pin off",
  "gmx mdrun -ntmpi 1 -ntomp 3 -nb gpu -pme gpu -bonded gpu -gpu_id 1 -pin off",
  "gmx mdrun -ntmpi 1 -ntomp 3 -nb gpu -pme gpu -bonded gpu -gpu_id 1 -pin off",
  "gmx mdrun -ntmpi 1 -ntomp 3 -nb gpu -pme gpu -bonded gpu -gpu_id 2 -pin off",
  "gmx mdrun -ntmpi 1 -ntomp 3 -nb gpu -pme gpu -bonded gpu -gpu_id 2 -pin off",
]
```

The update and constraints then run on the CPU every step, so the CPU threads per worker matter more than with
`-update gpu`; the test compares 3 threads × 6 workers with 4 × 6 (no cores left) and 8 × 3 (1 worker per GPU).
The 50-step segments (subcycles = 50) with a trr frame each are I/O and Python heavy: watch the GPU utilisation.

## 6. Test first (about 1 hour)

`test.toml` = `infretis.toml` with `steps = 20`, interactive GPU session, under `$TMP_SHARED`, same layout. Check:

- `sim.log`: all 23 seeds load (no "invalid"/"BWI" on the initial paths), moves run in every ensemble, paths get
  accepted;
- a new `load/<n>/order.txt` has 124 columns (time + 123) and `v_lambda` (column 120, 0-based from time) is not NaN;
- nvidia-smi: 6 gmx processes over 3 GPUs; ns/day in `worker*/md.log`;
- kill `infretisrun`, then `infretisrun -i restart.toml` continues.

## 7. Production job (flash, chained)

The sbatch script of the earlier plan works unchanged (stage in from `$SCRATCH`, hourly `sync_back`, `timeout`
before the walltime, final `sync_back --delete`, chained follow-up job). Only the paths: `BASE` holds
`gromacs_input/` and `staple/` (no top-level `OP_npneq.py` any more), so the stage-in is

```
rsync -a $BASE/gromacs_input $TMP_SHARED/
rsync -aH --exclude 'worker*' $BASE/staple/ $RUN/
```

## 8. Data management

- `keep_maxop_trajs = false` is set: only the active paths keep trr (23 ensembles; most staples are short, the
  top windows ~1000 frames, 0.8 GB). Everything needed for rates, iSTAR and the committor is in `order.txt`
  (123 CVs incl. ligand and site coordinates).
- Velocity columns (`v_lambda`, `v_x/y/z`) are the trr's stored velocities: multiply by the `vel` column of the
  path's traj.txt for the velocity along the path's time; negate them in mirrored pieces (`--odd-columns`).
- Want full coordinates of some reactive staples (movies, new CVs later)? Before the final sync, write paths that
  reach λ_B to `reactive/<n>_s20.xtc` (as strip.sh did); or run `watch_reactive.sh` on the run directory with a
  small `MINFREE_GB`.
- Analysis copy to the WS: `rsync -a --exclude '*.trr' aire:<scratch>/trypsin_staple/staple/ ...`.
- Scratch has no backup: archive to the WS / Leeds storage when done.

#!/bin/bash
#SBATCH --job-name=src-infinit
#SBATCH --partition=gpu
#SBATCH --gres=gpu:3
#SBATCH --cpus-per-task=24
#SBATCH --mem=120G
#SBATCH --time=48:00:00
#SBATCH --output=%x_%j.out
# One per-basin infinit run of c-Src/dasatinib on Aire (aire/AIRE.md). Run from the campaign dir:
#     sbatch --export=ALL,RUN=b1 infinit.sbatch
# Chained: each job queues its follow-up at once (afterany). infinit is restart-safe: a new job reruns
# `inft infinit`, which continues the current iteration from restart.toml (only the MD segments that were running
# when the job ended are lost). The follow-up is cancelled when infinit has done all steps_per_iter, on STOP, or
# when a job ends without progress (no new cycle in restart.toml: a crash, not the walltime).
#   touch $BASE/$RUN/STOP   ->  infretis is stopped within a minute; no follow-up
set -u
WALL=$((48*3600)); RESERVE=$((15*60))
BASE=${BASE:-$SLURM_SUBMIT_DIR}; RUN=${RUN:?set RUN=<basin dir>}
GMX_MODULE=gromacs/2024.4/gcc-13.2.0_cuda-12.6.2   # the CUDA build (a plain gromacs module may be preloaded)
cd $BASE/$RUN || exit 1
[ -f STOP ] && { echo "STOP present in $BASE/$RUN: not running"; exit 0; }

module unload gromacs 2>/dev/null
module load miniforge/24.7.1 $GMX_MODULE
conda activate infretis                      # infretis + inftools (inft) + MDAnalysis
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # not OMP_NUM_THREADS (interferes with gmx)
if ! command -v gmx >/dev/null && command -v gmx_mpi >/dev/null; then   # gmx_mpi-only module: drop -ntmpi
  mkdir -p $BASE/bin
  cat > $BASE/bin/gmx <<'SH'
#!/bin/bash
args=(); skip=0
for a in "$@"; do
  if [ $skip = 1 ]; then skip=0; continue; fi
  if [ "$a" = -ntmpi ]; then skip=1; continue; fi
  args+=("$a")
done
exec gmx_mpi "${args[@]}"
SH
  chmod +x $BASE/bin/gmx; export PATH=$BASE/bin:$PATH
fi
gmx --version | grep -E "GROMACS version|GPU support"

tq() {   # tq <file> <python expression on the parsed toml t>
  python - "$1" "$2" <<'PY' 2>/dev/null || echo -1
import sys
try:
    import tomllib
except ImportError:
    import tomli as tomllib
t = tomllib.load(open(sys.argv[1], 'rb'))
print(eval(sys.argv[2]))
PY
}
cstep()  { tq infretis.toml "t['infinit']['cstep']"; }
nsteps() { tq infretis.toml "len(t['infinit']['steps_per_iter'])"; }
cycle()  { [ -f restart.toml ] && tq restart.toml "t['current']['cstep']" || echo -1; }
[ "$(cstep)" -ge "$(nsteps)" ] && { echo "infinit finished (cstep $(cstep))"; exit 0; }

NEXT=$(sbatch --parsable --export=ALL,BASE=$BASE,RUN=$RUN --dependency=afterany:$SLURM_JOB_ID $BASE/infinit.sbatch)
c0="$(cstep)/$(cycle)"
echo "$(date) $RUN: infinit step $(cstep) of $(nsteps), cycle $(cycle); follow-up $NEXT"

timeout --signal=TERM $((WALL - RESERVE - 300)) inft infinit -toml infretis.toml >> infinit_${SLURM_JOB_ID}.log 2>&1 &
RUN_PID=$!
while kill -0 $RUN_PID 2>/dev/null; do
  sleep 60
  [ -f STOP ] && { kill -TERM $RUN_PID; pkill -TERM -P $RUN_PID; break; }
done
wait $RUN_PID; rc=$?
sleep 20; pkill -u $USER -f "gmx.*mdrun" 2>/dev/null     # stray mdruns left by the killed workers (3 GPUs = the whole node)
c1="$(cstep)/$(cycle)"
echo "$(date) inft exit $rc; step/cycle $c0 -> $c1"
tail -5 infretis_init.log 2>/dev/null

if [ -f STOP ] || [ "$(cstep)" -ge "$(nsteps)" ] || [ "$c0" = "$c1" ]; then
  scancel $NEXT; echo "follow-up $NEXT cancelled (STOP, finished, or no progress: check infinit_${SLURM_JOB_ID}.log)"
fi

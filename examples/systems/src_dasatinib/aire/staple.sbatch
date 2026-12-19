#!/bin/bash
#SBATCH --job-name=src-staple
#SBATCH --partition=gpu
#SBATCH --gres=gpu:3
#SBATCH --cpus-per-task=24
#SBATCH --mem=240G
#SBATCH --time=48:00:00
#SBATCH --output=%x_%j.out
# StapleTIS for c-Src/dasatinib (stages 2-6 of README "CVs per stage") on Aire flash, adapted from the trypsin job. Chained: each job queues its follow-up.
#
# Control files in $BASE (default $SCRATCH/src_staple; one BASE per stage: sbatch --export=ALL,BASE=...), act within a minute:
#   touch $BASE/RESTART   after fixing staple/infretis.toml or staple/src_orderp.py on scratch: the job copies them in,
#                         patches restart.toml (patch_restart.py) and starts infretisrun again
#   touch $BASE/STOP      sync, cancel the queued follow-up, end (a later sbatch also exits while STOP exists)
# After a crash the logs go to $BASE/failed/<job>_<attempt>/. A crash after > 30 min of running is retried
# automatically (up to 3 times per job); an early crash waits for RESTART or STOP until the time budget ends.
set -u
WALL=$((48*3600)); RESERVE=$((60*60))       # stop MD 1 h before the walltime for the final sync
BASE=${BASE:-$SCRATCH/src_staple}             # gromacs_input/ staple/ staple.sbatch patch_restart.py
# flash scratch of this job: $TMP_SHARED, else the documented path; never continue with an empty path
: "${TMP_SHARED:=/mnt/flash/tmp/job.$SLURM_JOB_ID}"
if [ ! -d "$TMP_SHARED" ]; then
  echo "TMP_SHARED=$TMP_SHARED does not exist on $(hostname); flash-related env:"; env | grep -E "TMP|SCRATCH|FLASH"
  ls -d /mnt/flash/tmp/* 2>/dev/null | head
  exit 1
fi
export TMP_SHARED
RUN=$TMP_SHARED/staple
DEADLINE=$(( $(date +%s) + WALL - RESERVE ))
GMX_MODULE=gromacs/2024.4/gcc-13.2.0_cuda-12.6.2   # the CUDA build (a plain gromacs module may be preloaded)

module unload gromacs 2>/dev/null
module load miniforge/24.7.1 $GMX_MODULE
conda activate infretis
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # not OMP_NUM_THREADS (interferes with gmx)

finished() { [ -f "$1/restart.toml" ] && python - "$1/restart.toml" <<'PY'
import sys, tomllib; c = tomllib.load(open(sys.argv[1], 'rb'))
sys.exit(0 if c['current']['cstep'] >= c['simulation']['steps'] else 1)
PY
}
[ -f $BASE/STOP ] && { echo "STOP present in $BASE: not running"; exit 0; }
finished $BASE/staple && { echo "run complete"; exit 0; }
NEXT=$(sbatch --parsable --export=ALL,BASE=$BASE --dependency=afterany:$SLURM_JOB_ID $BASE/staple.sbatch)   # queue the next part now

# stage in
rsync -a $BASE/gromacs_input $TMP_SHARED/
rsync -aH --exclude 'worker*' $BASE/staple/ $RUN/
cd $RUN

# gmx: the toml calls "gmx"; with an MPI-only module, a wrapper that drops -ntmpi (thread-MPI only)
if ! command -v gmx >/dev/null && command -v gmx_mpi >/dev/null; then
  mkdir -p $TMP_SHARED/bin
  cat > $TMP_SHARED/bin/gmx <<'SH'
#!/bin/bash
args=(); skip=0
for a in "$@"; do
  if [ $skip = 1 ]; then skip=0; continue; fi
  if [ "$a" = -ntmpi ]; then skip=1; continue; fi
  args+=("$a")
done
exec gmx_mpi "${args[@]}"
SH
  chmod +x $TMP_SHARED/bin/gmx; export PATH=$TMP_SHARED/bin:$PATH
  echo "using gmx_mpi through $TMP_SHARED/bin/gmx"
fi
gmx --version | grep -E "GROMACS version|GPU support"

# copy back: small files first, then load/, so every path the copied restart.toml names is on scratch.
# Only once restart.toml exists, so scratch keeps the clean seeds until the run is underway.
sync_back() {
  [ -f restart.toml ] || return 0
  rsync -a --exclude load --exclude 'worker*' ./ $BASE/staple/
  rsync -aH "$@" --exclude 'worker*' load/ $BASE/staple/load/
  rsync -a --include='worker*/' --include='*.log' --include='*.txt' --exclude='*' ./ $BASE/staple/perf/   # md.log: ns/day
}
save_failure() {                            # logs of a crashed attempt to scratch
  local d=$BASE/failed/${SLURM_JOB_ID}_$1; mkdir -p $d
  cp -p run_${SLURM_JOB_ID}_$1.log sim.log $d/ 2>/dev/null
  for w in worker*; do [ -d $w ] && mkdir -p $d/$w && cp -p $w/*.txt $w/*.log $d/$w/ 2>/dev/null; done
  tail -n 30 run_${SLURM_JOB_ID}_$1.log > $d/tail.txt 2>/dev/null
  echo "$(date) attempt $1 exited with $2; logs in $d"
}
wait_for_fix() {                            # 0 = RESTART (fix applied), 1 = STOP or out of time
  echo "$(date) waiting for $BASE/RESTART or $BASE/STOP"
  while [ $(date +%s) -lt $((DEADLINE - 900)) ]; do
    [ -f $BASE/STOP ] && return 1
    if [ -f $BASE/RESTART ]; then
      rm -f $BASE/RESTART
      rsync -a $BASE/gromacs_input $TMP_SHARED/
      rsync -a $BASE/staple/infretis.toml $BASE/staple/src_orderp.py ./
      if [ -f restart.toml ]; then
        python $BASE/patch_restart.py infretis.toml restart.toml || return 1
      else                                  # crashed before the first step: start again from the clean seeds
        mkdir -p $BASE/failed/${SLURM_JOB_ID}_partial && mv -f sim.log infretis_data.txt $BASE/failed/${SLURM_JOB_ID}_partial/ 2>/dev/null
        rm -rf load && rsync -aH $BASE/staple/load ./
      fi
      echo "$(date) RESTART: fix applied"
      return 0
    fi
    sleep 60
  done
  return 1
}

( while sleep 3600; do sync_back; done ) & SYNC=$!

attempt=0; auto=0; stopped=0
while true; do
  left=$((DEADLINE - $(date +%s)))
  [ $left -lt 900 ] && break
  [ -f $BASE/STOP ] && { stopped=1; break; }
  IN=infretis.toml; [ -f restart.toml ] && IN=restart.toml
  attempt=$((attempt + 1)); start=$(date +%s)
  echo "$(date) attempt $attempt from $IN, $((left / 60)) min left"
  timeout --kill-after=300 $left infretisrun -i $IN > run_${SLURM_JOB_ID}_$attempt.log 2>&1; rc=$?
  pkill -u $USER -f "mdrun"; sleep 10
  finished . && { echo "$(date) run complete"; break; }
  [ $rc -eq 124 ] && break                  # time budget used: the follow-up job continues
  save_failure $attempt $rc; sync_back
  if [ -f restart.toml ] && [ $(( $(date +%s) - start )) -gt 1800 ] && [ $auto -lt 3 ]; then
    auto=$((auto + 1)); echo "$(date) ran > 30 min: automatic retry $auto/3"; sleep 30; continue
  fi
  wait_for_fix || { [ -f $BASE/STOP ] && stopped=1; break; }
done

kill $SYNC 2>/dev/null
sync_back --delete      # final copy, mirrors load/ (paths infretis deleted are removed from scratch too)
if finished . || [ $stopped = 1 ]; then
  scancel $NEXT      # done or stopped: drop the queued follow-up
fi

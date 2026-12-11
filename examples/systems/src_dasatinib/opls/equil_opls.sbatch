#!/bin/bash
#SBATCH --job-name=src-opls-eq
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=24:00:00
#SBATCH --output=%x_%j.out
# OPLS-AA/L + TIP4P c-Src/dasatinib on Aire: EM -> NVT -> NPT -> relax -> bound-basin prod run (run_equil_opls.sh),
# one L40S. Chained: each job queues its follow-up at once (afterany); the follow-up continues prod from prod.cpt,
# and is cancelled when the run is complete. 235 ns/day measured (Dec 2026): ~2.1 days for 500 ns, three 24 h jobs.
# PROD_NS (default 500): prod length. prod100.mdp makes a 100 ns tpr; when prod.tpr is shorter than PROD_NS, the job
# extends it once (gmx convert-tpr -until, old tpr and CVs kept as prod_<ns>ns.tpr / cvs_prod_<ns>ns.txt) and
# continues from prod.cpt, appending to prod.xtc. The CV step then evaluates the whole prod.xtc again.
#   touch $BASE/STOP   ->  mdrun writes a checkpoint and stops within a minute; no follow-up
# Submit from the build dir:  cd $SCRATCH/src_opls_eq && sbatch equil_opls.sbatch
set -u
WALL=$((24*3600)); RESERVE=$((20*60))
BASE=${BASE:-$SLURM_SUBMIT_DIR}
GMX_MODULE=gromacs/2024.4/gcc-13.2.0_cuda-12.6.2
cd $BASE || exit 1
[ -f STOP ] && { echo "STOP present in $BASE: not running"; exit 0; }
PROD_NS=${PROD_NS:-500}

module unload gromacs
module load miniforge/24.7.1 $GMX_MODULE
conda activate infretis                      # python for the final CV step (skipped if MDAnalysis is missing)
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

if [ -f prod.tpr ]; then                     # extend a shorter prod.tpr to PROD_NS (once)
  dt=$(gmx dump -s prod.tpr 2>/dev/null | awk '$1 == "dt" && !f {print $3; f = 1}')
  n=$(gmx dump -s prod.tpr 2>/dev/null | awk '$1 == "nsteps" && !f {print $3; f = 1}')
  want=$(python -c "print(round($PROD_NS * 1000 / $dt))")
  if [ "$n" -lt "$want" ]; then
    old=$(python -c "print(round($n * $dt / 1000))")
    cp -n prod.tpr prod_${old}ns.tpr; [ -f cvs_prod.txt ] && cp -n cvs_prod.txt cvs_prod_${old}ns.txt
    gmx convert-tpr -s prod.tpr -until $((PROD_NS * 1000)) -o prod_ext.tpr > convert_tpr.log 2>&1 \
      || { tail -20 convert_tpr.log; exit 1; }
    mv prod_ext.tpr prod.tpr; rm -f prod.done
    echo "prod.tpr extended: ${old} ns -> ${PROD_NS} ns (nsteps $n -> $want)"
  fi
fi
[ -f prod.done ] && [ -f cvs_prod.txt ] && { echo "already finished"; exit 0; }

NEXT=$(sbatch --parsable --export=ALL,BASE=$BASE --dependency=afterany:$SLURM_JOB_ID $BASE/equil_opls.sbatch)
export MAXH=$(python -c "print(round(($WALL - $RESERVE) / 3600, 2))") PY=python

./run_equil_opls.sh $BASE -ntmpi 1 -ntomp $SLURM_CPUS_PER_TASK -nb gpu -pme gpu -bonded gpu -pin off &
RUN=$!
# STOP watcher: one TERM to the running mdrun, a direct child of the script (a second TERM would skip the checkpoint)
while kill -0 $RUN 2>/dev/null; do
  sleep 60
  [ -f $BASE/STOP ] && { pkill -TERM -P $RUN; break; }
done
wait $RUN; rc=$?
echo "$(date) run_equil_opls.sh exit $rc"
grep -h Performance $BASE/prod.log 2>/dev/null | tail -1

# rc 3 = prod checkpointed by -maxh: the queued follow-up continues. 0 done, 4 STOP, else failed: cancel it.
if [ $rc -ne 3 ] || [ -f $BASE/STOP ]; then scancel $NEXT; echo "follow-up $NEXT cancelled (rc $rc)"; fi

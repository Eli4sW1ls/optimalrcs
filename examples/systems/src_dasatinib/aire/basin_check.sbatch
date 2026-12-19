#!/bin/bash
#SBATCH --job-name=src-basin
#SBATCH --partition=gpu
#SBATCH --gres=gpu:3
#SBATCH --cpus-per-task=24
#SBATCH --mem=120G
#SBATCH --time=24:00:00
#SBATCH --output=%x_%j.out
# Basin checks on Aire (aire/AIRE.md §4): up to 6 at once, 2 per L40S, 4 cores each. Run from the campaign dir:
#     sbatch --export=ALL,CHECKS="b1_check/p123 b1_check/p456" basin_check.sbatch
# Each CHECK dir must have been made by `basin_check.py start`. TRR_NS (1) and TOTAL_NS (10) pass through.
# Restart-safe: resubmitting continues unfinished segments from their checkpoints; finished checks are skipped.
set -u
BASE=${BASE:-$SLURM_SUBMIT_DIR}; cd $BASE
GMX_MODULE=gromacs/2024.4/gcc-13.2.0_cuda-12.6.2
module unload gromacs 2>/dev/null
module load miniforge/24.7.1 $GMX_MODULE
conda activate infretis
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1      # not OMP_NUM_THREADS (interferes with gmx)
read -r -a LIST <<< "${CHECKS:?set CHECKS=\"dir1 dir2 ...\"}"
[ ${#LIST[@]} -le 6 ] || { echo "at most 6 checks per job (got ${#LIST[@]})"; exit 1; }
i=0
for c in "${LIST[@]}"; do
  g=$((i / 2)); pin=$((i * 4))
  ( PY=python ./basin_check.sh . "$c" -ntmpi 1 -ntomp 4 -nb gpu -pme gpu -bonded gpu -gpu_id $g \
        -pin on -pinoffset $pin -pinstride 1 > "$c/basin_check_$SLURM_JOB_ID.log" 2>&1
    echo "$(date) $c: exit $?" ) &
  i=$((i + 1))
done
wait
for c in "${LIST[@]}"; do echo "== $c"; cat "$c/summary.txt" 2>/dev/null || tail -5 "$c/basin_check_$SLURM_JOB_ID.log"; done

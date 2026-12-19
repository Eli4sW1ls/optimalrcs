#!/bin/bash
# OAH-G5 seed-1 learning loop (configs/loop_oah_g5_s1.toml), laptop. Run it by hand inside a screen session:
#   screen -S oa_g5_s1          (or: screen -r oa_g5_s1)
#   bash examples/param_lambda/run_loop_s1.sh
# Ctrl-C stops the loop (state.json keeps the last finished step; the next start resumes from it). The screen stays
# open at a shell in every case, so a crash or a stop never closes the session. Nothing restarts it automatically.
# The loop runs in a transient systemd scope capped at MemoryMax (14G), so an OOM kill only ends the loop, not the screen.
CFG=${1:-configs/loop_oah_g5_s1.toml}
MEM=${MEM:-14G}
source /usr/local/gromacs/bin/GMXRC
export PATH=$HOME/anaconda3/envs/test/bin:$PATH
unset OMP_NUM_THREADS
export OPENBLAS_NUM_THREADS=1
REPO=$(cd "$(dirname "$0")" && pwd)
LOG=$REPO/configs/loop_oah_g5_s1.out
cd "$REPO"
echo "[$(date '+%F %T')] start (cap $MEM)" | tee -a "$LOG"
systemd-run --user --scope -q -p MemoryMax=$MEM -p MemorySwapMax=0 python run.py loop "$CFG" 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
echo "[$(date '+%F %T')] loop ended, status $rc" | tee -a "$LOG"
echo "shell open; run 'bash $REPO/run_loop_s1.sh' to start again"
exec bash

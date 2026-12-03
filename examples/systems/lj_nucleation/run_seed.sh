#!/bin/bash
# EM + unbiased NPT growth (mdp/grow.mdp, 300 ps) of a seeded liquid built by seed_nucleus.py.
#   ./run_seed.sh <workdir>      (MDRUN_FLAGS default: -ntmpi 1 -ntomp 3 -nb cpu)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
W="${1:?workdir}"; GMX="${GMX:-gmx}"; MDRUN_FLAGS="${MDRUN_FLAGS:--ntmpi 1 -ntomp 3 -nb cpu}"
cd "$W"
for st in em grow; do
  [ -f $st.gro ] && continue
  cat "$HERE/mdp/_common.inc" "$HERE/mdp/$st.mdp" > $st.mdp
  in=conf.gro; [ $st = grow ] && in=em.gro
  "$GMX" grompp -f $st.mdp -c $in -p topol.top -o $st.tpr > $st.grompp.log 2>&1 || { tail -20 $st.grompp.log; exit 1; }
  fl="$MDRUN_FLAGS"; [ $st = em ] && fl="-ntmpi 1 -ntomp 2 -nb cpu"
  "$GMX" mdrun -deffnm $st $fl > $st.mdrun.log 2>&1 || { tail -20 $st.mdrun.log; exit 1; }
done
echo "done: $W"

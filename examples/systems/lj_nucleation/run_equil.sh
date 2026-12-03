#!/bin/bash
# Equilibrate + produce a LJ argon system built by build_system.py (67 K, 250 bar, md-vv, see mdp/_common.inc).
#   ./run_equil.sh <workdir> [extra mdrun flags]
# Stages:
#   em     steepest descent from the lattice
#   melt   100 ps NVT at 130 K                         (liquid only)
#   cool   200 ps NPT at 67 K, new 67 K velocities
#   npt    1 ns NPT at 67 K; positions + velocities every 10 ps
#   prod   NPT at 67 K, PROD_NS long (default 10 ns; liquid only unless PROD_NS is set explicitly); xtc every 0.5 ps,
#          trr (x + v) every 10 ps
# Environment:  PROD_NS   GMX=gmx   MDRUN_FLAGS (default CPU-only: -ntmpi 1 -ntomp 4 -nb cpu)
# 2916 LJ atoms do not need a GPU: on a laptop core pair this runs at a few us/day.  On a free GPU add -nb gpu.
# A stage that was interrupted continues from its checkpoint when the script is started again.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
W="${1:?workdir}"; shift || true
GMX="${GMX:-gmx}"
MDRUN_FLAGS="${*:-${MDRUN_FLAGS:--ntmpi 1 -ntomp 4 -nb cpu}}"
command -v "$GMX" >/dev/null || { echo "$GMX not found: source GMXRC first" >&2; exit 1; }
cd "$W"
[ -f conf.gro ] || { echo "no conf.gro in $W: run build_system.py first" >&2; exit 1; }
LAT=$(cat lattice.txt 2>/dev/null || echo liquid)
if [ "$LAT" = liquid ]; then PROD_NS="${PROD_NS:-10}"; else PROD_NS="${PROD_NS:-0}"; fi

stage () {  # name mdp-file input-gro [checkpoint]
  local name=$1 mdp=$2 in=$3 cpt=${4:-}
  if [ ! -f "$name.tpr" ]; then
    cat "$HERE/mdp/_common.inc" "$HERE/mdp/$mdp" > "$name.mdp"
    if [ "$name" = prod ]; then sed -i "s/^nsteps .*/nsteps          = $((PROD_NS * 100000))/" "$name.mdp"; fi
    "$GMX" grompp -f "$name.mdp" -c "$in" -p topol.top -o "$name.tpr" ${cpt:+-t $cpt} \
        > "$name.grompp.log" 2>&1 || { tail -30 "$name.grompp.log"; exit 1; }
  fi
  local flags="$MDRUN_FLAGS"; [ "$name" = em ] && flags="-ntmpi 1 -ntomp 2 -nb cpu"
  echo "$(date '+%F %T')  $W: $name"
  "$GMX" mdrun -deffnm "$name" $flags -cpi "$name.cpt" > "$name.mdrun.log" 2>&1 \
      || { tail -30 "$name.mdrun.log"; exit 1; }
}

[ -f em.gro ] || stage em em.mdp conf.gro
if [ "$LAT" = liquid ]; then
  [ -f melt.gro ] || stage melt melt.mdp em.gro
  [ -f cool.gro ] || stage cool cool.mdp melt.gro
else
  [ -f cool.gro ] || stage cool cool.mdp em.gro
fi
[ -f npt.gro ] || stage npt npt.mdp cool.gro cool.cpt
[ "$PROD_NS" = 0 ] && { echo "done (no production): $W"; exit 0; }
[ -f prod.gro ] || stage prod prod.mdp npt.gro npt.cpt
echo "done: $W"

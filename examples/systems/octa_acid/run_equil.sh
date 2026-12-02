#!/bin/bash
# Equilibrate + produce an octa-acid host-guest system built by build_system.py.
#   ./run_equil.sh <workdir> [extra mdrun flags]
# Stages (all V-rescale 0.1 ps, 300 K, the published thermostat):
#   em         steepest descent, host + guest heavy atoms restrained
#   nvt        100 ps NVT, restrained (1000 kJ/mol/nm^2)
#   npt_posre  500 ps NPT (C-rescale), restrained
#   npt_free   2 ns NPT, free; positions + velocities every 10 ps
#   nvt_start  the npt_free frame whose volume is closest to the mean of its last 1 ns (with velocities)
#   prod       NVT production from nvt_start, PROD_NS long (default 100 ns)
# Environment:  PROD_NS=100   STOP_AFTER=npt_free (skip production)   GMX=gmx   MDRUN_FLAGS
# A stage that was interrupted continues from its checkpoint when the script is started again.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
W="${1:?workdir}"; shift || true
GMX="${GMX:-gmx}"
MDRUN_FLAGS="${*:-${MDRUN_FLAGS:--ntmpi 1 -ntomp 8 -nb gpu -pme gpu -bonded gpu -update gpu}}"
PROD_NS="${PROD_NS:-100}"
command -v "$GMX" >/dev/null || { echo "$GMX not found: source GMXRC first" >&2; exit 1; }
cd "$W"
[ -f conf.gro ] || { echo "no conf.gro in $W: run build_system.py first" >&2; exit 1; }

stage () {  # name mdp-file input-gro [checkpoint]
  local name=$1 mdp=$2 in=$3 cpt=${4:-}
  if [ ! -f "$name.tpr" ]; then
    cat "$HERE/mdp/_common.inc" "$HERE/mdp/$mdp" > "$name.mdp"
    if [ "$name" = prod ]; then sed -i "s/^nsteps .*/nsteps          = $((PROD_NS * 500000))/" "$name.mdp"; fi
    "$GMX" grompp -f "$name.mdp" -c "$in" -r "$in" -p topol.top -o "$name.tpr" ${cpt:+-t $cpt} \
        > "$name.grompp.log" 2>&1 || { tail -30 "$name.grompp.log"; exit 1; }
  fi
  local flags="$MDRUN_FLAGS"; [ "$name" = em ] && flags="-ntmpi 1 -ntomp 4"
  echo "$(date '+%F %T')  $W: $name"
  "$GMX" mdrun -deffnm "$name" $flags -cpi "$name.cpt" > "$name.mdrun.log" 2>&1 \
      || { tail -30 "$name.mdrun.log"; exit 1; }
}

[ -f em.gro ]        || stage em        em.mdp         conf.gro
[ -f nvt.gro ]       || stage nvt       nvt_posre.mdp  em.gro
[ -f npt_posre.gro ] || stage npt_posre npt_posre.mdp  nvt.gro        nvt.cpt
[ -f npt_free.gro ]  || stage npt_free  npt_free.mdp   npt_posre.gro  npt_posre.cpt
if [ ! -f nvt_start.gro ]; then
  echo Volume | "$GMX" energy -f npt_free.edr -o npt_free_volume.xvg > /dev/null 2>&1
  # frame (multiple of 10 ps, second half) with the volume closest to the mean volume of the second half
  t=$(awk '!/^[@#]/ {t[n]=$1; v[n]=$2; n++} END {h=int(n/2); for(i=h;i<n;i++) s+=v[i]; m=s/(n-h);
          best=1e9; for(i=h;i<n;i++) if (t[i]%10==0) {d=v[i]-m; if(d<0)d=-d; if(d<best){best=d; bt=t[i]}};
          printf "%d", bt}' npt_free_volume.xvg)
  echo System | "$GMX" trjconv -f npt_free.trr -s npt_free.tpr -dump "$t" -o nvt_start.gro > trjconv_start.log 2>&1
  echo "nvt_start.gro = npt_free frame at $t ps (volume closest to the mean of the last 1 ns)" | tee nvt_start.txt
fi
[ "${STOP_AFTER:-}" = npt_free ] && { echo "stopped after npt_free: $W"; exit 0; }
[ -f prod.gro ]      || stage prod      prod.mdp       nvt_start.gro
echo "done: $W"

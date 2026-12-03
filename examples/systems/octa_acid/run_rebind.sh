#!/bin/bash
# Run the rebinding-test starts made by prepare_rebind.py, one after another:
#   ./run_rebind.sh <rebind dir> [ns of free NVT per start, default 3]
# Per start r<k>/: EM, 100 ps NVT and 100 ps NPT with guest + host heavy atoms restrained (the guest stays at
# d_site = D while the refilled water relaxes), then free NVT (prod) from those velocities.  Interrupted stages
# resume from their checkpoint.  Environment: GMX=gmx, MDRUN_FLAGS (default -ntmpi 1 -ntomp 6, GPU offload).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
D="$(cd "${1:?rebind dir}" && pwd)"; NS=${2:-3}
GMX="${GMX:-gmx}"
MDRUN_FLAGS="${MDRUN_FLAGS:--ntmpi 1 -ntomp 6 -nb gpu -pme gpu -bonded gpu -update gpu}"
stage () {  # name mdp nsteps input [checkpoint]
  local name=$1 mdp=$2 nst=$3 in=$4 cpt=${5:-}
  [ -f "$name.gro" ] && return 0
  if [ ! -f "$name.tpr" ]; then
    cat "$HERE/mdp/_common.inc" "$HERE/mdp/$mdp" | sed "s/^nsteps .*/nsteps          = $nst/" > "$name.mdp"
    "$GMX" grompp -f "$name.mdp" -c "$in" -r "$in" -p topol.top -o "$name.tpr" ${cpt:+-t $cpt} -maxwarn 1 \
        > "$name.grompp.log" 2>&1 || { tail -20 "$name.grompp.log"; exit 1; }
  fi
  local flags="$MDRUN_FLAGS"; [ "$name" = em ] && flags="-ntmpi 1 -ntomp 4"
  "$GMX" mdrun -deffnm "$name" $flags -cpi "$name.cpt" > "$name.mdrun.log" 2>&1 || { tail -20 "$name.mdrun.log"; exit 1; }
}
for W in "$D"/r[0-9][0-9]; do
  cd "$W"
  echo "$(date '+%F %T')  $(basename $W)"
  stage em em.mdp 20000 conf.gro
  stage nvt nvt_posre.mdp 50000 em.gro
  stage npt npt_posre.mdp 50000 nvt.gro nvt.cpt
  stage prod prod.mdp $((NS * 500000)) npt.gro npt.cpt
  grep -h "^Performance" prod.log | awk -v w=$(basename $W) '{print w, "prod", $2, "ns/day"}'
done
echo "done: $D"

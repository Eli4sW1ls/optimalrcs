#!/bin/bash
# Build + equilibrate c-Src/dasatinib.  Usage: ./run_equil.sh <workdir> [extra mdrun flags]
# Stages: build_gmx.sh -> EM (restrained) -> NVT 200 ps (restrained) -> NPT 1 ns (restrained) -> NPT 2 ns (free)
#         -> bound-basin production (prod.mdp, 20 ns).  Set STOP_AFTER=relax to skip the production stage.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
W="${1:?workdir}"; shift || true
MDRUN_FLAGS="${*:--ntmpi 1 -ntomp 4 -nb gpu -pme gpu -bonded gpu -update gpu}"
command -v gmx >/dev/null || { set +u; source /usr/local/gromacs/bin/GMXRC; set -u; }
[ -f "$W/conf.gro" ] || "$HERE/build_gmx.sh" "$W"
cd "$W"

stage () {  # name mdp-file input-gro [checkpoint]
  local name=$1 mdp=$2 in=$3 cpt=${4:-}
  cat "$HERE/mdp/_common.inc" "$HERE/mdp/$mdp" > "$name.mdp"
  gmx grompp -f "$name.mdp" -c "$in" -r "$in" -p topol.top -n index.ndx -o "$name.tpr" ${cpt:+-t $cpt} -maxwarn 1 \
      > "$name.grompp.log" 2>&1 || { tail -30 "$name.grompp.log"; exit 1; }
  local flags="$MDRUN_FLAGS"; [ "$name" = em ] && flags="-ntmpi 1 -ntomp 4 -nb gpu"
  gmx mdrun -deffnm "$name" $flags > "$name.mdrun.log" 2>&1 || { tail -30 "$name.mdrun.log"; exit 1; }
}

[ -f em.gro ]    || stage em    em.mdp         conf.gro
[ -f nvt.gro ]   || stage nvt   nvt_posre.mdp  em.gro
[ -f npt.gro ]   || stage npt   npt_posre.mdp  nvt.gro   nvt.cpt
[ -f relax.gro ] || stage relax npt_relax.mdp  npt.gro   npt.cpt
[ "${STOP_AFTER:-}" = relax ] && { echo "stopped after relax: $W"; exit 0; }
[ -f prod.gro ]  || stage prod  prod.mdp       relax.gro relax.cpt
echo "done: $W"

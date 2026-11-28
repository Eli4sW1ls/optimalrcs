#!/bin/bash
# Build + equilibrate the cavity/C60 system.  Usage: ./run_equil.sh <workdir> [axial|free] [extra mdrun flags]
# Stages: build -> EM (frozen wall) -> NVT fill (200 ps, ligand restrained) -> NVT production (10 ns, free ligand).
# All NVT: the water slab has a free surface (vacuum above), so no barostat is needed.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
W="${1:?workdir}"; MODE="${2:-free}"; shift 2 || true
MDRUN_FLAGS="${*:--ntmpi 1 -ntomp 4 -nb gpu -pme gpu}"
PY="${PY:-$HOME/anaconda3/envs/test/bin/python}"
command -v gmx >/dev/null || source /usr/local/gromacs/bin/GMXRC
mkdir -p "$W"; cd "$W"

[ -f conf.gro ] || "$PY" "$HERE/build.py" --out .

stage () {  # name mdp-file input-gro [extra grompp args]
  local name=$1 mdp=$2 in=$3; shift 3
  cat "$HERE/mdp/_common.inc" "$HERE/mdp/$mdp" > "$name.mdp"
  if [ "$name" = prod ]; then
    case "$MODE" in
      axial) cat "$HERE/mdp/pull_axial.inc" >> "$name.mdp" ;;
      free)  cat "$HERE/mdp/pull_ceiling.inc" >> "$name.mdp" ;;
    esac
  fi
  gmx grompp -f "$name.mdp" -c "$in" -r "$in" -p topol.top -n index.ndx -o "$name.tpr" -maxwarn 1 "$@" > "$name.grompp.log" 2>&1 \
    || { tail -30 "$name.grompp.log"; exit 1; }
  gmx mdrun -deffnm "$name" $( [ "$name" = em ] && echo "-ntmpi 1 -ntomp 4" || echo "$MDRUN_FLAGS" ) > "$name.mdrun.log" 2>&1 \
    || { tail -30 "$name.mdrun.log"; exit 1; }
}

[ -f em.gro ]   || stage em   em.mdp       conf.gro
[ -f fill.gro ] || stage fill nvt_fill.mdp em.gro
[ -f prod.gro ] || stage prod nvt_prod.mdp fill.gro
echo "done: $W ($MODE)"

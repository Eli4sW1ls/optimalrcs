#!/bin/bash
# One basin check (aire/basin_check.py has the why): unbiased MD continued from <check>/start.trr with its own
# velocities, the engine settings of the infinit runs (../gromacs_input/grompp.mdp: md-vv, V-rescale, C-rescale).
#
#   aire/basin_check.sh <campaign> <check dir> [mdrun flags ...]
#
#   seg1: TRR_NS (default 1) ns with x+v every 0.2 ps (= infretis subcycles 100): the staple-seed part, ~8 GB/ns
#   seg2: up to TOTAL_NS (default 10) ns, xtc every 1 ps: the metastability verdict
# then `basin_check.py package` (path/ for make_seeds.py, cvs.txt) and `summary`.
# Restart-safe: a segment is done when seg<k>.done exists; an interrupted segment continues from its .cpt.
set -euo pipefail
C="$(cd "${1:?campaign}" && pwd)"; K="$(cd "${2:?check dir}" && pwd)"; shift 2
MDRUN=("$@"); [ ${#MDRUN[@]} -gt 0 ] || MDRUN=(-ntmpi 1 -ntomp 4 -nb gpu -pme gpu -bonded gpu)
TRR_NS=${TRR_NS:-1}; TOTAL_NS=${TOTAL_NS:-10}; PY=${PY:-python}
HERE="$(cd "$(dirname "$0")" && pwd)"
G="$C/gromacs_input"; cd "$K"
[ -f start.trr ] || { echo "$K: no start.trr (run basin_check.py start first)"; exit 1; }

mdp() {   # mdp <out> <nsteps> <nstxout> <nstxout-compressed>
  grep -viE '^\s*(nsteps|nstxout|nstvout|nstfout|nstxout-compressed|compressed-x-grps|continuation|gen[-_]vel|ref[-_]t)\b' \
    "$G/grompp.mdp" > "$1"
  cat >> "$1" <<EOF
; basin check (aire/basin_check.sh): continuation of an infinit path end frame, its own velocities
ref-t           = 300 300
gen-vel         = no
continuation    = yes
nsteps          = $2
nstxout         = $3
nstvout         = $3
nstfout         = 0
nstxout-compressed = $4
compressed-x-grps  = System
EOF
}

seg() {   # seg <k> <nsteps> <nstxout> <nstxout-compressed> <start trr/cpt>
  local k=$1
  [ -f seg$k.done ] && return 0
  if [ ! -f seg$k.tpr ]; then
    mdp seg$k.mdp "$2" "$3" "$4"
    gmx grompp -f seg$k.mdp -c "$G/conf.g96" -t "$5" -p "$G/topol.top" -n "$G/index.ndx" -o seg$k.tpr \
        -po seg$k.out.mdp -maxwarn 1 > grompp$k.log 2>&1 || { tail -20 grompp$k.log; exit 1; }
  fi
  local cpi=(); [ -f seg$k.cpt ] && cpi=(-cpi seg$k.cpt)
  gmx mdrun -s seg$k.tpr -deffnm seg$k "${cpi[@]}" "${MDRUN[@]}" > mdrun$k.log 2>&1 || { tail -20 mdrun$k.log; exit 1; }
  grep -q "Finished mdrun" seg$k.log && touch seg$k.done || { echo "seg$k stopped early"; exit 3; }
}

# grompp's warning: conf.g96 has no atom names (as in the infinit runs, maxwarn 1). Coordinates come from -t.
N1=${N1_STEPS:-$((TRR_NS * 500000))}; N2=${N2_STEPS:-$(((TOTAL_NS - TRR_NS) * 500000))}   # *_STEPS: short tests
seg 1 $N1 100 0 start.trr
[ $N2 -gt 0 ] && seg 2 $N2 0 500 seg1.cpt
[ -d path ] || "$PY" "$HERE/basin_check.py" package "$C" "$K"
"$PY" "$HERE/basin_check.py" summary "$K" | tee summary.txt

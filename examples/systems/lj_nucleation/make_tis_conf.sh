#!/bin/bash
# Write the infretis starting files into a gromacs_input/ folder from one equilibrated liquid frame with velocities:
#   conf.g96   engine input (gmx_format = "g96"): positions + velocities + box
#   conf.gro   reference structure (atom names / order)
# Usage:  ./make_tis_conf.sh <frame.trr|.cpt|.gro> <frame.tpr> <gromacs_input dir> [time_ps for a .trr]
#   e.g.  ./make_tis_conf.sh runs/liquid/prod.trr runs/liquid/prod.tpr ../lj_sim/gromacs_input 10000
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
src=${1:?frame}; tpr=${2:?tpr}; dest=${3:?gromacs_input dir}; t=${4:-}
GMX=${GMX:-gmx}; PY=${PY:-python3}
mkdir -p "$dest"
for out in conf.g96 conf.gro; do
  echo System | "$GMX" trjconv -f "$src" -s "$tpr" -o "$dest/$out" ${t:+-dump $t} > /dev/null 2>&1
done
grep -q VELOCITY "$dest/conf.g96" || echo "WARNING: conf.g96 has no velocities ($src was written without them)" >&2
"$PY" "$HERE/lj_orderp.py" eval "$dest/conf.g96" | \
    awk 'NR==1{for(i=1;i<=NF;i++)h[i]=$i} NR==2{for(i=1;i<=NF;i++) if(h[i]~/^(lambda|n_c|n_q6c|q6bar|temp|volume)$/) printf "%s=%s  ",h[i],$i; print ""}'
echo "expected for a liquid frame: lambda (n_c) below lambda_A, q6bar ~0.18, temp ~67 K, volume ~124.5 nm^3"

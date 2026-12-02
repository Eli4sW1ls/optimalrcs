#!/bin/bash
# Write the infretis starting files into a gromacs_input/ folder from one equilibrated frame with velocities:
#   conf.g96   engine input (gmx_format = "g96"): positions + velocities, molecules whole
#   conf.gro   the order parameter's topology / reference file (atom names, order)
# Usage:  ./make_tis_conf.sh <frame.gro|.trr|.cpt> <frame.tpr> <gromacs_input dir> [time_ps for a .trr]
#   e.g.  ./make_tis_conf.sh runs/bound/prod.cpt runs/bound/prod.tpr ../gromacs_input
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
src=${1:?frame}; tpr=${2:?tpr}; dest=${3:?gromacs_input dir}; t=${4:-}
GMX=${GMX:-gmx}; PY=${PY:-python3}
mkdir -p "$dest"
for out in conf.g96 conf.gro; do
  echo System | "$GMX" trjconv -f "$src" -s "$tpr" -pbc mol -o "$dest/$out" ${t:+-dump $t} > /dev/null 2>&1
done
grep -q VELOCITY "$dest/conf.g96" || echo "WARNING: conf.g96 has no velocities ($src was written without them)" >&2
(cd "$dest" && "$PY" "$HERE/oa_orderp.py" eval conf.gro --template conf_template.pdb | \
    awk 'NR==1{for(i=1;i<=NF;i++)h[i]=$i} NR==2{for(i=1;i<=NF;i++) if(h[i]~/^(lambda|d_z|rho|n_deep|n_bowl|n_contact)$/) printf "%s=%s  ",h[i],$i; print ""}')
echo "expected for a bound frame: lambda (d_site) < 0.2 nm, n_deep ~0, n_contact > 60"

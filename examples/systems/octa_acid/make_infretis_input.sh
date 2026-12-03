#!/bin/bash
# Assemble a simulation folder for infinit / infretis from one equilibrated frame with velocities:
#   <dest>/oa_orderp.py                     order parameter (numpy only)
#   <dest>/gromacs_input/                   conf.g96 (+ velocities), conf.gro, topol.top, posre_*.itp,
#                                           conf_template.pdb, grompp.mdp (_common.inc + infretis.mdp), README.md
#   <dest>/infinit/infretis.toml            initial paths, plain infRETIS (sh + wf), interfaces [lambda_A, lambda_B]
#   <dest>/staple/infretis.toml             StapleTIS template for after infinit (interfaces are placeholders)
# Usage:  ./make_infretis_input.sh <run dir> <frame (.cpt/.trr/.gro with v)> <frame.tpr> <dest> [time_ps for .trr]
#   e.g.  ./make_infretis_input.sh runs/bound runs/bound/npt_free.trr runs/bound/npt_free.tpr ../oa_sim 1720
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
E="$(cd "${1:?run dir}" && pwd)"; F=${2:?frame}; T=${3:?tpr}; D=${4:?dest}; t=${5:-}
G="$D/gromacs_input"; mkdir -p "$G" "$D/infinit" "$D/staple"
cp "$E/topol.top" "$E/posre_MOL.itp" "$E/posre_CLP.itp" "$E/conf_template.pdb" "$G/"
[ -f "$E/deeplda.npz" ] && cp "$E/deeplda.npz" "$G/"   # published Deep-LDA weights (G5 sw_a..c columns)
cat "$HERE/mdp/_common.inc" "$HERE/mdp/infretis.mdp" > "$G/grompp.mdp"
cp "$HERE/infinit_template/gromacs_input_README.md" "$G/README.md"
cp "$HERE/oa_orderp.py" "$D/"
"$HERE/make_tis_conf.sh" "$F" "$T" "$G" $t
cp "$HERE/infinit_template/infretis.toml" "$D/infinit/infretis.toml"
cp "$HERE/infretis_template/infretis.toml" "$D/staple/infretis.toml"
echo "simulation folder: $D   (start: cd $D/infinit && inft infinit -toml infretis.toml)"

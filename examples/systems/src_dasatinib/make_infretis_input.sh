#!/bin/bash
# Assemble gromacs_input/ for infretis from an equilibrated run.  Usage: ./make_infretis_input.sh <equil dir> <dest>
#   conf.gro = prod.gro (or relax.gro), ref.gro = relax.gro (bound reference pose for lig_rmsd / loop RMSDs / w_site;
#   a frame that is not itself analysed), grompp.mdp = _common.inc + infretis.mdp.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
E="$(cd "${1:?equil dir}" && pwd)"; D="${2:?dest}"
mkdir -p "$D/gromacs_input"
G="$D/gromacs_input"
if [ -f "$E/prod.gro" ]; then cp "$E/prod.gro" "$G/conf.gro"; else cp "$E/relax.gro" "$G/conf.gro"; fi
cp "$E/relax.gro" "$G/ref.gro"
cp -r "$E/topol.top" "$E/LIG" "$E/posre.itp" "$G/"
"${PY:-$HOME/anaconda3/envs/test/bin/python}" "$HERE/make_index.py" "$G/conf.gro" "$G/index.ndx" > /dev/null
cat "$HERE/mdp/_common.inc" "$HERE/mdp/infretis.mdp" > "$G/grompp.mdp"
sed "s|\.\./src_orderp.py|$HERE/src_orderp.py|" "$HERE/infretis_template/infretis.toml" > "$D/infretis.toml"
echo "infretis input in $D (fill in interfaces, load/ paths)"

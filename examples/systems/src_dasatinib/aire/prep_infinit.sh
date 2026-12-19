#!/bin/bash
# Build one per-basin infinit run on the global lambda (README "One λ for the whole unbinding"), for Aire or the WS.
#
#   aire/prep_infinit.sh <equil dir> <dest> <basin> <lambda_A|auto> <lambda_B> [start frame] [time_ps]
#
#   <equil dir>   finished equilibration (runs/opls_build after run_equil_opls.sh, or runs/equil1 for AMBER)
#   <dest>        campaign dir, shared by all basins: <dest>/gromacs_input/ is made once, <dest>/<basin>/ per run
#   <basin>       run name, e.g. b1 (bound basin -> next level), b2, ...
#   lambda_A      'auto' (bound basin only): p95 of lam_global in <equil>/cvs_prod.txt after the first 10 ns
#   start frame   default <equil>/prod.cpt (last frame, with velocities). For later basins: a frame inside the
#                 basin with velocities (.trr / .cpt / .g96 / .gro with v), e.g. the end of a reactive path of the
#                 previous run after its unbiased basin check; [time_ps] picks the frame of a .trr.
#
# <dest>/gromacs_input/  conf.g96 (engine template), conf.gro (OP topology), ref.gro (bound pose = relax.gro),
#                        topol.top, LIG/, posre.itp, index.ndx, grompp.mdp (force-field include + mdp/infretis.mdp)
# <dest>/<basin>/        infretis.toml (from aire/infinit_template.toml), start.g96 (+ start.gro), lam_check.txt
# <dest>/src_orderp.py, infinit.sbatch
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
E="$(cd "${1:?equil dir}" && pwd)"; D="${2:?dest}"; BS="${3:?basin name}"; LA="${4:?lambda_A or auto}"
LB="${5:?lambda_B}"; SRC="${6:-$E/prod.cpt}"; T="${7:-}"
PY="${PY:-$HOME/anaconda3/envs/test/bin/python}"
command -v gmx >/dev/null || { set +u; source /usr/local/gromacs/bin/GMXRC; set -u; }
mkdir -p "$D"; D="$(cd "$D" && pwd)"; G="$D/gromacs_input"

if [ ! -f "$G/grompp.mdp" ]; then
  mkdir -p "$G"
  cp "$E/topol.top" "$E/posre.itp" "$E/index.ndx" "$G/"; cp -r "$E/LIG" "$G/"
  cp "$E/relax.gro" "$G/ref.gro"
  COMMON="$E/_common.inc"; [ -f "$COMMON" ] || COMMON="$HERE/mdp/_common.inc"      # OPLS build has its own
  cat "$COMMON" "$HERE/mdp/infretis.mdp" > "$G/grompp.mdp"
  echo System | gmx trjconv -f "$E/prod.cpt" -s "$E/prod.tpr" -pbc mol -o "$G/conf.g96" > /dev/null 2>&1
  echo System | gmx trjconv -f "$E/prod.cpt" -s "$E/prod.tpr" -pbc mol -o "$G/conf.gro" > /dev/null 2>&1
  echo "gromacs_input from $E ($(head -1 "$COMMON" | cut -c1-70))"
fi
cp "$HERE/src_orderp.py" "$HERE/aire/infinit.sbatch" "$HERE/aire/basin_check.py" "$HERE/aire/basin_check.sh" \
   "$HERE/aire/basin_check.sbatch" "$D/"

R="$D/$BS"; [ -e "$R/infretis.toml" ] && { echo "$R exists: not overwriting"; exit 1; }
mkdir -p "$R"
for out in start.g96 start.gro; do
  echo System | gmx trjconv -f "$SRC" -s "$E/prod.tpr" -pbc mol -o "$R/$out" ${T:+-dump $T} > /dev/null 2>&1
done
grep -q VELOCITY "$R/start.g96" || { echo "start.g96 has no velocities ($SRC)"; exit 1; }

# lambda of the start frame, and lambda_A from the bound basin if asked
"$PY" - "$E" "$R" "$G" "$LA" "$LB" "$HERE" <<'PY' | tee "$R/lam_check.txt"
import sys, numpy as np
E, R, G, LA, LB, HERE = sys.argv[1:]
sys.path.insert(0, HERE)
import MDAnalysis as mda
from src_orderp import SrcCalc, global_lambda
calc = SrcCalc(f'{G}/conf.gro', f'{G}/ref.gro')
u = mda.Universe(f'{R}/start.gro')
lam0 = global_lambda(calc.compute(u.atoms.positions / 10.0, np.r_[u.dimensions[:3] / 10.0, u.dimensions[3:]]))
if LA == 'auto':
    X = np.loadtxt(f'{E}/cvs_prod.txt'); h = open(f'{E}/cvs_prod.txt').readline().split()[1:]
    t, lam = X[:, 0], X[:, h.index('lam_global')]
    lam = lam[t >= 10000.0]
    la = float(np.round(np.percentile(lam, 95), 3))
    p = np.percentile(lam, [50, 95, 99, 100])
    up = int(((lam[:-1] < la) & (lam[1:] >= la)).sum())
    dt = (t[1] - t[0]) / 1000.0
    print(f'bound basin lam_global (t >= 10 ns, {len(lam)} frames): p50 {p[0]:.3f} p95 {p[1]:.3f} p99 {p[2]:.3f} '
          f'max {p[3]:.3f}')
    print(f'lambda_A = p95 = {la}: {up} upward crossings in {len(lam) * dt:.0f} ns at {dt * 1000:.0f} ps frames '
          f'(a lower bound: fast recrossings are not resolved)')
else:
    la = float(LA)
lb = float(LB)
print(f'start frame lambda = {lam0:.3f}; lambda_A = {la}; lambda_B = {lb}')
assert lam0 < la < lb, 'the start frame must lie below lambda_A < lambda_B'
open(f'{R}/.interfaces', 'w').write(f'{la} {lb}\n')
PY
read LA LB < "$R/.interfaces"; rm "$R/.interfaces"
sed -e "s/@LAMBDA_A@/$LA/; s/@LAMBDA_B@/$LB/; s/@BASIN@/$BS/" "$HERE/aire/infinit_template.toml" > "$R/infretis.toml"
echo "infinit run $R: interfaces [$LA, $LB]"
echo "submit: cd $D && sbatch --export=ALL,RUN=$BS infinit.sbatch"

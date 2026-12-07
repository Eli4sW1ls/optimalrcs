#!/bin/bash
# Summary of an equilibration / production directory:  ./check_equil.sh <workdir>
#   gmx energy averages (T, P, density, volume) per stage, then the main CVs of the free NPT and the production
#   (frames every 100 ps / 500 ps, read as .gro by the numpy-only oa_orderp.py; PY = python with numpy).
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
W="${1:?workdir}"; GMX="${GMX:-gmx}"; PY="${PY:-python3}"
cd "$W"
for s in nvt npt_posre npt_free prod; do
  [ -f $s.edr ] || continue
  echo "== $s"
  printf 'Temperature\nPressure\nDensity\nVolume\n' | "$GMX" energy -f $s.edr -o _energy.xvg 2>/dev/null \
      | grep -E '^(Temperature|Pressure|Density|Volume) ' | awk '{printf "   %-12s %10s  +- %s  drift %s %s\n",$1,$2,$3,$5,$6}'
done
rm -f _energy.xvg
[ -f nvt_start.txt ] && cat nvt_start.txt
for s in npt_free prod; do
  [ -f $s.xtc ] || continue
  dt=100; [ $s = prod ] && dt=500
  echo System | "$GMX" trjconv -f $s.xtc -s $s.tpr -dt $dt -o _frames_$s.gro > /dev/null 2>&1
  echo "== CVs of $s (every $dt ps)"
  "$PY" "$HERE/oa_orderp.py" eval conf.gro _frames_$s.gro --template conf_template.pdb --out cvs_$s.txt && \
  "$PY" - "cvs_$s.txt" <<'PYEOF'
import sys, numpy as np
f = sys.argv[1]; names = open(f).readline().split()[1:]; a = np.atleast_2d(np.loadtxt(f))
print('   %-10s %8s %8s %8s %8s' % ('cv', 'mean', 'min', 'max', 'last'))
for n in ['lambda', 'd_z', 'rho', 'n_deep', 'n_bowl', 'cos_coo', 'cos_br', 'cos_head', 'cos_tors', 'n_contact',
          'n_gap', 'd_n_rim', 'd_n_coo', 'sw_a', 'd_na', 'rim_d1', 'rim_d2']:
    if n not in names:                              # guest-specific columns (G4 / G5)
        continue
    c = a[:, names.index(n)]
    print('   %-10s %8.3f %8.3f %8.3f %8.3f' % (n, c.mean(), c.min(), c.max(), c[-1]))
PYEOF
  rm -f _frames_$s.gro
done
echo "bound basin: lambda (= d_site) < ~0.2 nm, n_deep ~0 (B0) or ~1 (B1), n_contact > 60"

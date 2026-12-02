#!/bin/bash
# GROMACS assembly of c-Src/dasatinib from the prep_system.py output.
# Usage: ./build_gmx.sh <workdir> [box clearance nm, default 1.4] [box type: dodecahedron (default) | cubic]
#   protein.pdb -> pdb2gmx (amber99sb-ildn, TIP3P, HIS by H-bond network) ; + LIG (acpype GAFF2) ; + crystal waters
#   -> rhombic dodecahedron (clearance 1.4 nm: unbound d > 1.8 nm must not meet the periodic image) -> TIP3P -> 0.15 M NaCl
#   -> index groups.  Output in <workdir>: conf.gro topol.top index.ndx posre.itp LIG/ ...
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
W="${1:?workdir}"; D="${2:-1.4}"; BT="${3:-dodecahedron}"
B="$HERE/build"
PY="${PY:-$HOME/anaconda3/envs/test/bin/python}"
command -v gmx >/dev/null || { set +u; source /usr/local/gromacs/bin/GMXRC; set -u; }
[ -f "$B/protein.pdb" ] && [ -f "$B/LIG.acpype/LIG_GMX.itp" ] || { echo "run prep_system.py first"; exit 1; }
mkdir -p "$W"; cd "$W"
mkdir -p LIG; cp "$B/LIG.acpype/LIG_GMX.itp" "$B/LIG.acpype/posre_LIG.itp" "$B/LIG.acpype/LIG_GMX.gro" LIG/
cp "$B/prep_report.json" .

gmx pdb2gmx -f "$B/protein.pdb" -o protein.gro -p topol.top -i posre.itp -ff amber99sb-ildn -water tip3p -ignh \
    > pdb2gmx.log 2>&1 || { tail -30 pdb2gmx.log; exit 1; }
gmx pdb2gmx -f "$B/xtal_water.pdb" -o xwat.gro -p xwat.top -ff amber99sb-ildn -water tip3p \
    > pdb2gmx_wat.log 2>&1 || { tail -30 pdb2gmx_wat.log; exit 1; }
NXW=$(awk '$1=="SOL"{print $2}' xwat.top | tail -1)

"$PY" - "$NXW" <<'PY'
import sys
nxw = int(sys.argv[1])
def body(f):
    L = open(f).read().splitlines(); n = int(L[1]); return L[2:2 + n], L[2 + n]
p, box = body('protein.gro'); l, _ = body('LIG/LIG_GMX.gro'); w, _ = body('xwat.gro')
l = [s[:5] + 'LIG  ' + s[10:] for s in l]
allat = p + l + w
with open('complex.gro', 'w') as fh:
    fh.write('c-Src (3G5D chain B) + dasatinib + crystal waters\n%d\n' % len(allat))
    fh.write('\n'.join(allat) + '\n' + box + '\n')
t = open('topol.top').read()
inc = '#include "amber99sb-ildn.ff/forcefield.itp"\n'
lig = ('\n; dasatinib, GAFF2 / AM1-BCC (acpype); its [ atomtypes ] must precede every [ moleculetype ]\n'
       '#include "LIG/LIG_GMX.itp"\n#ifdef POSRES_LIG\n#include "LIG/posre_LIG.itp"\n#endif\n')
assert inc in t
t = t.replace(inc, inc + lig, 1)
t = t.rstrip('\n') + '\nLIG                 1\nSOL              %d\n' % nxw
open('topol.top', 'w').write(t)
PY

gmx editconf -f complex.gro -o boxed.gro -bt "$BT" -d "$D" -c > editconf.log 2>&1
gmx solvate -cp boxed.gro -cs spc216.gro -p topol.top -o solv.gro > solvate.log 2>&1
printf 'integrator=steep\nnsteps=0\ncutoff-scheme=Verlet\ncoulombtype=PME\nrcoulomb=1.0\nrvdw=1.0\n' > ions.mdp
gmx grompp -f ions.mdp -c solv.gro -p topol.top -o ions.tpr -maxwarn 1 > grompp_ions.log 2>&1 || { tail -30 grompp_ions.log; exit 1; }
echo SOL | gmx genion -s ions.tpr -o conf.gro -p topol.top -pname NA -nname CL -neutral -conc 0.15 > genion.log 2>&1

"$PY" "$HERE/make_index.py" conf.gro index.ndx
rm -f \#*\#
echo "built: $W/conf.gro"

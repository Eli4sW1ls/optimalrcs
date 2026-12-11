#!/bin/bash
# GROMACS assembly of c-Src/dasatinib with the force field of Tiwary et al. 2017: OPLS-AA/L protein (oplsaa.ff of
# GROMACS = Kaminski et al. 2001), TIP4P water, OPLS dasatinib from the Mondal 2014 SI, chain A of 3G5D with the
# engineered Cys345 kept, no crystal waters (they removed them), counter-ions + 0.15 M NaCl.
#
#   ~/anaconda3/envs/mdprep/bin/python prep_system.py --chain A --keep-c345 --skip-acpype --out build_opls
#   ~/anaconda3/envs/test/bin/python opls/make_lig_opls.py           # -> opls/LIG_OPLS/
#   opls/build_opls.sh <workdir> [box clearance nm, default 1.4]
#
# Output in <workdir>: conf.gro topol.top index.ndx posre.itp LIG/ (same layout as build_gmx.sh, so make_index.py,
# src_orderp.py, aire/prep_infinit.sh and make_infretis_input.sh work unchanged), the mdp include of this force
# field as _common.inc, and everything the equilibration needs (mdp/, src_orderp.py, run_equil_opls.sh,
# equil_opls.sbatch): <workdir> is self-contained, copy it to the WS or Aire as is.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; TOP="$(cd "$HERE/.." && pwd)"
W="${1:?workdir}"; D="${2:-1.4}"
B="$TOP/build_opls"; L="$HERE/LIG_OPLS"
PY="${PY:-$HOME/anaconda3/envs/test/bin/python}"
command -v gmx >/dev/null || { set +u; source /usr/local/gromacs/bin/GMXRC; set -u; }
[ -f "$B/protein.pdb" ] || { echo "run prep_system.py --chain A --keep-c345 --skip-acpype --out build_opls first"; exit 1; }
[ -f "$L/LIG_OPLS.itp" ] || { echo "run opls/make_lig_opls.py first"; exit 1; }
mkdir -p "$W"; cd "$W"
mkdir -p LIG; cp "$L/LIG_OPLS.itp" "$L/posre_LIG.itp" "$L/LIG.gro" "$L/name_map.txt" LIG/
cp "$B/prep_report.json" .; cp "$HERE/mdp/_common_opls.inc" _common.inc
mkdir -p mdp; cp "$TOP"/mdp/{em,nvt_posre,npt_posre,npt_relax}.mdp "$HERE/mdp/prod100.mdp" mdp/
cp "$TOP/src_orderp.py" "$HERE/run_equil_opls.sh" "$HERE/equil_opls.sbatch" .

gmx pdb2gmx -f "$B/protein.pdb" -o protein.gro -p topol.top -i posre.itp -ff oplsaa -water tip4p -ignh \
    > pdb2gmx.log 2>&1 || { tail -30 pdb2gmx.log; exit 1; }

"$PY" - <<'PY'
def body(f):
    L = open(f).read().splitlines(); n = int(L[1]); return L[2:2 + n], L[2 + n]
p, box = body('protein.gro'); l, _ = body('LIG/LIG.gro')
allat = p + l
with open('complex.gro', 'w') as fh:
    fh.write('c-Src (3G5D chain A, Cys345) + dasatinib, OPLS-AA/L\n%d\n' % len(allat))
    fh.write('\n'.join(allat) + '\n' + box + '\n')
t = open('topol.top').read()
inc = '#include "oplsaa.ff/forcefield.itp"\n'
lig = ('\n; dasatinib, OPLS (Mondal et al. JCTC 2014 SI; opls/make_lig_opls.py); its [ atomtypes ] must precede every\n'
       '; [ moleculetype ]\n#include "LIG/LIG_OPLS.itp"\n#ifdef POSRES_LIG\n#include "LIG/posre_LIG.itp"\n#endif\n')
assert inc in t
t = t.replace(inc, inc + lig, 1)
t = t.rstrip('\n') + '\nLIG                 1\n'
open('topol.top', 'w').write(t)
PY

gmx editconf -f complex.gro -o boxed.gro -bt dodecahedron -d "$D" -c > editconf.log 2>&1
gmx solvate -cp boxed.gro -cs tip4p.gro -p topol.top -o solv.gro > solvate.log 2>&1
printf 'integrator=steep\nnsteps=0\ncutoff-scheme=Verlet\ncoulombtype=PME\nrcoulomb=1.0\nrvdw=1.0\n' > ions.mdp
gmx grompp -f ions.mdp -c solv.gro -p topol.top -o ions.tpr -maxwarn 1 > grompp_ions.log 2>&1 || { tail -30 grompp_ions.log; exit 1; }
echo SOL | gmx genion -s ions.tpr -o conf.gro -p topol.top -pname NA -nname CL -neutral -conc 0.15 > genion.log 2>&1

"$PY" "$TOP/make_index.py" conf.gro index.ndx
rm -f \#*\#
grep -E "^(Protein|LIG|SOL|NA|CL) " topol.top | tail -5
echo "built: $W/conf.gro"

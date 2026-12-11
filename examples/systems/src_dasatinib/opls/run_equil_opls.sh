#!/bin/bash
# Equilibrate the OPLS-AA/L + TIP4P build (build_opls.sh) and run the 100 ns bound-basin equilibration.
#
#   ./run_equil_opls.sh <workdir> [mdrun flags]     (a copy sits in every build dir; WS: directly; Aire: via
#                                                    equil_opls.sbatch). Uses <workdir>/mdp/ and src_orderp.py.
#
# Stages (restart-safe: a stage is finished when <stage>.done exists; prod continues from prod.cpt). Not the .gro:
# mdrun also writes it when stopped by -maxh or a signal.
#   EM (restrained) -> NVT 200 ps (heavy atoms restrained) -> NPT 1 ns (restrained) -> NPT 2 ns (free, "relax")
#   -> prod: 100 ns NPT, all atoms every 100 ps (opls/mdp/prod100.mdp)
# Then the CV pool + global lambda of every prod frame -> cvs_prod.txt (src_orderp.py, ref = relax.gro).
# Env: MAXH (hours, passed to the prod mdrun; for walltime-limited jobs), PY (python with MDAnalysis), NSTEPS_PROD
# (override, e.g. 5000 for a test).
# Exit: 0 done, 3 prod checkpointed before nsteps (-maxh; run again), 4 stopped by the STOP file, else an error.
set -euo pipefail
W="${1:?workdir}"; shift || true
MDRUN_FLAGS="${*:--ntmpi 1 -ntomp 8 -nb gpu -pme gpu -bonded gpu}"     # no -update gpu: TIP4P virtual sites
PY="${PY:-python}"
command -v gmx >/dev/null || { set +u; source /usr/local/gromacs/bin/GMXRC; set -u; }
cd "$W"
[ -f conf.gro ] && [ -f _common.inc ] && [ -d mdp ] || { echo "no OPLS build in $W (opls/build_opls.sh)"; exit 1; }

stage () {  # name mdp-file input-gro [checkpoint]
  local name=$1 mdp=$2 in=$3 cpt=${4:-}
  cat _common.inc "$mdp" > "$name.mdp"
  [ "$name" = prod ] && [ -n "${NSTEPS_PROD:-}" ] && sed -i "s/^nsteps .*/nsteps = $NSTEPS_PROD/" "$name.mdp"
  gmx grompp -f "$name.mdp" -c "$in" -r "$in" -p topol.top -n index.ndx -o "$name.tpr" ${cpt:+-t $cpt} -maxwarn 1 \
      > "$name.grompp.log" 2>&1 || { tail -30 "$name.grompp.log"; exit 1; }
  run "$name"
}
run () {
  local name=$1 flags="$MDRUN_FLAGS"
  [ "$name" = em ] && flags="$(echo "$MDRUN_FLAGS" | sed 's/-update gpu//; s/-bonded gpu//; s/-pme gpu//')"
  [ "$name" = prod ] && flags="$flags -cpi prod.cpt ${MAXH:+-maxh $MAXH}"
  echo "$(date) $name"
  gmx mdrun -deffnm "$name" $flags >> "$name.mdrun.log" 2>&1 || { tail -30 "$name.mdrun.log"; exit 1; }
  [ -f STOP ] && { echo "$(date) STOP: $name interrupted"; exit 4; }
  if [ "$name" = prod ]; then
    local n s
    n=$(gmx dump -s prod.tpr 2>/dev/null | awk '$1 == "nsteps" && !f {print $3; f = 1}')
    s=$(gmx dump -cp prod.cpt 2>/dev/null | awk '$1 == "step" && !f {print $3; f = 1}')
    [ "${s:-0}" -ge "$n" ] || { echo "$(date) prod at step ${s:-0} of $n (checkpoint prod.cpt): run again"; exit 3; }
  fi
  touch "$name.done"
}

[ -f em.done ]    || stage em    mdp/em.mdp         conf.gro
[ -f nvt.done ]   || stage nvt   mdp/nvt_posre.mdp  em.gro
[ -f npt.done ]   || stage npt   mdp/npt_posre.mdp  nvt.gro   nvt.cpt
[ -f relax.done ] || stage relax mdp/npt_relax.mdp  npt.gro   npt.cpt
if [ ! -f prod.done ]; then
  if [ -f prod.tpr ]; then run prod; else stage prod mdp/prod100.mdp relax.gro relax.cpt; fi
fi

echo "$(date) CVs"
"$PY" -c "import MDAnalysis" 2>/dev/null || { echo "no MDAnalysis in $PY: run the CV step on the WS/laptop"; exit 0; }
"$PY" src_orderp.py eval conf.gro prod.xtc --ref relax.gro --out cvs_prod.txt
"$PY" - <<'PY'
import numpy as np
X = np.atleast_2d(np.loadtxt('cvs_prod.txt')); h = open('cvs_prod.txt').readline().split()[1:]
c = lambda n: X[:, h.index(n)]
print(f'{len(X)} frames, {X[-1, 0] / 1000:.0f} ns')
for n in ['lam_global', 'd', 'd_KE', 'w_KE', 'd_T338', 'w_T338_ins', 'd_M341_N', 'd_M341_O', 'd_E339', 'd_clear',
          'lig_rmsd', 'rmsd_aC', 'rmsd_Ploop', 'rmsd_Aloop']:
    p = np.percentile(c(n), [1, 50, 95, 99, 100])
    print(f'{n:11s} ' + ' '.join(f'{v:7.3f}' for v in p) + '   (p1 p50 p95 p99 max)')
ke = c('d_KE')
print(f'salt bridge K295-E310 closed (d_KE < 0.40 nm): {100 * (ke < 0.40).mean():.0f} % of frames; '
      f'open stretches > 1 ns: {sum(1 for s in np.split(ke, np.where(np.diff(ke > 0.40))[0] + 1) if s[0] > 0.40 and len(s) > 10)}')
PY
echo "$(date) done: $W"

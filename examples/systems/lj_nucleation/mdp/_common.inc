; Physics of Deng, Kang, Xu, Li & Parrinello (PNAS 2026; arXiv:2503.20649, SI S3.4), originally LAMMPS + PLUMED 2.9:
;   LJ argon, cutoff 9 A, tail corrections on energy and pressure, potential not shifted, dt = 10 fs,
;   T = 67 K (0.725 T_m), P = 0.25 kbar; Nose-Hoover 0.1 ps + Parrinello-Rahman 1 ps.
; Here: md-vv everywhere (infretis needs it), V-rescale 0.1 ps + isotropic C-rescale 1 ps (stochastic, no extended
; variables to carry between path segments, correct NPT ensemble).
cutoff-scheme           = Verlet
nstlist                 = 10
pbc                     = xyz
vdwtype                 = cut-off
vdw-modifier            = None          ; plain lj/cut as in LAMMPS (no potential shift)
rvdw                    = 0.9
DispCorr                = EnerPres      ; LAMMPS pair_modify tail yes
coulombtype             = cut-off       ; no charges
rcoulomb                = 0.9
comm-mode               = linear
nstcomm                 = 100

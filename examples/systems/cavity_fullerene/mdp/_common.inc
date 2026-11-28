; shared settings (concatenated into each stage by run_equil.sh)
cutoff-scheme       = Verlet
nstlist             = 20
pbc                 = xyz
coulombtype         = PME
rcoulomb            = 1.2
fourierspacing      = 0.12
vdwtype             = Cut-off
vdw-modifier        = Potential-shift
rvdw                = 1.2
DispCorr            = no          ; inhomogeneous (wall/water/vapour slab): no isotropic correction
; ewald-geometry 3dc would need pbc = xy + walls; plain 3D PME with a 3 nm vapour gap (neutral slab) is standard
constraints         = none        ; TIP4P via SETTLE; the C60 network uses stiff bonds (no H atoms anywhere)

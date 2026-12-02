; common settings: AMBER ff99SB-ILDN + GAFF2 + TIP3P (Amber-style 1.0 nm cut-offs, dispersion correction)
cutoff-scheme   = Verlet
nstlist         = 20
coulombtype     = PME
rcoulomb        = 1.0
vdwtype         = Cut-off
vdw-modifier    = Potential-shift
rvdw            = 1.0
DispCorr        = EnerPres
pbc             = xyz
constraints     = h-bonds
constraint-algorithm = LINCS

; Physics as in the published NVT.mdp (Rizzi et al. 2021 / Debnath & Parrinello 2021, GAFF + RESP + TIP3P)
cutoff-scheme           = Verlet
verlet-buffer-tolerance = 0.0001        ; published value (tight)
nstlist                 = 10
pbc                     = xyz
vdwtype                 = cut-off
rvdw                    = 1.0
DispCorr                = EnerPres
coulombtype             = PME
rcoulomb                = 1.0
pme-order               = 4
fourierspacing          = 0.10
ewald-rtol              = 1e-5
constraints             = all-bonds     ; published value (dt = 2 fs)
constraint-algorithm    = LINCS
lincs-iter              = 2
lincs-order             = 4

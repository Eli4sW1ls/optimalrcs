; common settings: OPLS-AA/L + OPLS dasatinib + TIP4P, as Tiwary et al. 2017 / Mondal et al. 2014 where GROMACS
; 2024 on a GPU allows it: LJ switched off between 0.9 and 1.0 nm (theirs: "switched off at 1.0 nm"), PME with a
; 0.12 nm grid. Their PME order 6 and 1.4 nm real-space cut-off are not available on GPU PME (order 4 only); order 4
; with ewald-rtol 1e-5 at 1.0 nm and a 0.10 nm grid gives the same reciprocal accuracy class. Dispersion correction
; is not stated by them; EnerPres is the OPLS/TIP4P default (density) and changes no forces of the ligand.
cutoff-scheme   = Verlet
nstlist         = 20
coulombtype     = PME
rcoulomb        = 1.0
fourierspacing  = 0.10
pme-order       = 4
ewald-rtol      = 1e-5
vdwtype         = Cut-off
vdw-modifier    = Potential-switch
rvdw-switch     = 0.9
rvdw            = 1.0
DispCorr        = EnerPres
pbc             = xyz
constraints     = h-bonds
constraint-algorithm = LINCS

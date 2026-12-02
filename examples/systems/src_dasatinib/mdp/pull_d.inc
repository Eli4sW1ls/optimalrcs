; constant-velocity pulling along the paper's d (COM distance Hinge_NO - LIG_NN1) to generate initial unbinding
; paths (infretis load paths / exploration of the intermediates).  Append to prod.mdp-like settings, e.g.
;   cat mdp/_common.inc mdp/prod.mdp mdp/pull_d.inc > pull.mdp   (set nsteps ~ 1-2 ns, nstxout-compressed 500)
; Rate 0.5 nm/ns, k 1000 kJ/mol/nm^2: d goes 0.3 -> 2.0 nm in ~3.4 ns.  Pulled paths are NOT dynamical paths: use them
; only as initial guesses that the shooting moves relax (cf. the trypsin infinit / REPPTIS load paths).
pull                    = yes
pull-ngroups            = 2
pull-ncoords            = 1
pull-group1-name        = Hinge_NO
pull-group2-name        = LIG_NN1
pull-pbc-ref-prev-step-com = yes
pull-group1-pbcatom     = 0
pull-coord1-type        = umbrella
pull-coord1-geometry    = distance
pull-coord1-groups      = 1 2
pull-coord1-dim         = Y Y Y
pull-coord1-start       = yes
pull-coord1-rate        = 0.0005      ; nm/ps
pull-coord1-k           = 1000
pull-nstxout            = 500
pull-nstfout            = 500

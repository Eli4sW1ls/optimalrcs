; OPTIONAL: append to nvt_prod.mdp / grompp.mdp for the 'sterically constrained' case of Tiwary et al. 2015
; (ligand COM kept on the pocket axis), plus a flat-bottom ceiling on the ligand height in both cases.
; CavRef = pocket-floor atoms (frozen; COM ~0.01 nm off axis, see geometry.json).
pull                     = yes
pull-ngroups             = 2
pull-ncoords             = 2
pull-group1-name         = CavRef
pull-group2-name         = LIG
pull-nstxout             = 0
pull-nstfout             = 0
; axial: lateral (xy) distance ligand COM - pocket axis, flat-bottom at 0.02 nm
pull-coord1-type         = flat-bottom
pull-coord1-geometry     = distance
pull-coord1-dim          = Y Y N
pull-coord1-groups       = 1 2
pull-coord1-start        = no
pull-coord1-init         = 0.02
pull-coord1-k            = 20000
; ceiling: ligand height above the pocket floor <= 3.0 nm (keeps it away from the slab's periodic underside)
pull-coord2-type         = flat-bottom
pull-coord2-geometry     = direction
pull-coord2-vec          = 0 0 1
pull-coord2-groups       = 1 2
pull-coord2-start        = no
pull-coord2-init         = 3.0
pull-coord2-k            = 5000

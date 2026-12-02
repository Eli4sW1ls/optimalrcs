# gromacs_input: infretis / infinit input for octa-acid OAH-G4

| file | content |
|---|---|
| `conf.g96` | infinit `initial_conf`: bound frame **with velocities**, molecules whole (`gmx_format = "g96"`) |
| `conf.gro` | the same frame; atom names/order for the order parameter (`conf` in `[orderparameter]`) |
| `topol.top`, `posre_MOL.itp`, `posre_CLP.itp` | published GAFF/RESP + TIP3P topology (Rizzi et al. 2021) with 9 Na+ and 3130 waters; the POSRES includes are only active with `-DPOSRES` (not used here) |
| `conf_template.pdb` | host template for the fit in `oa_orderp.py` (`template` in `[orderparameter]`) |
| `grompp.mdp` | `setup/mdp/_common.inc` + `setup/mdp/infretis.mdp`: md-vv, V-rescale 0.1 ps, NVT, published cut-offs/PME/constraints. No `ref-t`: infretis sets it from `temperature`. |

**Origin of the frame.** Built with `setup/build_system.py` (bound pose of the published `b.gro`, dry cavity B0),
equilibrated with `setup/run_equil.sh` (EM, 100 ps NVT and 500 ps NPT with restraints, 2 ns free NPT), then 50 ns of
NVT production (laptop, GROMACS 2024.1).  `conf.g96` is the last production frame (50 ns, from `prod.cpt`).
CVs of this frame: lambda = d_site = 0.028 nm, d_z = 0.606 nm, n_deep = 0.003 (dry cavity), n_contact = 106.

`grompp.mdp` must not contain keys that infretis sets (ref-t, gen-temp, gen_vel/gen-vel, continuation): infretis
matches keys literally and grompp rejects e.g. `gen-vel` + `gen_vel` as doubly defined.

**To replace it** with a frame from the workstation equilibration or production (recommended once
`../equil/bound` has run), with any frame that has velocities (`.cpt`, `.trr`, or `nvt_start.gro`):

    cd ../setup
    PY=/home/software/venvs/rctis/bin/python ./make_tis_conf.sh ../equil/bound/prod.cpt ../equil/bound/prod.tpr ../gromacs_input

The script prints lambda; a bound frame has lambda < 0.15 nm and n_deep ~ 0.

# gromacs_input (LJ argon nucleation, 2916 atoms)

- `conf.g96`: equilibrated supercooled-liquid frame (67 K, 250 bar) with velocities and box; infretis engine input.
- `conf.gro`: the same frame as reference structure.
- `topol.top`: LJ argon, eps = 119.8 K, sigma = 0.3405 nm, m = 39.948 u (Deng et al., PNAS 2026, SI S3.4).
- `grompp.mdp`: `_common.inc` + `infretis.mdp`: md-vv, dt = 10 fs, 0.9 nm cutoff, unshifted LJ + tail corrections
  (`DispCorr = EnerPres`), V-rescale 0.1 ps, isotropic C-rescale 1 ps at 250 bar. infretis adds ref-t, nsteps,
  gen_vel and the output frequencies. Do not add ref-t, gen-temp, gen-vel or continuation here.

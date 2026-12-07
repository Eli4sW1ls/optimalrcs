# LJ argon crystal nucleation (GROMACS, infinit / infRETIS)

This is the system of Deng, Kang, Xu, Li & Parrinello, "The role of fluctuations in the nucleation process", PNAS (2026), doi:10.1073/pnas.2526954123. The open version is arXiv:2503.20649; its SI S2–S3 has the CV definitions and the simulation details. It is set up here for path sampling with λ = n_c, the paper's nucleus size.

![states](figures/lj_3d_states.png)
![n_c](figures/lj_states_nc.png)

**Status (3 Dec 2026):**
- **Built and checked on the laptop, CPU only:**
  - liquid, fcc and hcp references;
  - 10 ns of NPT liquid;
  - a seeded growth run;
  - an infinit smoke test: zero paths, then 2 iterations with interfaces placed and P_cross written.
- **Not done:** no production runs.

## 1. System (paper SI S3.4) and the GROMACS translation

| | paper (LAMMPS + PLUMED 2.9) | here (GROMACS, `mdp/_common.inc`) |
|---|---|---|
| atoms | 2916 | 2916 (fcc 9×9×9, melted) |
| LJ | argon: ε = 119.8 K, σ = 3.405 Å (Rowley et al.) | ε = 0.99607 kJ/mol, σ = 0.3405 nm, m = 39.948 u (`build_system.py`) |
| cutoff | 9 Å, tail corrections on energy and pressure | `rvdw = 0.9`, `vdw-modifier = None` (no shift, as lj/cut), `DispCorr = EnerPres` |
| T, P | 67 K = 0.725 T_m, 0.25 kbar | 67 K, 250 bar |
| thermostat | Nosé–Hoover, 0.1 ps | V-rescale, 0.1 ps |
| barostat | Parrinello–Rahman, 1 ps | C-rescale, isotropic, 1 ps, κ = 1e-4 bar⁻¹ |
| time step | 10 fs (≈ 0.0047 τ) | 10 fs, `md-vv` |

**Why the coupling changed:**
- infretis needs `md-vv`, and GROMACS md-vv does not support Parrinello–Rahman.
- V-rescale and C-rescale sample the same NPT ensemble.
- Both are stochastic and have no extended variables. That suits shooting moves: a path segment restarted from a `.g96` frame loses nothing.
- The paper does not say whether its barostat was isotropic. Isotropic is the safe choice for a liquid in which a crystal grows.

**Unknowns:** the paper does not give the mass, the box or how the liquid was prepared. The mass is taken as argon's 39.948 u; it sets the time scale, not the thermodynamics.

**Checks:**

| check | result |
|---|---|
| liquid, 10 ns NPT | 67.00 K, 249.9 bar, V = 124.54 nm³ (L = 4.99 nm), ρ = 23.41 nm⁻³ = 1.553 g/cm³ (ρ* = 0.92), U = −19 602 kJ/mol |
| fcc, 1 ns NPT | 67.01 K, 250.2 bar, V = 113.87 nm³, ρ_s = 25.61 nm⁻³ = 1.699 g/cm³, U = −22 292 kJ/mol (Δu = 0.92 kJ/mol/atom) |
| per-atom descriptors vs paper Fig. S4 | fcc at 67 K: q̄6 = 0.49 (paper solid peak ≈ 0.50), q6 = 0.51 (≈ 0.54), s_S = −2.01 (≈ −2.0); liquid: q̄6 = 0.18 (≈ 0.20), s_S = −1.63 (≈ −1.55) |
| n_c in the liquid | median 10, 97.5 % below 30, max 77 in 10 ns; paper Fig. S5 puts the liquid at n_c ≈ 15–20 |
| ideal lattices | q4, q6, w4 of fcc and hcp equal the literature values to 4–6 digits |
| fcc / hcp split (w̄4 = 0), crystals at 67 K | fcc: 100 % w̄4 < 0 (−0.149 ± 0.008); hcp: 99.93 % w̄4 ≥ 0 (+0.114 ± 0.020); fcc lower in energy by 0.03 kJ/mol/atom |
| Wigner 3j, Y_lm | 3j(444;000) = √(18/1001); own Y_lm = scipy to 4e-15 |
| pair entropy | matches direct quadrature (mean error 7e-4 k_B, max 3e-3 k_B) |
| OP total energy | equals the GROMACS `Potential`, including the dispersion correction |
| seeded growth | a 350-atom fcc seed (n_c = 247 at t = 0) grows without bias: n_c = 460 at 80 ps, 694 at 100 ps, the whole box (≈ 2870) by 180 ps |

**Density, temperature and rate:**
- **Density in Fig. S13:** the paper's Fig. S13 shows ρ ≈ 1.26 g/cm³ for the liquid. That is a local, interface-analysis density, not the bulk value: LJ at T* = 0.56, P* = 0.60 is at ρ* ≈ 0.92 (1.55 g/cm³).
- **Temperature:** T_m* ≈ 0.77 at P* = 0.6 (the Mastny–de Pablo fit the paper used) gives 0.725 T_m = 67 K. That confirms 250 bar.
- **Expected rate:** the paper reports J ≈ 1.25 × 10³⁰ m⁻³ s⁻¹. In this 124.5 nm³ box that is k_AB ≈ 1.6 × 10⁵ s⁻¹, a mean waiting time of about 6 µs.
  - On a GPU (or even 3 laptop CPU threads, 1 µs/day) brute-force MD of a few independent liquids can reach this. That gives an independent check of the TIS rate: count first-passage times to n_c = 1000.

## 2. Order parameter and CV pool (`lj_orderp.py`, class `LJNucleationCV`)

**λ = n_c**, the largest ten Wolde cluster, as defined in the paper (SI S2.3):
- q6m is taken from neighbours closer than 0.50 nm;
- two neighbours are connected if S_ij > 0.5;
- an atom is crystal-like if it has more than 8 connections;
- the paper finds q(n_c*) = 0.5 at n_c* = 220 ± 20.

n_c is an integer, so infinit uses `lamres = 1`. The alternatives `lam = "n_q6c"` (the largest cluster with q̄6 > 0.325) and `"n_in_q6bar"` are available but untested as λ.

**Column layout:**
- The full column list is in the module docstring: 50 columns.
- They cover:
  - **size:** n_c, the second-largest cluster, the paper's n_q̄6 / n^in / n^out (the R_wall = 1.8 nm sphere is centred on the nucleus), the local density;
  - **global averages:** q̄6, q6, q̄4, s_S;
  - **shape:** R_g, κ², asphericity, interface atoms, convex-hull area and the A/A_sphere ratio;
  - **composition:** q̄6, q̄4 and w̄4 of the nucleus, n_fcc / n_hcp;
  - **shell around the nucleus:** its size, q̄6, s_S, energy and temperature (the prestructured cloud);
  - **energetics:** the per-atom LJ energy of the nucleus and the shell, the total energy, the volume;
  - **the paper's 15 histogram descriptors:** 5-point Gaussian densities of q̄6, q6 and s_S. Their centres are read off Fig. S4; the paper gives no bin values.
- **Extras beyond the paper's committor inputs:** the structural, shell, density, energy and local-temperature columns. These are the variables the nucleation literature links to the committor (Lechner, Dellago & Bolhuis 2011: prestructured cloud and q̄4/w̄4 structure; Beckham & Peters: shape and size).
  - The local temperatures use the trr velocities, which infretis passes with every frame (paper Fig. S14: the interface is hot).

**Not reproduced:**
- **n_α:** the paper gives no formula for α^i.
- **The committor z:** the paper's NN weights are not published.
- **The wall V_wall on n^out:** it only keeps biased runs from crystallising the whole box; unbiased TIS stops paths at λ_B.

**Cost:**
- Each frame needs about 110 ms of one core on the laptop. This was measured while 16 of its 20 threads were busy with the octa-acid infinit, so expect roughly half that on a free workstation core.
- The neighbour search (cKDTree, 0.9 nm) is the floor at about 25 ms. The order parameter, not the MD, sets the cost of a path, hence 0.5 ps frames.

**CLI:**
```bash
python lj_orderp.py eval conf.gro traj.xtc --stride 10 --out cvs.txt   # time + 50 CV columns
python lj_orderp.py timing conf.g96
```

## 3. Interfaces and frame spacing

**λ_A = 30**, from 10 ns of liquid with frames every 1 ps (`liquid_stats.py`):

| λ_A | P(n_c > λ) | upward crossings |
|---|---|---|
| 20 | 0.100 | 58 /ns |
| 25 | 0.047 | 32 /ns |
| **30** | **0.025** | **17 /ns** |
| 40 | 0.0085 | 5.7 /ns |
| 50 | 0.0027 | 2.1 /ns |

- **n_c in the liquid:** median 10, 99th percentile 39, maximum 77 in 10 ns.
- **Correlation time:** the integrated autocorrelation time of n_c is 4 ps.
- **Other liquid CVs:** mean q̄6 = 0.179, mean s_S = −1.640 k_B; the OP's total energy (−19 601 kJ/mol) equals the GROMACS value.
- **Why 30:** the same rule as for octa-acid, about the 98th percentile of the basin.
- **Cost of a higher λ_A:** one interface fewer, but [0⁻] paths would get longer.

- In the infinit smoke test, [0⁻] paths (liquid excursions below 30) were about 37 ps long, and [0⁺] paths 3–4 frames.
- n_c ≈ 30 is still deep in the liquid: the paper's q(n_c) is 0 below about 150.

**λ_B = 1000:**
- This is well past the committed region: the paper's q(n_c) reaches 1 at about 380 (Fig. S10a). A larger λ_B does not change the rate, and paths show the growth up to a 1000-atom crystallite.
- In the seeded run, n_c went from 250 to 500 in about 85 ps and from 500 to 1000 in about 30 ps. Growth speeds up as the surface grows.
- **Finite size:** at n_c = 1000 the crystallite is 34 % of the box. Its radius is about 2.1 nm and it is 36 % interface atoms, in a 4.99 nm box. Its periodic images are about 0.8 nm apart, so the last part of the growth is already box-limited.
- The shape CVs (R_g, κ², hull area) unwrap the cluster around its centre. They stay continuous up to n_c ≈ 1500; beyond that the crystal spans the box. Seed run at n_c = 1039: R_g = 1.76 nm against 1.65 nm for a sphere, κ² = 0.01.
- There is no wall here, so B is absorbing.

**Frame spacing: 0.5 ps (`subcycles = 50`):**
- In the liquid, n_c decorrelates in about 4 ps and changes by about 5–10 per 0.5 ps.
- Paths from the barrier to λ_B take about 100 ps, i.e. about 200 frames.
- Finer frames mostly add order-parameter cost.

**Path cap:** `maxlength = 20000` frames, i.e. 10 ns per path.

## 4. Layout and commands

| file | purpose |
|---|---|
| `build_system.py` | `conf.gro` + `topol.top` for liquid / fcc / hcp |
| `run_equil.sh`, `mdp/` | em → melt (130 K, liquid only) → cool (NPT 67 K) → npt (1 ns) → prod (NPT, `PROD_NS`) |
| `liquid_stats.py` | CV pool along a trajectory (parallel) + λ_A statistics |
| `seed_nucleus.py`, `run_seed.sh`, `mdp/grow.mdp` | fcc seed in the liquid + unbiased growth (state-B configurations) |
| `lj_orderp.py` | order parameter + CV pool for infretis |
| `make_tis_conf.sh`, `make_infretis_input.sh` | assemble `gromacs_input/` + `infinit/` + `staple/` |
| `infinit_template/`, `infretis_template/` | infinit (sh + wf) and StapleTIS templates |
| `vmd_prep.py`, `view_nucleation.vmd` | VMD visualisation (section 5) |
| `plot_states.py` | the two figures above |

**Laptop: build + equilibrate (CPU is enough: 1 µs/day on 3 threads):**
```bash
source /usr/local/gromacs/bin/GMXRC; PY=~/anaconda3/envs/test/bin/python
for l in liquid fcc hcp; do $PY build_system.py runs/$l --lattice $l; done
MDRUN_FLAGS="-ntmpi 1 -ntomp 3 -nb cpu" ./run_equil.sh runs/liquid    # + runs/fcc, runs/hcp
```

**Workstation: infinit (deployed 3 Dec 2026 to `/home/simulations/lj_nucleation`).**
- `setup/` holds this folder and the liquid start files. `gromacs_input/`, `infinit/` and `staple/` were assembled there from the liquid frame at 10 ns, with velocities.
- **Checked there:**
  - grompp with GROMACS 2026.4: no warnings;
  - a 2000-step md-vv / C-rescale run: 67.2 K, 248 bar;
  - speed: **5.1 µs/day on 2 CPU threads**;
  - the order parameter: **35 ms/frame**;
  - the `rctis` infretis imports without the ASE shim.

```bash
ssh root@100.105.195.24
source /home/software/venvs/rctis/bin/activate; source /usr/local/gromacs/bin/GMXRC
cd /home/simulations/lj_nucleation/infinit
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # NOT OMP_NUM_THREADS: mdrun aborts if it differs from -ntomp
tmux new -d -s lj_infinit 'inft infinit -toml infretis.toml 2>&1 | tee infinit.out'
```

**Rebuilding the folders:**
```bash
cd /home/simulations/lj_nucleation/setup
PY=python ./make_infretis_input.sh runs/liquid runs/liquid/prod.trr runs/liquid/prod.tpr .. 10000
```

**Cost per 0.5 ps frame on the workstation:**
- MD is about 8 ms; the order parameter is 35 ms, so 80 % of the time is the order parameter.
- Each worker then advances about 1 µs of path per day.
- `subcycles = 100` (1 ps frames) would almost double that. n_c decorrelates in 4 ps, so 1 ps frames still resolve it.

**Workers: CPU only, no GPU needed:**
- 2916 LJ atoms run at about 1 µs/day on 3 laptop cores that are also running other jobs.
- A GPU adds little at this size, and the order parameter costs more per frame than the MD.
- The templates use 2 workers × `-ntomp 2 -nb cpu -pin off`, plus one core per worker for the order parameter: about 6 threads.
- That fits next to the trypsin infinit on the workstation: 8 × 2 threads at its peak, out of 24.
- When more cores are free: raise `workers` and add `wmdrun` lines. The GPU variant is `-nb gpu`; md-vv cannot use `-update gpu`.

## 5. Visualisation (VMD)

```bash
python vmd_prep.py --path ../infinit/load/17 --stride 2 --out vmd/path17   # one infretis path, in path order
python vmd_prep.py --conf runs/seed/grow.tpr --traj runs/seed/grow.trr --stride 5 --out runs/vmd/seed
vmd -e view_nucleation.vmd -args vmd/path17 [full|slab|nucleus|q6]
```

**`vmd_prep.py`:**
- It applies ONE fixed shift to the whole trajectory, putting the run's largest nucleus (frame with max n_c) at the box centre.
  Re-centring every frame made the box jump whenever the largest cluster switched between small embryos.
- For paths, coordinates are continuous (no wrap jumps; atoms may drift a little outside the box). Plain `--traj` runs are wrapped every frame (`--wrap` forces this for paths too).
- On Windows VMD, set `argv` in a small launcher instead of `-args`: `cd {C:/dir}; set argv {path17 nucleus}; source view_nucleation.vmd`, then `vmd.exe -e launcher.vmd`.
- It stores per-atom classes as VMD `user` and q̄6 as `user2`:

| class | colour |
|---|---|
| liquid | grey glass |
| crystal-like outside the nucleus | orange |
| shell | aqua |
| nucleus, fcc-like | blue |
| nucleus, hcp-like | red |

**`view_nucleation.vmd` styles:**
- `full`: everything;
- `slab`: a 1 nm cross-section through the nucleus, looking down z;
- `nucleus`: the liquid hidden;
- `q6`: atoms coloured by q̄6.

**Title line:** shows t, n_c, n_fcc / n_hcp, κ² and the path direction. Backward segments of a path are shown as recorded; their velocities are reversed.

**At the VMD prompt:**
- `style slab` switches style;
- `snap out.tga` renders the current frame.

**Headless render:**
```bash
vmd -dispdev text -e view_nucleation.vmd -args runs/vmd/seed slab render 16 B_slab.tga
```

**Figures** (`figures/`, made from `runs/vmd/liquid` frame 14 and `runs/vmd/seed` frames 16 and last):
```bash
R=/tmp/renders; mkdir -p $R
r() { vmd -dispdev text -e view_nucleation.vmd -args $1 $2 render $3 $R/$4.tga; }
r runs/vmd/liquid full 14 A_full; r runs/vmd/liquid slab 14 A_slab
r runs/vmd/seed full 16 B_full; r runs/vmd/seed slab 16 B_slab; r runs/vmd/seed nucleus 16 B_nuc; r runs/vmd/seed full last C_full
python plot_states.py --renders $R
```

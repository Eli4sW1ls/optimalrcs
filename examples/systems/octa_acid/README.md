# Octa-acid host–guest unbinding: OAH–G4 (GROMACS)

This is the host–guest application from [docs/biological_applications.md](../../../docs/biological_applications.md) §7. The host is a deep cavity with one portal. Unbinding is slow, and the intermediates are labelled by the number of waters in the cavity.

![bound complex](figures/oa_3d_bound.png)

**Status (1 Dec 2026):**
- **Checks passed:** topology, charges and parameters; equilibration on the laptop; GROMACS 2026.4 on the workstation.
- **Deployed:** the workstation copy is in `root@100.105.195.24:/home/simulations/octa_acid` (layout in "Workstation").
- **Workstation venv:** `rctis` has psutil and MDAnalysis.

## 1. Why OAH–G4 (sources and reasoning)

**Choice.** The aim was the octa-acid pair with the highest barrier and the longest unbinding time. The source used is Debnath & Parrinello [1], Table 2. They computed unbinding rates for all 12 SAMPL5 octa-acid pairs, with the force field and inputs of Rizzi et al. [2]. OAH–G4 has the longest residence time:

| pair | k_off (s⁻¹) [1] | residence time 1/k_off | note in [1] |
|---|---|---|---|
| **OAH–G4** | **1.2 × 10²** | **8.3 ms** | B0, B1, I1, I2 all very stable; no up- or downhill moves without bias |
| OAH–G6 | 3.0 × 10² | 3.4 ms | poor exponential fit (KS p = 0.002), so a less reliable rate |
| OAMe–G2 | 4.9 × 10² | 2.0 ms | water-labelled intermediates with high barriers |
| OAMe–G4 | 2.4 × 10⁶ | 0.4 µs | fastest; water plays no role |

**Mechanism [1, 2].**
- Unbinding goes through intermediates labelled by the number of cavity waters. The bound states are B0 (dry) and B1 (one water); the intermediates are I1, I2, …
- For OAH–G4 these states don't interconvert in unbiased MD. [1] attributes this to the bulky guest trapping water in the wide host.
- [2] shows that water acts non-locally: V4/V5 near the portal matter in the bound state, L4/V1/V2 when unbound.
- So OAH–G4 has a slow (ms), multi-step unbinding with a known hidden variable, the cavity water. That is what the water-CV ablation test of the protocol needs.

**Experimental reference [3]:**
- **Binding free energy:** OAH–G4 was measured by ITC, with K_a = (7.43 ± 0.04) × 10⁶ M⁻¹ and ΔG° = −9.37 kcal/mol. Conditions were 50 mM sodium phosphate buffer, pH 11.5, 298 K. The same value appears in [1], Table 1.
- **Rates:** there is no measured k_off or k_on. [1] states that no other rate calculation exists.
- **Comparison:** the only kinetic reference is the computed k_off of [1], with the same force field.

**Guest and host [3, 4] and the topology:**
- **G4:** an adamantane carboxylate with a bromine, charge −1 [4]. [4] says G1, G2, G4 and G6 carry a carboxylate, and G4 is the adamantane guest "which contains bromide".
  - The name 4-bromoadamantane-1-carboxylate comes from the published topology. It contains C₁₁H₁₄BrO₂⁻ with three rings. Its bond graph puts the carboxylate on a bridgehead carbon and Br on a CH carbon three bonds away (the 4-position).
  - Neither [3] nor [4] gives the Br position or the cis/trans isomer in the text; the structures are only in figures. The isomer is whatever the published coordinates contain.
- **OAH:** the octa-acid with all 8 carboxylic acids deprotonated (−8): four benzoates at the upper rim and four propionates at the bottom [3, 4]. At pH 11.3–11.5 all carboxylic groups are charged [4], so −8 is right for the experiment.

## 2. Verification of the prepared system

| check | result | how |
|---|---|---|
| topology = published | **identical** | My `topol.top` adds only POSRES includes and molecule counts. Single-point energies of the published `b.gro` agree to all printed digits in every term: angle 466.524, proper dihedrals 544.593, LJ-14 383.065, Coulomb (SR) −105 752, PME 599.768, potential −91 190.0 kJ/mol (`gmx mdrun -rerun`). |
| published `topol.top` = what they simulated | **identical** | `gmx dump` of their `topol.tpr` against a `.tpr` from their `topol.top`: all 235 parameter sets and all per-atom types, masses and charges agree. The run settings match too (PME, 1.0 nm cut-offs, DispCorr EnerPres, all-bonds LINCS, verlet-buffer-tolerance 1e-4). |
| charges | guest −1, host −8, 9 Na⁺, total 0 | sum over the topology; grompp reports no net charge |
| force field | GAFF + RESP, TIP3P, Na⁺ (AMBER-style fudgeQQ 0.8333, fudgeLJ 0.5) | topology header ([2], converted with ParmEd) |
| protonation | host −8 | matches the experimental pH [3, 4] |
| bound pose | published `b.gro`, dry cavity (B0) | `n_deep` = 0.003 |
| cavity water | `gmx solvate` puts one water into the empty deep cavity under the guest; the build removes it | otherwise the run starts and stays in B1 (`n_deep` = 1.0 for 1 ns; seen in a first build) |
| GROMACS 2026.4 (workstation) | all stages pass grompp with 0 warnings; EM, NVT and md-vv run | CPU-only smoke test in `/tmp`, removed afterwards |
| equilibration (laptop, GROMACS 2024.1) | 300.0 K; 7 ± 7 bar; 1004.7 kg/m³; volume drift −0.007 nm³ over the free 2 ns; no LINCS warnings | `check_equil.sh` |

**Deviations from the published setup, and why:**
- **Box:** a rhombic dodecahedron with 1.6 nm clearance (3130 waters, 5.2 nm between images of the host) instead of a 4.04 nm cube (2100 waters).
  - The published runs used metadynamics with a funnel restraint and a wall at d_z = 1.8 nm, which keep the guest close to the host.
  - Unbiased path sampling has no restraint, so an unbound guest must not feel the host's periodic images.
  - `build_system.py --box original` reproduces the published box.
- **Ions:** Na⁺ counter-ions only, as in [1, 2]. The experiment used 10–50 mM sodium phosphate [3].
- **Thermostat:** one V-rescale group (`System`) instead of three, still with τ = 0.1 ps, 300 K.

## 3. Equilibration procedure (`run_equil.sh`)

| stage | length | ensemble | restraints | purpose |
|---|---|---|---|---|
| `em` | ≤ 20 000 steps | steepest descent | host + guest heavy atoms, 1000 kJ mol⁻¹ nm⁻² | remove contacts of the new water |
| `nvt` | 100 ps | NVT, V-rescale 0.1 ps | same | relax the water around the complex |
| `npt_posre` | 500 ps | NPT, C-rescale 2 ps | same (refcoord-scaling com) | density with the complex held |
| `npt_free` | 2 ns | NPT | none | equilibrate; positions + velocities every 10 ps |
| `nvt_start.gro` | — | — | — | the `npt_free` frame whose volume is closest to the mean of the last 1 ns |
| `prod` | `PROD_NS` (default 100 ns) | NVT, as published | none | bound basin (λ_A, B0/B1, orientations) or unbound run (binding) |

`check_equil.sh <dir>` prints temperature, pressure, density and volume (mean, error, drift) per stage, plus the main CVs of the free NPT and the production. It uses only `gmx` and `oa_orderp.py`, reading `.gro` frames.

## 4. Order parameter and CV pool (`oa_orderp.py`)

Every frame is fitted onto the 40-atom host template (`conf_template.pdb`, from [2]). In this host frame:
- z is the host axis;
- the origin is v1 at the cavity bottom;
- the virtual points v1–v8 lie on the axis, 0.25 nm apart.

Host heavy atoms span z = −0.58 to 0.62 nm, with the rim at about 0.6 nm.

**λ (column 0) is `d_site`:** the distance of the guest carbon centre from the bound site (on the axis at z = 0.58 nm).
- In the bound basin it is 0.01–0.10 nm; when the guest is outside the portal it is about 0.5 nm.
- Why not `d_z` (the published `cyl.z`): it is only meaningful with the funnel restraint. Without one, a guest lying beside the host's outer wall has a small `d_z` and would be counted as bound.
- `lam = "d_z"` in the toml switches back to the published definition.

| columns | CVs |
|---|---|
| 0 | `lambda` (= `d_site` or `d_z`) |
| 1–3 | `d_z`, `rho` (distance from the axis), `d_site` |
| 4–6 | orientation: `cos_coo` (cage → carboxylate vs axis), `cos_br` (cage → Br vs axis), `cos_ang` (the published one) |
| 7–18 | the published water descriptors [2]: `L1`–`L4` (water around guest atoms 2, 3, 11, 14), `V1`–`V8` (water around the axis points) |
| 19–22 | `n_deep` (waters in the deep cavity under the guest: B0 = 0, B1 = 1), `n_bowl` (waters in the whole bowl), `n_contact` (guest–host heavy-atom contacts), `d_com` |
| 23–30 | **raw coordinates in the host frame:** guest centre `g_x`, `g_y` (z = `d_z`); Br `br_x/y/z`; carboxyl C `cc_x/y/z` |
| 31 | `z_wdeep`: height of the deepest water in the bowl (0.8 when none) |
| 32–35 | solvation and ions: `n_hyd` (guest hydration), `n_hyd_coo` (waters H-bonded to the carboxylate, about 5 when bound), `d_na` (nearest Na⁺ to the carboxylate), `n_na_rim` (Na⁺ at the rim carboxylates) |
| 36–38 | host shape: `rim_d1`, `rim_d2` (the two portal diameters, about 1.85 nm); `host_rmsd` (deformation) |

Tests:
- **Reproduces the MDAnalysis version** on all published descriptors to 3.5 × 10⁻⁵.
- **Image-invariant:** randomly shifting every atom by lattice vectors changes nothing (< 10⁻¹²).
- **Exact for the dodecahedron box:** the minimum image is exact for any triclinic box.
- **Fast:** the minimum image uses MDAnalysis' C `minimize_vectors` when MDAnalysis is installed: 1.5 ms per frame on the laptop and 2.2 ms on the workstation (`rctis` venv, MDAnalysis 2.11). Without MDAnalysis it falls back to numpy: 3.1 and 4.3 ms. The two paths agree to 3 × 10⁻⁶. Single precision in MDAnalysis changes λ by < 10⁻⁶ nm.
- **Box format:** infretis passes the box as `xx yy zz xy xz yx yz zx zy`, from both `.trr` and `.g96` frames. That is the GROMACS order `oa_orderp.box_matrix` expects.

## 5. Workstation (`root@100.105.195.24:/home/simulations/octa_acid`)

```
octa_acid/
  oa_orderp.py            order parameter (module of the toml files; uses MDAnalysis if installed)
  setup/                  this folder: scripts, mdp/, source/ (published inputs), figures/
  equil/bound/            freshly built bound system (9,611 atoms): run the equilibration here
  equil/unbound/          freshly built unbound system (13,427 atoms)
  gromacs_input/          infretis/infinit input from the laptop equilibration (frame at 1720 ps, with velocities)
  infinit/infretis.toml   infinit, plain infRETIS (sh + wf), interfaces [0.12, 2.00] nm in d_site
```

**Dependency (done 1 Dec 2026):** infretis 2026.1.1 imports `psutil` for profiling but does not declare it. It is now installed in `/home/software/venvs/rctis`, together with MDAnalysis 2.11. On a fresh venv:

```bash
/home/software/venvs/rctis/bin/pip install psutil
```

**Equilibration and production** (GPU; the laptop RTX 2000 Ada ran 550–640 ns/day, so the 2.6 ns of equilibration took 7 min there; the RTX 4080 should be faster):

```bash
source /usr/local/gromacs/bin/GMXRC
cd /home/simulations/octa_acid/setup
export MDRUN_FLAGS="-ntmpi 1 -ntomp 8 -nb gpu -pme gpu -bonded gpu -update gpu -pin on"
PROD_NS=200 nohup ./run_equil.sh ../equil/bound   > ../equil/bound.out   2>&1 &
PROD_NS=200 nohup ./run_equil.sh ../equil/unbound > ../equil/unbound.out 2>&1 &
PY=/home/software/venvs/rctis/bin/python ./check_equil.sh ../equil/bound      # any time
```

- **Two runs on one GPU:** add `-pinoffset 0` / `-pinoffset 8` to the two `MDRUN_FLAGS`.
- **Restarting:** an interrupted stage continues from its checkpoint when the script is started again.

**infinit** (initial paths, plain infRETIS):

```bash
source /home/software/venvs/rctis/bin/activate; source /usr/local/gromacs/bin/GMXRC
cd /home/simulations/octa_acid/infinit
nohup inft infinit -toml infretis.toml > infinit.out 2>&1 &
```

- **Workers:** 4 workers share the GPU with `-nb gpu -pme gpu -bonded gpu`. md-vv cannot update on the GPU, so there is no `-update gpu` there.
- **λ_A = 0.12 nm** (~98th percentile of `d_site` in B0; B1 has the same distribution). The first infinit with 0.15 nm (99.9th percentile) gave [0⁻] paths of 0.12–1.25 ns. Crossings counted in those paths at 0.1 ps give ~40 ps at 0.12 nm. The rate doesn't depend on λ_A as long as it lies inside the bound basin. The two-water intermediate (`n_bowl` = 2, `d_site` 0.11–0.31 nm) lies mostly above λ_A.
- **λ_B = 2.00 nm:** the guest is fully hydrated there (37–40 waters within 0.5 nm, against 17 at 1.5 nm, where it still shares the host's water shell). It has no host contacts beyond 1.4 nm. That is ~0.6 nm inside the TIS box's Wigner–Seitz cell. In the unbound run the guest came back below 2.0 nm 65 times; 2 of those touched the host and 1 bound (corrected 2 Dec 2026 after fixing the guest-imaging bug in oa_orderp.py).
- **subcycles = 100 (0.2 ps per frame).** The engine writes x+v and energies every `subcycles` steps.
  - At 10 fs output, `d_site` decorrelates in 1–4 ps (B0) and 0.5–1 ps (intermediate).
  - 0.1 and 0.2 ps frames see the same λ_A crossings. 0.5 ps frames miss 44% of them.
  - MD speed is the same from 25 to 500. Disk use is about 1.1 GB per ns of path at 100.
  - `maxlength = 25000` frames (5 ns). StapleTIS uses the same subcycles.
- **Smoke test (laptop, 1 worker, 7 min):**
  - [0⁻]/[0⁺] paths generated and infinit step 0 running.
  - [0⁻] paths 270 ps–1 ns (0.3–1.2 GB each). This is the residence time below λ_A.
  - [0⁺] paths 3–5 frames.
- **infinit needs `keep_maxop_trajs = true`** together with `delete_old = true` (it asserts this).
- **Start frame:** `gromacs_input/conf.g96` is the last frame of the 50 ns bound production (λ = 0.028 nm, B0, 106 contacts).
- **After infinit:** `setup/infretis_template/infretis.toml` is the StapleTIS template.

**What the two MD runs are for:**
- **`equil/bound`** gives:
  - the λ distribution of the bound state (λ_A);
  - whether B0 stays dry or switches to B1;
  - how the guest turns in the cavity (Br up or down; seen within 2 ns).

  No unbinding is expected (8 ms).
- **`equil/unbound`** has the guest in solution, at about 12 mM in that box.
  - With [1]'s k_off and ΔG° from [3], k_on = k_off/K_d ≈ 8 × 10⁸ M⁻¹ s⁻¹. The first binding event may then come within roughly 100 ns (a rough estimate).
  - Binding trajectories, reversed in time, are valid unbinding paths.
  - The same run tests λ_B.

## 6. Files

| file | what |
|---|---|
| `fetch_inputs.sh` | downloads the published inputs [2] (PLUMED-NEST plumID:20.025; GitHub `valeriorizzi/Deep-LDA_LigandBinding_SAMPL5`) into `source/`. The archive has no license file, so it is fetched, not committed. |
| `build_system.py` | bound or unbound start; dodecahedron (default) or the published box; removes the solvate cavity water; writes POSRES itps and `index.ndx` |
| `mdp/` | `_common.inc` (the published physics), `em`, `nvt_posre`, `npt_posre`, `npt_free`, `prod`, `infretis` |
| `run_equil.sh`, `check_equil.sh` | the procedure of §3 and its check |
| `make_tis_conf.sh` | `conf.g96` (with velocities) + `conf.gro` from any frame; prints λ |
| `make_infretis_input.sh` | assembles the whole simulation folder (§5 layout) from a frame |
| `oa_orderp.py` | §4 |
| `infinit_template/`, `infretis_template/` | infinit toml (plain infRETIS) and StapleTIS toml |
| `render_3d.py` | labelled PyMOL images in `figures/` |
| `plot_equil.py` | stability plots: `figures/equil_<run>.png` (energies), `figures/cvs_prod.png` (production CVs) |
| `check_a_mixing.py` | water states (B0 / B1 / two-water I) at the start and end of every path, per infinit iteration and ensemble group; shows whether B1 reaches [0⁻] |

## 7. Path sampling notes

- **Hidden variable:** cavity water (`n_deep`, `n_bowl`, `V*`, `z_wdeep`). B0/B1 and I1/I2 differ in water at almost the same guest position. That is the "hidden barrier at constant λ" case.
  - An NPNEq-trained λ should separate these states.
  - For the first passes, interfaces must lie inside the water-labelled intermediates (see `../src_dasatinib/README.md`, conditions 1–2).
- **One portal:** no parallel exit channels are expected. The guest leaves along the axis, and `g_x`/`g_y` and `rho` show any sideways route.
- **Ablation test:** fit the committor with the full pool, then without the water CVs, then without water but with histories.

## Sources

1. Debnath & Parrinello, Computing rates and understanding unbinding mechanism in host–guest systems, [arXiv:2111.07300](https://arxiv.org/abs/2111.07300): Table 2 rates; Table 1 for the four main systems; GAFF + RESP, TIP3P, GROMACS 2020.4 + PLUMED 2.7.
2. Rizzi, Bonati, Ansari & Parrinello, The role of water in host–guest interaction, *Nat. Commun.* 12, 93 (2021), [PMC7782548](https://pmc.ncbi.nlm.nih.gov/articles/PMC7782548). Inputs: [PLUMED-NEST 20.025](https://www.plumed-nest.org/eggs/20/025/), [GitHub archive](https://github.com/valeriorizzi/Deep-LDA_LigandBinding_SAMPL5).
3. Yin et al., Overview of the SAMPL5 host–guest challenge, *J. Comput. Aided Mol. Des.* 31, 1 (2017), [PMC5241188](https://pmc.ncbi.nlm.nih.gov/articles/PMC5241188): Table 1 (OAH–G4 ITC, −9.37 kcal/mol); buffers and pH; host charges −8.
4. Caldararu et al., SAMPL5 octa-acid binding with DFT/DLPNO, *J. Comput. Aided Mol. Des.* (2017), [PMC5239813](https://pmc.ncbi.nlm.nih.gov/articles/PMC5239813): guest functional groups (G4 adamantane, contains Br, carboxylate); host charge −8 at pH 11.3–11.5.

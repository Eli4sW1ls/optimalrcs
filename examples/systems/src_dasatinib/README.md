# c-Src kinase – dasatinib unbinding (GROMACS)

The cancer-target application from [docs/biological_applications.md](../../../docs/biological_applications.md) §4b/§7.

- **Drug:** dasatinib is a clinical Src/BCR-ABL inhibitor (CML, Ph+ ALL).
- **Exit:** Tiwary et al. describe ordered metastable intermediates inside the pocket (states 1 → 2 → 3), but the **final exit step branches**. States 3, 4 and 5 all lead to the unbound state 6. After leaving the pocket, the drug diffuses over a network of protein surface sites in run-dependent directions (their Fig. 4). Parallel channels are therefore *not* excluded; see condition 4 under "Path sampling plan".
- **Mechanism hypothesis:** the only mechanism comes from infrequent metadynamics along a hand-picked (d, w) CV pair (Tiwary, Mondal & Berne, *Sci. Adv.* 3, e1700014, 2017). It says a water molecule entering the K295–E310 salt bridge is the "switch".
- **Gap:** the hypothesis has never been tested with a committor, which is the gap this system fills.

## Why this system: relevance and use

### Biological and clinical relevance
- **The target.** c-Src is the founding member of the Src-family tyrosine kinases.
  - Its viral form v-Src (Rous sarcoma virus) was the first oncogene identified, and its cellular origin was the basis of the 1989 Nobel Prize (Bishop & Varmus).
  - c-Src is overexpressed or hyperactive in many solid tumours (colon, breast, prostate, pancreas), where it drives invasion and metastasis rather than proliferation alone.
- **The drug.** Dasatinib (Sprycel) is approved for chronic myeloid leukaemia (CML) and Philadelphia-chromosome-positive acute lymphoblastic leukaemia (Ph+ ALL).
  - It was approved in 2006 for imatinib-resistant or -intolerant patients and later as first-line therapy.
  - It is a multi-kinase inhibitor: BCR-ABL, the Src family (SRC, LCK, YES, FYN), c-KIT, PDGFRβ and EPHA2.
  - It binds the active kinase (DFG-in, type I), whereas imatinib binds DFG-out. That is one reason it works against many imatinib-resistant BCR-ABL mutants.
  - Its Src activity motivated trials in solid tumours.
- **Resistance link.** The step in the proposed mechanism where water breaks the T338 H-bond (state 2 → 3) involves the **gatekeeper** residue.
  - Src T338 is the equivalent of ABL **T315**. The T315I mutation makes BCR-ABL resistant to imatinib, nilotinib and dasatinib.
  - The crystal structure used here (3G5D) comes from a study designing compounds to overcome the Src T338M gatekeeper mutation.
  - A committor analysis that says whether the T338 contact is kinetically decisive therefore speaks directly to a clinical resistance mechanism. The same set-up can be rerun with a T338I/M mutant.
- **Why kinetics matters.** Drug–target residence time (1/k_off) often predicts in vivo efficacy better than affinity does (Copeland et al. 2006). Kinase inhibitors are the largest class where this is pursued. A transferable, mechanism-resolving way to compute and explain k_off is therefore directly useful to drug design.
- **Transferability.** The K295–E310 salt bridge (β3 lysine, αC glutamate), the αC helix, the hinge, the gatekeeper and the DFG motif are conserved across the ~500 human kinases. CVs and mechanistic conclusions found here carry over to other kinase–inhibitor pairs, ABL–imatinib included.

### Why it is a good validation case for the committor protocol
| requirement | c-Src–dasatinib |
|---|---|
| biologically and clinically relevant | approved anticancer drug, conserved kinase pocket, resistance link through the gatekeeper |
| few parallel channels (StapleTIS weak spot) | ordered intermediates inside the pocket (states 1 → 2 → 3). Branching occurs in the final exit (3/4/5 → 6) and in the surface diffusion after it. The paper does not say whether all 12 runs visited the states in the same order, and does not characterize exit directions from the pocket. |
| a published, *testable* mechanism | "a water entering the K295–E310 salt bridge is the switch", from biased dynamics along two hand-chosen CVs. It has never been checked with a committor. |
| known candidate CVs, including a hidden one | the water CVs (`w_KE`, `w_T338`, `w_TB`) are exactly the kind of variable that is usually missing. They make the clean ablation test: drop the waters, then recover with histories. |
| reference kinetics | τ = 21 ± 10 s (Tiwary 2017); experiment 18–900 s |
| structure | crystal structure with the drug bound (3G5D, 2.2 Å) |

### What it adds over the other applications
- **Trypsin–benzamidine** tests parallel channels.
- **5-ALA / host–guest** test a single barrier.
- **Src–dasatinib** tests a **multi-step mechanism with long-lived intermediates**: sequential inside the pocket, possibly branched at the exit. This is the regime where a single TIS run fails and the state-to-state chain (see "Path sampling plan") has to carry the result.
- It also checks whether the committor protocol can tell a *water* trigger from a *protein* trigger (αC rotation) at the same step. That question appears throughout kinase pharmacology.

### Use in the protocol (summary)
1. Fit the per-step committor for the water switch (1 → 2) with the full CV pool. This gives the mechanism and tests the hypothesis.
2. Ablate the water CVs, then add histories. This is the protocol claim: histories recover a missing CV.
3. Run the remaining steps and combine them through the Markov chain. This gives k_off for comparison with metadynamics and experiment.
4. Optional: repeat with the T338I/M mutant. This tests the resistance link and whether the protocol transfers.

## Files

| file | what |
|---|---|
| `prep_system.py` | PDB 3G5D → chain B. Builds the missing loops (pdbfixer) and reverts C345S. Keeps the crystal waters. Parameterizes dasatinib with GAFF2 / AM1-BCC (acpype). Run in the `mdprep` conda env. |
| `build/` | Output of `prep_system.py`: `protein.pdb`, `xtal_water.pdb`, `LIG.acpype/`, `prep_report.json`. |
| `build_gmx.sh` | pdb2gmx (amber99sb-ildn, TIP3P) + ligand + crystal waters → rhombic dodecahedron (1.4 nm) → TIP3P → 0.15 M NaCl → `index.ndx`. |
| `make_index.py` | Index groups: thermostat groups plus the pull groups `Hinge_NO` / `LIG_NN1` (the paper's d). |
| `run_equil.sh` | EM → NVT 200 ps (restrained) → NPT 1 ns (restrained) → NPT 2 ns (free) → bound-basin production 20 ns (`STOP_AFTER=relax` skips the production). |
| `mdp/` | `_common.inc` (PME, 1.0 nm, h-bonds), stage mdps, `infretis.mdp` (md-vv, as the trypsin runs), `pull_d.inc` (constant-velocity pulling along d for initial paths). |
| `src_orderp.py` | Order parameter + 23-column CV pool (class `SrcDasatinibCV`; CLI `eval`). |
| `plot_trajectory.py` | Analysis figures of the equilibration + production run → `figures/src_timeseries.png`, `src_water_bridge.png`, `src_rmsf.png` (test env). |
| `render_3d.py` | Labelled PyMOL images → `figures/src_3d_overview.png`, `src_3d_pocket.png`, `src_3d_box.png` (`pymol -cq render_3d.py`). |
| `make_infretis_input.sh`, `infretis_template/` | Assemble `gromacs_input/` + a StapleTIS `infretis.toml` from an equilibrated run. |

## Quick start

```bash
E=~/anaconda3/envs/mdprep/bin            # ambertools, acpype, pdbfixer, openmm, rdkit, openbabel
PATH=$E:$PATH $E/python prep_system.py    # -> build/  (about 3 min, mostly AM1-BCC)
./run_equil.sh runs/equil1                # build_gmx.sh + equilibration; long: wrap in systemd-run --user + screen
python src_orderp.py eval runs/equil1/conf.gro runs/equil1/prod.xtc --ref runs/equil1/relax.gro --out cvs.txt
./make_infretis_input.sh runs/equil1 runs/tis1
```

Use `prep_system.py --lig-charge 1` for the protonated piperazine.

## Choices and differences from Tiwary et al. 2017

| | Tiwary 2017 | here | why |
|---|---|---|---|
| structure | 3G5D (chain and loops not stated) | **chain B**, residues 258–533. Missing P-loop 277–279, β3–αC 299–301 and A-loop 411–423 built with pdbfixer | chain B lacks 3 instead of 5 β3–αC residues. The built loops are ≥ 7.7 Å from the ligand. |
| construct | not stated | engineered **C345S reverted** to wild type | wild type. S345 sits next to the hinge (E339–S345). |
| force field | OPLS-AA + TIP4P (their check runs: ff99SB*-ILDN + GAFF/AM1-BCC) | **amber99sb-ildn + GAFF2/AM1-BCC + TIP3P** | ships with GROMACS and is the family of their own validation runs. No CGenFF/OPLS ligand tool is available here. |
| dasatinib charge | not stated | **neutral** (option `--lig-charge 1`) | piperazine N4 pKa ≈ 6.8 → about 20 % protonated at pH 7.4. It points into the solvent. |
| waters | not stated | **107 crystal waters kept** (4 that clash were dropped) | buried pocket waters fill slowly from bulk, and the proposed mechanism is a water switch. |
| box | 50,411 atoms, NVT 300 K | **54,092 atoms**, rhombic dodecahedron, 1.4 nm clearance, NPT 300 K / 1 bar for equilibration and infretis | the unbound threshold d > 1.8 nm must stay clear of the periodic image. NPT matches the trypsin set-up. |
| numbering | shifted: Thr74/Glu75/Met77/Glu46/Asp140 | chicken c-Src: **T338/E339/M341/E310/D404** (offset 264) | their "Lys36" does not map onto K295 with that offset. The kinase-conserved salt bridge is K295(β3)–E310(αC), and that is what is used here. |

The paper's own d variable uses atom names that match 3G5D exactly (ligand `N`, `N1` and Met341 `N`, `O`). In the crystal pose those are the two hinge H-bonds: M341 N···N1 = 3.2 Å and M341 O···N = 2.7 Å. The shielded T338 OG1···N2 (amide) H-bond is 3.1 Å.

## CV pool (`src_orderp.py`)

The module docstring has the definitions. Grouped by the intermediates they track:

- **Order parameter (column 0):** `d`, the paper's hinge distance. Bound ≈ 0.30–0.35 nm; unbound > 1.8 nm.
- **State 1 → 2** (salt bridge breaks and becomes water-mediated, αC rotates out):
  - `d_KE`, `w_KE` (waters H-bonded to both K295 NZ and E310 O);
  - `d_aC`, `rmsd_aC`.
- **State 2 → 3** (water breaks the shielded T338 H-bond): `d_T338`, `w_T338`.
- **States 4 / 5** (the hinge contacts break): `d_M341_N`, `d_M341_O`, `d_E339`.
- **Global:**
  - `w_TB` (the paper's w; truncated at 1.2 nm, see the docstring);
  - `w_site`, `w_lig`, `n_contact`;
  - `rel_x/y/z` (ligand COM in a pocket frame built on M341/K295/D404 Cα);
  - `lig_rmsd`, `cos_tilt`.
- **Protein conformation:** `rmsd_Ploop`, `rmsd_Aloop`, `d_Ploop`, `d_DFG`. The paper reports DFG-in throughout and a floppy A-loop. The A-loop RMSD is relative to a modelled loop.

**Note on `w_KE`:** a water H-bonded to both partners is already present about half the time while the salt bridge is intact (NVT: `w_KE` 0.4–1.4 at `d_KE` ≈ 0.27 nm). The "inserted water" of the paper is the combination `d_KE` > 0.4 nm **and** `w_KE` ≥ 1. Let the committor fit decide; don't threshold by hand.

**Checks:**
- Orthorhombic and triclinic boxes give identical values.
- So does a configuration with every atom moved to a random periodic image (max deviation 6e-6).
- Cost: 6.6 ms per frame (54k atoms).

## Path sampling plan (what is and is not feasible)

The residence time is about 20 s, and the intermediates are long-lived (Tiwary 2017):
- state 1, the X-ray pose: about 8 s;
- state 2: about 1 s;
- **state 3: about 4 ms;**
- states 4 and 5: about 0.1 ms each.

**Full-path methods (TIS, RETIS, ∞RETIS) cannot do bound → unbound in one run.** Every reactive path would have to dwell through a millisecond intermediate.

**StapleTIS can, under conditions.**
- Staples run from turn to turn; they do not run from A to A or B. So a dwell in an intermediate is cut into many short staples, as long as interfaces lie *inside* the intermediate's λ range.
- The iSTAR turn-to-turn estimator conditions on the last turn. Inside a metastable basin, memory is lost long before the system escapes, so the state-level Markov assumption is exactly what the estimator needs there.

Conditions:
0. **Residual risk the λ cannot fix: slow protein motions that play no part in the mechanism.** Examples: the P-loop or the modelled A-loop switching slowly between conformations at the same committor.
   - These act like parallel channels for sampling, because shooting moves decorrelate them only slowly.
   - Histories in NPNEq can absorb their effect on the committor, but not this sampling problem.
   - The bound-basin run and the loop RMSD CVs are there to detect them.
1. **λ must order all six states monotonically.** `d` does not: states 1 and 2 differ in the salt bridge and αC at almost the same d. That hidden barrier at constant λ is the parallel-channel problem again.
   - Use a multi-CV path CV through the state centroids instead (`d_KE`, `rmsd_aC`, `d_T338`, `d_M341_*`, `d`; same machinery as the trypsin `OP_npneq.py` path CVs).
   - Or use the per-step λ's stitched at shared state boundaries.
   - This is a problem of the *starting* λ only, not of the mechanism.
     - Once NPNEq has trained λ (≈ ln q), states 1 and 2 have different committors (Q₁ < Q₂), so they sit at different λ. That removes the hidden barrier of the *sequential* early steps. It does not remove genuinely parallel routes in the exit step (condition 4).
     - The path CV or stitched per-step λ is only needed for the first pass.
2. **λ must vary inside each intermediate**, with interfaces through it: gaps of at least the gate of about 1.5–2 RMS λ-steps, but well inside the basin's λ fluctuation range.
   - If a basin falls inside one gap, staples entering it linger for its whole lifetime.
   - Trap: a committor-based λ (the OP loop's learned ln q) is **flat across a metastable intermediate**, because every point in the basin has the same q. It collapses the basin into one gap.
   - So the loop's λ needs a geometric component (e.g. the path-CV s) inside the plateaus, and should be committor-like only on the barriers.
   - Correctness is not at stake here. Memory is lost inside a basin, so a noisy λ there does not bias the turn estimator. The issue is resolution: the learned q varies little and noisily inside a basin, so gaps there may fall below the gate.
     - Check this per pass: compare the RMS λ step inside each intermediate with the gate.
     - If it is too small, use λ = ln q + ε·s, with ε small enough to leave the barrier regions committor-dominated.
3. **Initial staples from connected per-step infinit runs are valid.** Staples do not have to start in A.
   - Re-evaluate each staple with the global λ.
   - Extend by MD those staples that ended on entering the next state, until their turn. This is cheap with interfaces in that state.

4. **The final exit can branch into parallel channels; a committor λ does not fix that.**
   - Tiwary's state network has 3, 4 and 5 → 6 as the rate-limiting step.
     - States 4 and 5 lose different hinge contacts (E339 vs M341).
     - The ligand may leave the cleft in different directions: past the hinge to the solvent front, under the P-loop, or along αC.
   - If two such routes are separated by a barrier orthogonal to λ, the paths stay in the route they started in. Initial paths from one route then under-sample the other, as for trypsin.
   - How to check:
     - Run several independent exploratory exits (plan step 2).
     - Cluster where the ligand crosses d ≈ 1.0–1.8 nm, using `rel_x/y/z`, `cos_tilt` and the hinge distances.
     - Separately, monitor the same CVs in the high-λ ensembles of every StapleTIS pass.
   - If there are several routes:
     - Seed initial staples from each of them.
     - Check that the route fractions in the path ensemble do not depend on the seeding.
     - Otherwise, treat each route as its own channel and add the rates.
5. **The unbound state B must be committed.** d > 1.8 nm (Tiwary) includes the attractive surface sites of their Fig. 4, from which the ligand may rebind.
   - If rebinding from B is not rare, the computed P_cross and k_off are too high.
   - The check is cheap, because surface diffusion is orders of magnitude faster than unbinding. Shoot short unbiased runs (≈ 10–50 ns) from configurations at d = 1.8 nm and count returns to d < 1.0 nm.
   - Move λ_B outwards (e.g. no protein contacts, or d ≥ 2.5–3 nm) until the return probability is negligible.

**Cost.**
- k_off ≈ 0.05 s⁻¹ means ln(1/P_cross) ≈ 25. With pair ratio r ≈ 2–4, that is about 20–25 interfaces on the barriers, plus interfaces inside the 4 intermediates: roughly 30–50 ensembles.
- At about 1000 staples × about 1 ns per ensemble: 30–50 µs. That is about 200+ days on the laptop GPU, or about 3–5 days on 20 HPC GPUs.
- This costs about the same as the per-step runs, but needs no state boundaries and gives one P_cross and one committor dataset.

Plan (steps 3–5 give the per-step runs. They are useful in either case: as the master-equation route, or as infinit initialisation and λ construction for one connected StapleTIS run):

1. **Bound basin:** `prod.mdp`, 20–50 ns.
   - Gives the state-1 distributions of all CVs and λ_A on d.
   - Also checks that the hinge and T338 H-bonds and the salt bridge stay formed.
2. **Exploration:** 5–10 pulled unbinding runs (`pull_d.inc`, 0.5 nm/ns), plus unbiased MD started from the pulled intermediates.
   - Purpose: see the order of events (salt bridge, αC, T338 water, hinge), fix state definitions for 2 and 3, and map the **exit directions** (condition 4).
   - Constant-velocity pulling forces a fast exit and favours the direction the hinge–ligand vector points to. For mapping exit routes, a gentle adaptive bias on `d` is better (GROMACS AWH, built in, no PLUMED needed). Use about 10 independent runs and compare where they leave the cleft.
   - Pulled paths are only initial paths for the shooting moves; they are not dynamics.
3. **Step A, the water switch (1 → 2):** λ = `d_KE` (salt bridge) with state 2 = salt bridge broken + αC out.
   - This is the direct committor test of the paper's claim: does `w_KE` (or `d_KE` + `w_KE`) carry the committor, or does `rmsd_aC`?
   - Paths are short, because crossing a barrier is fast even when waiting for it is slow.
4. **Later steps (3 → 4 → 5 → 6):** one TIS run per pair of adjacent states, with λ = `d` or the hinge distances.
   - A single 3 → 6 run is not cheap. Its rate is high (k ≈ 250 s⁻¹), but states 4 and 5 (about 70 and 100 µs) lie between, so reactive paths would last about 0.1 ms each.
   - What sets the cost is the dwell time in any intermediate between λ_A and λ_B, not the rate.
   - If states 4 and 5 turn out not to be metastable in this force field (step 2 checks this), merge them.
5. **Combine:** one of two routes.
   - (a) Combine the step rates and committors through the state chain (master equation, as Tiwary did).
   - (b) Preferred: connect the per-step interfaces and paths into **one StapleTIS run** on a global λ (conditions above) for the first pass of the OP loop.
6. **Ablation (the protocol test):** fit the committor of each step with the full pool, then without the water CVs (`w_*`), then without the water CVs but with histories.

**Reference rates:**
- Tiwary 2017: τ = 21 ± 10 s (OPLS-AA).
- Experiment: 18 s from k_on·K_d (K_d = 11 nM, k_on = 5 µM⁻¹ s⁻¹) to about 900 s for a fluorescent dasatinib analogue (Kwarcinski et al., *ACS Chem. Biol.* 11, 1296, 2016).
- A factor of 2–50 is therefore within the experimental spread. The mechanism (the committor) is the robust target; the absolute rate is not.

## Test run (30 Nov 2026, RTX 2000 Ada laptop GPU)

`runs/equil1`, 54,092 atoms, `-nb gpu -pme gpu -bonded gpu -update gpu`:

| stage | result | speed |
|---|---|---|
| EM | converged (Fmax < 500) in 2873 steps, no LINCS warnings | |
| NVT 200 ps, restrained | stable | 183 ns/day |
| NPT 1 ns, restrained | box 9.23 → 9.15 nm | 143 ns/day |
| NPT 2 ns, free | stable, see below | 122 ns/day |
| production 20 ns, NPT | stable, no LINCS warnings; see below (`cvs_prod.txt`) | 107 ns/day (4.5 h) |

In an earlier aborted attempt, EM printed LINCS warnings on the modelled A-loop residue K423. They are gone after minimization.

**Bound pose after 2 ns free NPT** (last-ns means, nm; `cvs_equil.txt`):
- Hinge H-bonds intact: `d_M341_N` = 0.34, `d_M341_O` = 0.29, `d` = 0.31 (crystal 0.29).
- T338 H-bond formed but loose: `d_T338` = 0.38 (range 0.30–0.45). A water sits at T338 OG1 most of the time (`w_T338` ≈ 0.85). Watch this in production: it is the state 2 → 3 coordinate.
- K295–E310 salt bridge intact: `d_KE` = 0.29 (rare excursions to 0.45), with a bridging water at its edge (`w_KE` ≈ 1.4).
- αC in place: `rmsd_aC` = 0.15, `d_aC` = 1.11, unchanged from the crystal.
- DFG-in: `d_DFG` = 0.88.
- Core Cα RMSD 0.06 nm.
- P-loop and modelled A-loop relaxing as expected: RMSD 0.30 and 0.46 nm.
- `lig_rmsd` = 0.22 nm, with the hinge contacts intact. Most likely the solvent-exposed hydroxyethyl-piperazine tail moves; check in production.

**Bound basin over 20 ns of production** (`cvs_prod.txt` against `relax.gro`, `cvs_prod_refxtal.txt` against the minimized crystal; 5-ns block means, nm):
- The ligand stays bound: `d` = 0.31 ± 0.016 (99th percentile 0.358, maximum 0.408). λ_A = 0.36 is set in `infretis_template/infretis.toml`. The old 0.40 was crossed in 1 of 2001 frames.
- Hinge intact: `d_M341_N` = 0.34, `d_M341_O` = 0.29 (1.5 % of frames above 0.40). The E339 O contact is loose: `d_E339` = 0.41–0.44, above 0.45 in 26 % of frames.
- K295–E310 salt bridge intact: `d_KE` = 0.28–0.31, above 0.40 in 4 % of frames. Its correlation time is about 0.6 ns.
  - It opened once, for about 2 ns (14–16 ns, `d_KE` up to 0.5 nm, `w_KE` ≈ 2). The T338–N2 and E339 distances had risen just before it (11.5–14 ns).
  - One event says nothing about the order of steps yet, but whether the T338 and salt-bridge motions are coupled is worth tracking in more sampling.
- αC in place (`rmsd_aC` 0.13–0.16 vs the crystal); DFG-in (`d_DFG` 0.86–0.97). `lig_rmsd` vs the crystal is a steady 0.20–0.22 with no drift.
- **T338: a water bridges the gatekeeper H-bond for the whole run.**
  - Crystal: T338 OG1–ligand N2 = 0.31 nm (both chains), with no crystal water within 0.35 nm of OG1.
  - MD: `d_T338` is one broad peak at 0.38 nm (range 0.29–0.54). Broken episodes (> 0.45) last 17 ps on average, at most 80 ps.
  - One water, placed by `gmx solvate` 0.36 nm from OG1, moved in during the free relax. From then on it is within 0.35 nm of both OG1 and N2 in 93 % of frames and does not exchange in 20 ns.
  - This is a stretched, water-assisted H-bond, not the insertion of Tiwary's state 3: with OG1–N2 at 0.38 nm the water cannot sit between the two atoms.
  - Consequences:
    1. `w_T338` (≈ 0.85 in the bound basin) cannot mark the state 2 → 3 step on its own. State 3 needs a water strictly between OG1 and N2 with `d_T338` ≳ 0.5 nm, or the loss of this bridging water.
    2. In this force field the T338 step may not be metastable at all (no second peak, 17 ps episodes), which would merge Tiwary's states 2 and 3.
    3. Whether this is real or a GAFF2/TIP3P artefact should be checked against ff19SB + OPC before the path sampling.
- **Slow protein motions (condition 0):**
  - The modelled A-loop drifts: RMSD vs the crystal goes 0.45 → 0.50 nm, correlation time about 2 ns.
  - The P-loop drifts: 0.27 → 0.31 nm, correlation time 0.6 ns. `d_Ploop` goes 1.17 → 1.25 nm over the last 5 ns.
  - Neither is converged in 20 ns. Both are slower than a typical staple, so they are the first candidates for an orthogonal slow motion. Keep `rmsd_Aloop`, `rmsd_Ploop` and `d_Ploop` in the pool and check their spread across ensembles.

### Figures (`figures/`, regenerate with the two scripts above)

The trajectory figures need the CV tables against the minimized crystal and whole-molecule files:
```
R=runs/equil1
for s in npt relax prod; do python src_orderp.py eval $R/prod.gro $R/$s.xtc --ref $R/em.gro --out $R/cvs_${s}_refxtal.txt; done
printf '1\n3\n' | gmx trjconv -s $R/prod.tpr -f $R/prod.xtc -n $R/index.ndx -pbc mol -center -o $R/prod_protlig.xtc
printf '1\n3\n' | gmx trjconv -s $R/prod.tpr -f $R/prod.xtc -n $R/index.ndx -pbc mol -center -dump 0 -o $R/protlig.gro
printf '1\n0\n' | gmx trjconv -s $R/prod.tpr -f $R/prod.gro -n $R/index.ndx -pbc mol -center -ur compact -o $R/prod_whole.gro
printf '1\n0\n' | gmx trjconv -s $R/em.tpr -f $R/em.gro -n $R/index.ndx -pbc mol -center -ur compact -o $R/em_whole.gro
python plot_trajectory.py && pymol -cq render_3d.py
```

| figure | shows |
|---|---|
| `src_timeseries.png` | `d` and hinge H-bonds, T338/E339, site waters, K295–E310, RMSDs vs the crystal, over 1 ns restrained + 2 ns free NPT + 20 ns production |
| `src_water_bridge.png` | the bridging water entering at the start of the free relax; distributions of `d` (with λ_A) and `d_T338` (with the crystal value); autocorrelation of the slow CVs |
| `src_rmsf.png` | per-residue Cα RMSF and mean deviation from the crystal; regions and the pdbfixer-built loops marked |
| `src_3d_overview.png` | kinase domain with lobes, αC, P-loop, hinge, A-loop, built loops and dasatinib (last production frame) |
| `src_3d_pocket.png` | binding site: K295–E310, T338 + bridging water, E339, M341 hinge H-bonds, DFG, and the CV `d` |
| `src_3d_box.png` | the solvated system (54,092 atoms, 55 Na⁺ / 50 Cl⁻), front half of the water cut away |

## Sources

- Tiwary, Mondal, Berne, How and when does an anticancer drug leave its binding site? *Sci. Adv.* 3, e1700014 (2017) — [PMC5451192](https://pmc.ncbi.nlm.nih.gov/articles/PMC5451192)
- Mondal, Friesner, Berne, Role of protein flexibility in kinase–inhibitor binding (system preparation of the above) — *JCTC* 10, 5696 (2014), [PMC4263462](https://pmc.ncbi.nlm.nih.gov/articles/PMC4263462)
- Getlik et al., Hybrid compound design to overcome the gatekeeper T338M mutation in cSrc, *J. Med. Chem.* 52, 3915 (2009) — [PDB 3G5D](https://www.rcsb.org/structure/3G5D) (chicken c-Src 251–533, S345C, dasatinib)
- Kwarcinski et al., *ACS Chem. Biol.* 11, 1296 (2016): slow dasatinib-analogue dissociation from Src.
- Copeland, Pompliano, Meek, Drug–target residence time and its implications for lead optimization, *Nat. Rev. Drug Discov.* 5, 730 (2006).
- Rogal, Bolhuis, Multiple state transition path sampling, *J. Chem. Phys.* 129, 224107 (2008) — the state-to-state combination used in the plan.
- Background on dasatinib (approval 2006; BCR-ABL/Src-family/c-KIT/PDGFR/EPHA2 targets; type I binding; ABL T315I resistance): FDA Sprycel label and standard reviews. Check the specific citations before reusing them in a paper.

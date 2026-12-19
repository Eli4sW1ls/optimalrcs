# c-Src kinase – dasatinib unbinding (GROMACS)

The cancer-target application from [docs/biological_applications.md](../../../docs/biological_applications.md) §4b/§7.

- **Drug:** dasatinib is a clinical Src/BCR-ABL inhibitor (CML, Ph+ ALL).
- **Exit:** Tiwary et al. describe metastable intermediates 1 → 2 → 3 → 4/5 → 6, but their rate matrix (SI Table S2, checked 8 Dec 2026, see "One λ for the whole unbinding") is **not a chain**:
  - half of the exits from state 1 skip state 2 (1 → 3/4/5 directly);
  - **only state 5 leads to the unbound state 6** (an earlier version of this README said 3, 4 and 5 did; that was wrong).
  - After leaving the pocket, the drug diffuses over a network of protein surface sites in run-dependent directions (their Fig. 4). Parallel channels are therefore *not* excluded; see condition 4 under "Path sampling plan".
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
| few parallel channels (StapleTIS weak spot) | intermediates inside the pocket, but visited out of order: direct 1 → 3/4/5 and 2 → 4/5 transitions carry about half the flux (SI Table S2). The exit itself is a single gate (only 5 → 6); branching follows in the surface diffusion after it. Skips need not be separate channels (see "One λ for the whole unbinding"). The paper does not characterize exit directions from the pocket. |
| a published, *testable* mechanism | "a water entering the K295–E310 salt bridge is the switch", from biased dynamics along two hand-chosen CVs. It has never been checked with a committor. |
| known candidate CVs, including a hidden one | the water CVs (`w_KE`, `w_T338`, `w_TB`) are exactly the kind of variable that is usually missing. They make the clean ablation test: drop the waters, then recover with histories. |
| reference kinetics | τ = 21 ± 10 s (Tiwary 2017, OPLS-AA/L + TIP4P); experiment between about 20 s and 20 min, but no direct k_off for unlabelled dasatinib on c-Src (see "Experimental reference") |
| structure | crystal structure with the drug bound (3G5D, 2.2 Å) |

### What it adds over the other applications
- **Trypsin–benzamidine** tests parallel channels.
- **5-ALA / host–guest** test a single barrier.
- **Src–dasatinib** tests a **multi-step mechanism with long-lived intermediates**, visited partly out of order inside the pocket. This is the regime where a single TIS run fails and the state-to-state chain (see "Path sampling plan") has to carry the result.
- It also checks whether the committor protocol can tell a *water* trigger from a *protein* trigger (αC rotation) at the same step. That question appears throughout kinase pharmacology.

### Use in the protocol (summary)
1. Fit the per-step committor for the water switch (1 → 2) with the full CV pool. This gives the mechanism and tests the hypothesis.
2. Ablate the water CVs, then add histories. This is the protocol claim: histories recover a missing CV.
3. Run the remaining steps and combine them through the Markov chain. This gives k_off for comparison with metadynamics and experiment.
4. Optional: repeat with the T338I/M mutant. This tests the resistance link and whether the protocol transfers.

## Files

| file | what |
|---|---|
| `prep_system.py` | PDB 3G5D → chain B (`--chain A` for the OPLS build). Builds the missing loops (pdbfixer) and reverts C345S (`--keep-c345` keeps Cys). Keeps the crystal waters. Parameterizes dasatinib with GAFF2 / AM1-BCC (acpype; `--skip-acpype` for the OPLS build). Run in the `mdprep` conda env. |
| `build/` | Output of `prep_system.py`: `protein.pdb`, `xtal_water.pdb`, `LIG.acpype/`, `prep_report.json`. |
| `build_gmx.sh` | pdb2gmx (amber99sb-ildn, TIP3P) + ligand + crystal waters → rhombic dodecahedron (1.4 nm) → TIP3P → 0.15 M NaCl → `index.ndx`. |
| `make_index.py` | Index groups: thermostat groups plus the pull groups `Hinge_NO` / `LIG_NN1` (the paper's d). |
| `run_equil.sh` | EM → NVT 200 ps (restrained) → NPT 1 ns (restrained) → NPT 2 ns (free) → bound-basin production 20 ns (`STOP_AFTER=relax` skips the production). |
| `mdp/` | `_common.inc` (PME, 1.0 nm, h-bonds), stage mdps, `infretis.mdp` (md-vv, as the trypsin runs; no `ref-t`/`gen-vel`/`continuation`, which infretis sets), `pull_d.inc` (constant-velocity pulling along d). |
| `src_orderp.py` | Order parameter + 146-column CV pool (class `SrcDasatinibCV`; CLI `eval`, which also writes `lam_global`). order.txt = λ + the 146 CVs: the 25 hand-picked ones (columns 0–24, unchanged) and a wide pool added 14 Dec 2026 before b1 (columns 25–145: per-residue ligand distances, per-fragment contacts, hydration, sub-site waters and RMSD, ligand torsions, kinase switches, χ1 and hinge/DFG backbone dihedrals as cos/sin, waters at K295/E310/D404/hinge). About 18 ms per frame. λ is the single global λ by default (`lam = "global"`, see "One λ for the whole unbinding"); `lam = "<CV name>"` is for tests. Works on both builds. |
| `opls/` | Tiwary's model, OPLS-AA/L + TIP4P (see "OPLS-AA/L + TIP4P build"): `dasatinib_opls_SI.txt` (the JCTC 2014 SI topology as text), `make_lig_opls.py` → `LIG_OPLS/` (ligand itp), `build_opls.sh`, `mdp/` (`_common_opls.inc`, `prod100.mdp`), `run_equil_opls.sh` + `equil_opls.sbatch` (bound-basin equilibration, 100 → 500 ns, WS or Aire). |
| `build_opls/` | Output of `prep_system.py --chain A --keep-c345 --skip-acpype --out build_opls`. |
| `aire/` | Aire HPC: `AIRE.md` (steps), `prep_infinit.sh` + `infinit_template.toml` + `infinit.sbatch` (one per-basin infinit run on the global λ, chained, restart-safe), `basin_check.py` + `basin_check.sh` + `basin_check.sbatch` (unbiased MD continued from reactive path ends: metastability verdict + staple seeds through each basin, packaged as infretis paths), `staple.sbatch` + `patch_restart.py` + `infretis_aire.toml` (the full StapleTIS run, adapted from the trypsin job). |
| `plot_trajectory.py` | Analysis figures of the equilibration + production run → `figures/src_timeseries.png`, `src_water_bridge.png`, `src_rmsf.png` (test env). |
| `render_3d.py`, `annotate_3d.py` | 3D images of the AMBER build (`runs/equil1/prod_whole.gro`) → `figures/src_3d_overview.png`, `src_3d_pocket.png`, `src_3d_box.png`. `pymol -cq render_3d.py` ray-traces the bare structure to `figures/raw/` (gitignored) with the label layout projected to pixels; `python annotate_3d.py [--pt 15]` (test env) draws the labels with matplotlib at a fixed point size (15 pt at 200 dpi), de-overlaps them and crops. |
| `movie_equil.py`, `movie_render.py` | Movie of the OPLS 500 ns bound-basin run → `figures/src_equil_movie.mp4` (20 s, 1 frame per ns, 1 ns running mean, protein + dasatinib). `python movie_equil.py prep` (unwrap without a tpr, fit on the kinase core, exit direction; 2501 frames at 0.2 ns) → `STEP=5 pymol -cq movie_render.py` (renders every 5th state, ~12 min for 501 frames) → `python movie_equil.py compose` (time, λ and d_KE strips, ffmpeg). The arrow is the mean open direction of the cleft from the ligand (ray casting over 11 frames; one opening, rimmed by P-loop 273–275 and 343–348): the solvent front, a geometric guide, not a computed exit path. |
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

OPLS-AA/L + TIP4P (Tiwary's model; the build is fast, the equilibration goes to the WS or Aire):

```bash
~/anaconda3/envs/mdprep/bin/python prep_system.py --chain A --keep-c345 --skip-acpype --out build_opls
~/anaconda3/envs/test/bin/python opls/make_lig_opls.py      # -> opls/LIG_OPLS/ (checks against the graph)
opls/build_opls.sh runs/opls_build                          # self-contained dir: copy it and run there
```

## OPLS-AA/L + TIP4P build (Tiwary's model)

Built 8 Dec 2026 in `opls/` and `runs/opls_build/`. This is the force field of Tiwary et al. 2017, so the committor results can be compared with their mechanism without a force-field difference in between.

| item | here | as Tiwary / Mondal? |
|---|---|---|
| protein | `oplsaa.ff` of GROMACS = OPLS-AA/L (Kaminski 2001) | yes |
| water | TIP4P (`oplsaa.ff/tip4p.itp`, solvated from `tip4p.gro`) | yes |
| dasatinib | the JCTC 2014 SI topology, transcribed by `opls/make_lig_opls.py`. Neutral, 59 atoms, charge sum 0, 62 bonds, 134 1-4 pairs, 107 angles, 148 RB dihedrals, 17 impropers. Checked by graph isomorphism: every bond, angle and proper dihedral of the molecule has exactly one SI entry, and every improper sits on a bonded centre. The SI heavy-atom names are the 3G5D names, so `N`/`N1` (the paper's d) are the same atoms. Type names are prefixed `dasa_`. | yes |
| structure | 3G5D **chain A**, residues 258–533, loops 277–279, 298–302, 411–423 built (pdbfixer). **Cys345 kept** (`--keep-c345`). | chain A as their numbering implies; loops by Prime there |
| crystal waters | none | yes ("all non-protein molecules removed") |
| protonation | His319/384 HISE, His492 HISH, all Asp/Glu/Lys/Arg charged, Cys/Tyr neutral, charged termini (NH₃⁺ at the cut 258, COO⁻ at the native end 533), protein charge −5. Motivation in "Protonation and charges" below. | method equivalent; their states not stated |
| box, ions | rhombic dodecahedron, 1.4 nm clearance; 16,205 TIP4P, 53 Na⁺ / 48 Cl⁻ (0.15 M + neutralising); 69,408 particles | similar volume; they used a 7 × 7 × 8 nm box |
| non-bonded | LJ potential-switch 0.9–1.0 nm, PME order 4 with a 0.10 nm grid, `ewald-rtol` 1e-5, dispersion correction EnerPres | LJ "switched off at 1.0 nm" as theirs. GPU PME only does order 4, so their order 6 / 1.4 nm real space is replaced by a finer grid. |
| ensemble | NPT, V-rescale (τ_T = 1 ps) + C-rescale, 2 fs, h-bond constraints | they ran NVT production; see "Simulation settings" |

Tested on the laptop (8 Dec 2026):
- EM converged in 2517 steps (F_max < 500), with no LINCS or SETTLE warnings.
- A 10 ps NVT run was clean.
- The prod mdp passes grompp.
- `src_orderp.py` reads the TIP4P system: d = 0.30 nm, d_KE = 0.26 nm, λ = −0.49.
- The restart logic of the job works (stop by `-maxh`, exit 3, continue from `prod.cpt`, finish, CV summary).
- `-update gpu` is not possible: GPU update does not support the TIP4P virtual sites, so update and constraints run on the CPU. Give the job 8 cores.
- Timing on the laptop is meaningless (the GPU was shared with 7 other mdruns).

### Protonation and charges (checked 14 Dec 2026)

pdb2gmx picked the His tautomers from the H-bond network. PROPKA 3 (`envs/pastime`, on chain A with the built loops, without ligand) and the crystal H-bond partners agree with every choice at pH 7.4:

| residue | PROPKA pKa | crystal partners (3G5D chain A) | state | why |
|---|---|---|---|---|
| His319 | 5.0 | ND1 accepts from backbone N of 320/321 (3.3/3.0 Å) | HISE (neutral) | ND1 must be the acceptor, so H on NE2 |
| His384 (HRD) | 6.6 | ND1 accepts from backbone N of 386/387; NE2 donates to A403 O (2.8 Å) | HISE | the conserved HRD-His geometry of active kinases; ~13 % charged at pH 7.4 |
| His492 | 7.5 | ND1–E489 OE2 2.8 Å (salt bridge); NE2–M481 O 2.8 Å | HISH (+1) | both N donate; the E489 salt bridge favours the charged form. 30 Å from the pocket |
| Asp/Glu | all ≤ 6.4 (E454 6.4, D444 5.6, D386 5.5, E310 5.4) | | charged | E310 (salt bridge with K295, pKa 12.1) and the DFG D404 (3.3), both 3–4 Å from dasatinib, are firmly charged |
| Lys/Arg, Cys, Tyr | Lys ≥ 9.6, Arg ≥ 10, Cys ≥ 9.8, Tyr ≥ 9.5 | | standard | |
| N-terminus (Asp258) | 7.8 | | NH₃⁺ | an artificial cut (residues 248–257 of the construct are disordered); 17 Å from the ligand |
| C-terminus (Leu533) | 1.8 | | COO⁻ | the native C-terminus of c-Src; 24 Å from the ligand |
| dasatinib | piperazine N4 ≈ 6.8 | points into solvent | neutral | as Mondal/Tiwary; `--lig-charge 1` for a check |

Charge count: −(11 Asp + 27 Glu + C-term) + (15 Lys + 17 Arg + His492 + N-term) = −5, as `qtot` in the topology.

Other modelling choices:
- **Unphosphorylated Tyr416**, as in 3G5D and Tiwary's model. The A-loop is disordered and the crystal construct is not phosphorylated.
- **Cys345 kept** in the OPLS build (engineered S345C of 3G5D, as Tiwary et al.). The AMBER build reverted it; see "Structure choices".
- **No Mg²⁺/ATP**, as in the crystal and in Tiwary's model.
- **Built loops** 277–279 (P-loop tip), 298–302 (β3–αC) and 411–423 (A-loop) from SEQRES with pdbfixer. The closest built atom is 8 Å from dasatinib.
- **Uncapped terminus at 258:** an ACE cap would be more faithful to the longer construct. It sits 17 Å from the pocket in the C-lobe-facing N-terminal strand, so the charge is not expected to matter. Tiwary did not state theirs.

**Would CHARMM-GUI decide the same?** For the parts that matter, yes; for the rest it depends on what you tick.
- Missing residues: it models internal gaps (GalaxyFill), as pdbfixer did here. Different tools give different A-loop conformations; ours relaxes and is tracked by `rmsd_Aloop`.
- Asp/Glu/Lys/Arg, terminal patches (NTER/CTER, or ACE/CT3 if chosen) and the neutral ligand: the same as here, unless changed by hand.
- Histidines: to my knowledge it does not choose tautomers from the H-bond network or a pKa calculation; it uses one default (HSD) unless each His is set by hand. That would give His319 and His384 the wrong tautomer (both need H on NE2 above) and His492 neutral. So our build is the more careful one here; a CHARMM-GUI user would have to set HSE/HSE/HSP by hand to match it. (Not verified against its current documentation.)
- Force field: CHARMM-GUI targets CHARMM36m/CGenFF (it can also write AMBER and OPLS-AA/M inputs); here the force field is fixed by Tiwary's OPLS-AA/L model.

### The bound-basin equilibration (100 ns, extended to 500 ns)

`runs/opls_build/` is self-contained (`conf.gro`, topology, `mdp/`, `src_orderp.py`, `run_equil_opls.sh`, `equil_opls.sbatch`).

`run_equil_opls.sh` runs these stages:
- EM, then NVT 200 ps (restrained), then NPT 1 ns (restrained), then NPT 2 ns (free);
- then **NPT production**, writing all atoms every 100 ps and energies every 10 ps. First 100 ns; extended on Aire to **500 ns** (`PROD_NS=500`; the job extends `prod.tpr` with `convert-tpr` and keeps `prod_100ns.tpr`, `cvs_prod_100ns.txt`). 5001 frames, 1.2 GB;
- then the CV pool + global λ of every frame → `cvs_prod.txt`, plus a summary: percentiles, salt-bridge closed fraction, and openings longer than 1 ns.

How the script finds its place:
- A stage is finished only when `<stage>.done` exists. The `.gro` is not used as the marker, because mdrun also writes it when stopped by `-maxh` or a signal.
- `prod` continues from `prod.cpt`.
- Exit codes: 0 done, 3 checkpointed before `PROD_NS`, 4 STOP.

Aire (one L40S, 8 cores, 24 h jobs, chained like `aire/infinit.sbatch`; expect one or two jobs):

```bash
SCR=$(ssh aire 'echo $SCRATCH')
rsync -a examples/systems/src_dasatinib/runs/opls_build/ aire:$SCR/src_opls_eq/
ssh aire "cd $SCR/src_opls_eq && sbatch equil_opls.sbatch"
# stop cleanly: ssh aire "touch $SCR/src_opls_eq/STOP"
```

Workstation:

```bash
cd <copy of runs/opls_build> && systemd-run --user --scope screen -dmS srcopls bash -c \
  'PY=~/anaconda3/envs/test/bin/python ./run_equil_opls.sh . -ntmpi 1 -ntomp 8 -nb gpu -pme gpu -bonded gpu > equil.out 2>&1'
```

**Results (OPLS, 500 ns, analysed 14 Dec 2026; statistics over t ≥ 10 ns).** Aire L40S, 235 ns/day; 300.0 K, 1.1 bar.
- **Stays bound and active-like.** Core Cα RMSD 0.08–0.10 nm. Ligand centroid within 0.07 nm of its 10 ns position. `d` max 0.37 nm, `d_clear` max 0.33 nm. Hinge and T338 H-bonds hold (`d_T338` max 0.49, `d_E339` max 0.46, M341 max 0.40 nm). No inserted T338 water (`w_T338_ins` p99 0.11).
- **Salt bridge K295–E310 closed 93.9 %** of the time (AMBER 20 ns: 96 %). Openings are flickers: the longest above 0.40 nm lasts 1.2 ns, max `d_KE` 0.67 nm. They cluster in time: 67–80 ns, 280–290 ns and **400–450 ns** (124 of the 297 open frames). During an opening αC moves slightly (`d_aC` median 1.11 → 1.19 nm, max 1.28; corr(`d_KE`, `d_aC`) = 0.56), `d_T338` does not (corr 0.03). So no OPLS salt-bridge over-stabilisation, and no state 2 (`d_KE` ≳ 0.7 with αC out) in 500 ns.
- **Slow side motions, all far from the pocket and saturated:** the C-terminal tail 520–533 moves 0.45–0.6 nm and then fluctuates (no SH2 partner; see 1Y57 below). The end of αI gains a helical turn within the first 100 ns (i→i+4 H-bond fraction of 500–520: 0.37 → 0.45, flat afterwards). `d_Ploop` 1.27 nm in the first 100 ns, ≈ 1.0 nm afterwards. `rmsd_Aloop` median 0.34–0.56 nm per 100 ns block, without trend. αC (301–315) i→i+4 H-bond fraction drifts from 0.59 to 0.41 (a register shift at its N-terminal end; `d_aC` is flat).
- **Global λ:** see "Calibration on the OPLS bound basin" in "One λ for the whole unbinding".
- **Start frame for b1:** `prod.cpt` (500 ns; with velocities): λ = −0.474, `d_KE` 0.262, `d_T338` 0.294 nm, i.e. a typical bound frame.
- Movie: `figures/src_equil_movie.mp4` (0–500 ns); the 100 ns version is `figures/src_equil_movie_100ns.mp4`.

## Choices and differences from Tiwary et al. 2017

Checked on 4 Dec 2026 against the full texts and supplements of Tiwary, Mondal & Berne, *Sci. Adv.* 3, e1700014 (2017), and of the set-up paper they reuse: Mondal, Friesner & Berne, "Role of desolvation in thermodynamics and kinetics of ligand binding to a kinase", *JCTC* 10, 5696 (2014). "Not stated" means it appears in neither paper nor supplement.

| item | Tiwary 2017 / Mondal 2014 | here | verdict |
|---|---|---|---|
| structure | 3G5D. Chain not stated, but every residue label they use (Lys36, Glu46, Thr74, Glu75, Met77, Arg121, Asp140, Arg145) matches **chain A** numbered 1, 2, … over the resolved residues, so chain A. Missing loops "filled in" with Schrödinger Protein Preparation Wizard (2012). | **chain B**, 258–533; loops 277–279, 299–301, 411–423 built with pdbfixer | different chain, equivalent. The two chains are nearly identical: Cα RMSD 0.4 Å, ligand RMSD 0.5 Å after the fit. Chain B needs 3 fewer modelled residues (β3–αC gap 299–301 vs 298–302). One difference matters for this system: the K295–E310 salt bridge is 3.0 Å in chain B and 3.5 Å in chain A. |
| engineered S345C | not mentioned. The Preparation Wizard does not revert mutations, so they probably simulated Cys345. | **reverted to Ser** (wild type) | justified (wild-type protein), but a known difference. 345 is 0.45–0.66 nm from the solvent-exposed end of the ligand. Keep Cys to reproduce them exactly. |
| protein force field | "OPLS all-atom", citing Kaminski et al. 2001 = **OPLS-AA/L** | amber99sb-ildn | see "Force field" below |
| water | **TIP4P** (both the OPLS runs and their AMBER cross-check) | TIP3P | **not justified**, see below |
| dasatinib | OPLS parameters from Schrödinger "by selecting parameters for the analogous atoms"; **neutral**. Full topology printed in the JCTC supplement. | GAFF2 / AM1-BCC (acpype), **neutral** | same protonation; different parameters |
| force-field cross-check | **ff99SB\*-ILDN + GAFF/AM1-BCC + TIP4P**, 3 runs, bias every 0.5 ps; mechanism only, no rates reported | — | our set-up is this cross-check minus the \* helix correction, with GAFF2 instead of GAFF and TIP3P instead of TIP4P |
| protein protonation | Preparation Wizard, pH 7.0; His states not stated | pdb2gmx H-bond network: H319 HISE, H384 HISE, H492 HISH | equivalent method; states unknown on their side |
| crystal waters | "All the non-protein molecules (except Dasatinib) were then removed" | 107 kept | harmless difference: the pocket water we care about came from bulk within 2 ns (the bridging T338 water was placed by `gmx solvate`). Keeping them only shortens equilibration. |
| ions | counterions + 150 mM NaCl; parameters not stated | 0.15 M NaCl (55 Na⁺ / 50 Cl⁻), force-field ions | same |
| box | rectangular 7 × 7 × 8 nm, 50,411 atoms | rhombic dodecahedron, 1.4 nm clearance, 54,092 atoms | justified; see "Simulation settings" |
| ensemble | equilibration NPT (Nosé–Hoover, Parrinello–Rahman, ligand restrained); production **NVT** 300 K | NPT (V-rescale τ_T = 1 ps, C-rescale) | justified; see below |
| non-bonded | LJ switched off at 1.0 nm; PME real space 1.4 nm, order 6, grid ≤ 0.12 nm | 1.0 / 1.0 nm, potential-shift, dispersion correction, PME order 4 | each set is standard for its force field |
| engine | GROMACS 4.6.7 + PLUMED 2.1 | GROMACS 2024.1 (laptop) / 2026.4 (workstation), no PLUMED | — |
| unbound state | d > 1.8 nm, "beyond which … the ligand diffuses either on the surface of the protein or in the bulk"; state 6 absorbing | to be fixed by a commitment test | see "Diffusion after unbinding" |
| numbering | sequential on chain A. The offset is 259 before the 298–302 gap (Lys36 = K295) and 264 after it (Glu46 = E310, Thr74 = T338, Glu75 = E339, Met77 = M341, Asp140 = D404). | chicken c-Src (3G5D) numbering | their "Lys36–Glu46" salt bridge is exactly K295–E310 |

The paper's d uses atom names that match 3G5D exactly (ligand `N`, `N1` and Met341 `N`, `O`). The JCTC supplement uses the same ligand atom names. In the crystal pose those are the two hinge H-bonds: M341 N···N1 = 3.2 Å and M341 O···N = 2.7 Å. The shielded T338 OG1···N2 (amide) H-bond is 3.1 Å.

### Force field: what others used, whether we can use theirs, and what to do

**Who used what for dasatinib (and the closest kinase–inhibitor kinetics studies):**

| study | system | protein FF / water / ligand | what it gives |
|---|---|---|---|
| Tiwary, Mondal, Berne, *Sci. Adv.* 2017 | Src–dasatinib, 3G5D | OPLS-AA/L / TIP4P / OPLS (Schrödinger); check: ff99SB\*-ILDN / TIP4P / GAFF-AM1BCC | τ = 21 ± 10 s, 6 states, rate matrix (SI Table S2) |
| Mondal, Friesner, Berne, *JCTC* 2014 | Src–dasatinib, 3G5D | same as above | desolvation barrier ≈ 4 kcal/mol (umbrella sampling) |
| Mondal, Tiwary, Berne, *JACS* 138, 4608 (2016) | Src–dasatinib, T338M | OPLS 2.1 / TIP4P (Desmond FEP) | ΔΔG 4.57 vs 4.26 kcal/mol experiment |
| Shan et al., *JACS* 133, 9181 (2011) | Src + dasatinib / PP1 binding, unbiased | force field in the SI, which we could not access | binding pathways, surface "hot spots", k_on ≈ 1.9 µM⁻¹ s⁻¹ |
| Shinobu, Re, Sugita, bioRxiv 2022.10.25.513784 | Src + PP1 / dasatinib binding | **ff99SB-ILDN / TIP3P / GAFF-AM1BCC** (GENESIS, gREST/REUS) | binding free energies, no rates |
| Sohraby et al., *Bioinformatics* 36, 4714 (2020) | Src–dasatinib binding | OPLS-AA / TIP3P / acpype | k_on 7.6 µM⁻¹ s⁻¹ |
| Zhong et al., *IJMS* 25, 10477 (2024) | Src–dasatinib, 3G5D | ff19SB / TIP3P / GAFF-RESP | MM/GBSA, umbrella sampling |
| Aldeghi, Gapsys, de Groot, *ACS Cent. Sci.* 5, 1468 (2019) | Abl + 8 TKIs incl. dasatinib, mutation ΔΔG | OPLS3b vs Charmm22\* vs Amber99sb\*-ILDN/GAFF2 | RMSE 0.9–1.1 kcal/mol for all three; no FF wins; a consensus of FFs beats each |
| Shekhar, Smith, Seeliger, Tiwary, *Angew. Chem.* 2022 | Abl–imatinib unbinding | CHARMM36 / TIP3P / CGenFF | τ 1560 ± 797 s vs 1357 s |
| Vervust, Zhang, Riccardi, van Erp, Ghysels, *Biophys. J.* 2025 (arXiv:2504.14722) | Abl–imatinib, RETIS / REPPTIS / ∞RETIS | CHARMM36m / TIP3P / GAAMP | no rate converged; parallel exits (under αC vs under the P-loop) |

There is **no study that computes the dasatinib (or any kinase–inhibitor) unbinding rate with more than one force field**. The only same-system comparison is Tiwary's 3-run AMBER cross-check, which compared mechanism, not rates.

**Can we use their force field? Yes.**
- GROMACS ships `oplsaa.ff`, which is OPLS-AA/L (Kaminski et al. 2001), the version they cite, together with `tip4p`.
- The JCTC 2014 supplement prints a complete GROMACS-style dasatinib topology:
  - LJ types, 59 atoms with charges (the sum is 0.000), 62 bonds (correct for 59 atoms in 4 rings), 107 angles, 148 Ryckaert–Bellemans dihedrals and 17 impropers;
  - atom names identical to the 3G5D ligand.

  It is now transcribed (`opls/`, see "OPLS-AA/L + TIP4P build").
- What stays unknown is small: ion parameters, His states, the exact loop conformations (Prime vs pdbfixer), and whether Cys345 was kept.

**Arguments for reproducing their model (OPLS-AA/L + TIP4P + their dasatinib):**
- The question this system answers is about the **method**: does the committor protocol recover, refine or contradict the published mechanism?
  - With the same Hamiltonian, any disagreement is due to the method, not the force field.
  - Their 21 s, the state lifetimes (SI Table S1) and the rate matrix (SI Table S2) become a direct benchmark.
- With a different force field we compare two things at once.

**Arguments against it:**
- Tiwary et al. themselves write that "the OPLS force field … overestimates the strength of salt bridges" (citing Debiec, Gronenborn & Chong, *JPCB* 118, 6561, 2014). The K295–E310 salt bridge is exactly the proposed switch, so part of their mechanism and of their 1 s state-2 lifetime may be a force-field effect.
- Their ligand parameters are hand-picked "analogous atom" OPLS types of unknown validation.
- **The salt-bridge problem is not specific to OPLS.**
  - Ahmed et al. (*PeerJ* 2018) compared seven fixed-charge force fields, each with its native water. They measured salt-bridge stability in GB1 against NMR.
  - Seven of the eight force-field/water combinations overstabilized the salt bridges, among them OPLS_2005 and ff99SB\*-ILDN/TIP3P (the latter even more for one pair). Only ff15ipq agreed with experiment.
  - So Tiwary's caveat applies just as much to the AMBER and CHARMM options.

**Why did they use OPLS + TIP4P?** The paper gives no reason beyond citing it. Three things are on record:
- Continuity: the system was "prepared and equilibrated using the exact same specifications" as Mondal, Friesner & Berne (JCTC 2014), whose dasatinib topology we can reuse.
- Authorship: Friesner is a co-author of OPLS-AA/L (Kaminski et al. 2001). TIP4P is OPLS's native water.
- Conflicts of interest, as disclosed:
  - In both papers, Berne is a consultant to Schrödinger and sits on its Scientific Advisory Board.
  - In the 2014 paper, Friesner additionally has "a significant financial stake" in Schrödinger. OPLS is Schrödinger's force-field family, and the 2014 set-up used Schrödinger's Protein Preparation Wizard and its OPLS ligand typing.
- They used the public 2001 OPLS-AA/L in GROMACS + PLUMED, not Schrödinger's commercial OPLS versions. They also ran an AMBER cross-check and pointed out OPLS's salt-bridge weakness themselves.

This is best read as group habit and tool access, not as evidence that the force field was picked to favour a result.

**Is our current choice justified?** Only partly.
- **Protein and ligand: defensible.**
  - amber99sb-ildn + GAFF2/AM1-BCC is, up to the \* backbone correction and GAFF → GAFF2, the model of Tiwary's own cross-check.
  - It is the same model Shinobu et al. (2022) used for Src–dasatinib.
  - It ships with GROMACS, and acpype gives reproducible ligand parameters.
- **Water: not justified.**
  - TIP3P was taken because it is the default.
  - Both Tiwary model variants use TIP4P.
  - TIP3P water diffuses about 2–2.5 times too fast (self-diffusion ≈ 5–6 vs 2.3 × 10⁻⁵ cm² s⁻¹ at 298 K).
  - For a mechanism whose first step is "a water enters the salt bridge" and whose second is "a water breaks the T338 H-bond", water kinetics are part of the mechanism.
  - The only (unverified) hints on water-model effects on ligand kinetics point the same way: OPC/TIP4P-type waters give slower, more realistic water exchange than TIP3P.

**Is TIP4P justified, then?** For the OPLS model yes, as the better water in general only partly.

| water (298 K) | self-diffusion D (10⁻⁵ cm² s⁻¹) | viscosity η (mPa s) | native partner |
|---|---|---|---|
| experiment | 2.30 | 0.89 | — |
| TIP3P | ≈ 5.2–6 | ≈ 0.32 | amber99sb-ildn, ff14SB, GAFF/AM1-BCC |
| CHARMM TIP3P (with H LJ) | ≈ 6 (as fast as TIP3P or faster) | ≈ 0.3 | CHARMM36m, CGenFF |
| TIP4P | ≈ 3.3–3.9 | ≈ 0.49 | OPLS-AA/L |
| TIP4P-Ew / TIP4P/2005 | ≈ 2.4 / 2.1 | ≈ 0.69 / 0.86 | (none / ff99SB-family use) |
| OPC | ≈ 2.3 | ≈ 0.8 | ff19SB (AMBER's recommended pairing) |

Values from Mahoney & Jorgensen 2001, González & Abascal 2010, Vega & Abascal 2011 and Izadi et al. 2014, quoted from memory: ranges, not exact numbers.

- **TIP4P is justified with OPLS-AA/L.**
  - It is the water OPLS-AA was developed and tested with (Jorgensen's liquid and hydration work uses TIP4P).
  - It is what Tiwary et al. used, so a reproduction needs it.
- **TIP4P is not "correct water".**
  - It still diffuses about 1.5 times too fast and has about half the real viscosity.
  - It is better than TIP3P (about 2.5 times too fast, a third of the viscosity), but worse than TIP4P-Ew, TIP4P/2005 or OPC.
- **TIP4P with amber99sb-ildn is a mixed model.**
  - ff99SB-ILDN and GAFF/AM1-BCC were tuned with TIP3P.
  - Swapping only the water is not a parameterization; its only justification is that Tiwary's cross-check did the same.
- **How much the water can matter for the rate:**
  - If the crossing is friction-limited, Kramers gives k ∝ 1/η. The water could then speed up the rate by at most η_exp/η_model: ≈ 2.8× for TIP3P, ≈ 1.8× for TIP4P, ≈ 1.1× for OPC.
  - In practice the dependence is weaker than 1/η, because part of the friction is the protein's own.
  - A 1 kcal/mol error in a barrier changes the rate by 5.4× at 300 K. So force-field energetics likely dominate the rate error, and the water's speed is a secondary, bounded error.
  - The water's speed matters more for the **mechanism**: how fast the salt-bridge and T338 waters enter, compared with how fast the protein moves.

**Arguments for CHARMM36m (+ CGenFF, CHARMM TIP3P):**
- **Closest path-sampling precedent.** Vervust et al. 2025 ran RETIS / REPPTIS / ∞RETIS on Abl–imatinib with CHARMM36m. Their failure mode (parallel exits) is the threat discussed below, so a CHARMM36m Src run is directly comparable to it.
- **The best kinase unbinding rate.** Shekhar et al. 2022 got an Abl–imatinib residence time within the experimental error (1560 ± 797 vs 1357 s) with CHARMM36 / CGenFF.
- **Consistent with this repo.** The trypsin set is CHARMM36 + CGenFF. `charmm36-jul2022.ff` (CHARMM36m) ships with our GROMACS.
- **Flexible loops.** CHARMM36m was validated on both folded and disordered proteins, which matters for the modelled A-loop and P-loop.
- **Against:**
  - The water must stay CHARMM TIP3P, because the force field was parameterized with it. Its too-fast water is built in and cannot be fixed without leaving the native model.
  - CGenFF penalty scores for dasatinib's thiazole carboxamide and aminopyrimidine must be checked; Vervust used GAAMP for that reason.

**Arguments for AMBER:**
- **amber99sb-ildn + GAFF2 + TIP4P (the current build with the water swapped).**
  - For: it is Tiwary's cross-check, and it is what Shinobu 2022 used for Src–dasatinib (with TIP3P). acpype gives reproducible ligand parameters.
  - Against: a mixed model (see above); an old force field; and the cross-check it matches was 3 metadynamics runs with mechanism only, which is a weak reference.
- **ff19SB + OPC + GAFF2: AMBER's current recommended pairing.**
  - For: the only option where the water's speed is about right **and** the pairing is native, so the water question goes away.
  - For: same cost as TIP4P (both four-site).
  - Limit: ff19SB's improvement is the residue-specific backbone CMAP (secondary structure, helix propensity). Its side-chain charges are the same as in ff99SB/ff14SB, so it is not expected to fix salt-bridge overstabilization. No study has tested ff19SB on salt bridges.
  - Benchmarks are mixed. Abriata & Dal Peraro (*Comput. Struct. Biotechnol. J.* 2021) compared ff19SB/OPC, CHARMM36m, a99SB-disp and ff14SB/TIP3P:
    - ff19SB/OPC was best on weak protein–protein association;
    - CHARMM36m was slightly better on helix propensities;
    - ff14SB/TIP3P overstabilized structure.

    No benchmark shows that one modern protein force field is best for folded-kinase dynamics.
  - For: Zhong 2024 used ff19SB on Src–dasatinib (but with TIP3P, which AMBER advises against for ff19SB).
  - Against: no published kinetics with it on this system.
  - Against: `amber19sb.ff` is not in our local GROMACS 2024.1. Check the workstation's 2026.4 (`ls $GMXDATA/top`); otherwise convert from AmberTools tleap with ParmEd in the `mdprep` env (CMAP is supported).

**Summary of the force-field choice:**
- **OPLS-AA/L + TIP4P:** justified as a reproduction of the published model.
- **CHARMM36m:** justified as the bridge to the Abl–imatinib path-sampling result.
- **ff19SB + OPC:** justified as the most physical water.
- **Current build (amber99sb-ildn + TIP3P):** justified by none of the three.
- **amber99sb-ildn + TIP4P:** a half-step between them.

**Recommendation:**
1. **Main validation system: their model.**
   - OPLS-AA/L + TIP4P + their dasatinib topology.
   - Chain A, and keep Cys345 if we want an exact reproduction (otherwise chain B / Ser345 as now).
   - Keep our box and NPT settings (justified below).
   - This makes the committor result a clean test of the published mechanism and of the rate.
2. **Force-field check of the committor result: one native second model.**
   - Use **CHARMM36m + CGenFF** if the comparison that matters is with the Abl–imatinib path-sampling work (and the trypsin set).
   - Use **ff19SB + OPC + GAFF2** if the comparison that matters is physical realism of the water steps.
   - Prefer either over amber99sb-ildn + TIP4P. That model is a one-word change in `build_gmx.sh` and is cheap as a quick bound-basin check, but it matches only a 3-run, mechanism-only cross-check.
   - Run the second model at least for the bound basin and step 1 → 2; the full chain is too expensive to do twice.
3. **Cheap guardrail in every model:** measure the K295–E310 salt-bridge occupancy and opening rate in the bound basin before trusting any mechanism built on it.
   - amber99sb-ildn / TIP3P, 20 ns: closed 96 % of the time, one 2 ns opening.
   - If OPLS keeps it closed far longer, that is the salt-bridge bias showing.

### Structure choices
- **3G5D is chicken c-Src, and that is fine for a human drug.**
  - 3G5D (Getlik et al. 2009) is the *Gallus gallus* kinase domain (UniProt P00523, residues 251–533, S345C) with dasatinib.
  - It is the only wild-type-pocket Src–dasatinib crystal structure that every kinetics study uses (Tiwary 2017, Mondal 2014, Shinobu/Re/Sugita, Sohraby, Zhong).
  - Chicken and human c-Src (P12931) differ in only **2 of the 276 modelled residues** (258–533; global alignment of the UniProt sequences, 10 Dec 2026):
    - **M354T** (human T357), whose nearest heavy atom is 7.1 Å from dasatinib in 3G5D chain A: second shell, on the solvent side of the hinge;
    - **D502E** (human E505), 29 Å away in the C-lobe.
  - Human numbering is chicken + 3 (T338 = human T341, K295 = K298, E310 = E313). The kinase literature, Tiwary included, uses chicken numbering, and so does this README.
  - No human Src–dasatinib structure was found. A human model would be 3G5D with two point mutations, which we may add as a check (`M354T`, `D502E`) but which is not expected to change the pocket.
- **3G5D is the active-like conformation.**
  - Dasatinib is a type I inhibitor and binds DFG-in, αC-in.
  - 3G5D shows that state: the K295–E310 salt bridge is formed (NZ···CD 4.2 Å in chain A; 3.0 Å/3.5 Å O–N in chains B/A, see the table above), which needs αC-in.
  - The A-loop 411–423 is disordered, i.e. not the ordered inactive A-loop.
  - In the 500 ns OPLS run the salt bridge stays closed 94 % of the time (openings ≤ 1.2 ns) and the hinge H-bonds hold, so the model stays in this conformation.
- **1Y57 is a different structure, for a different question.**
  - It is the human SH3–SH2–kinase construct (unphosphorylated, 1.91 Å; Cowan-Jacob et al., *Structure* 13, 861, 2005) with **MPZ**, a des-methyl analogue of **imatinib** (Gleevec; DrugBank DB04739).
  - It is the reference **active** Src structure; its C-terminal tail binds a hydrophobic pocket on the C-lobe.
  - MPZ is relevant to cancer only as an imatinib analogue (research compound, not a drug). Imatinib targets BCR-ABL, KIT and PDGFR and binds Src weakly. In 1Y57 it binds an active-like Src, which Cowan-Jacob et al. linked to imatinib's selectivity.
  - It is used as the active end state in the Src activation studies (Shukla, Meng, Roux, Pande, *Nat. Commun.* 5, 3397, 2014: Folding@home + MSM from 2SRC inactive to 1Y57 active; Meng, Shukla, Pande, Roux, *PNAS* 113, 9193, 2016: transition-path analysis of that MSM), and next to 3G5D as a receptor for dasatinib and PP1 binding (Shinobu, Re, Sugita).
  - It is not a dasatinib complex, so it is not a starting structure for this unbinding study. It does explain the C-terminal tail drift in our kinase-domain-only model: without the SH2 domain, the tail (520–533) has no partner and moved 0.5–1 nm in the first 100 ns of the OPLS run, 3 nm from the pocket, then only fluctuated up to 500 ns.
- **Other Src–dasatinib(-analogue) entries:** 3QLG (L317I mutant + dasatinib), 4YBJ/4YBK/4YC8 (chicken c-Src with type II and αC-out dasatinib analogues, Kwarcinski et al. 2016), 6E6E (covalent dasatinib-derived inhibitor, bent P-loop).
- **Chain B over chain A:** see the table. Same pose, three fewer modelled residues. Their numbering points to chain A, so use chain A for an exact reproduction.
- **Loops built rather than left open:** open gaps would add six artificial charged termini (two per gap), two of them about 0.7 nm from the ligand (the P-loop gap 277–279). The built residues come from the 3G5D SEQRES (= UniProt P00523), and they too built the loops. The A-loop (411–423) conformation is a guess in both cases; its slow drift is tracked by `rmsd_Aloop`.
- **S345C reverted in the AMBER build only** (the OPLS build keeps Cys345, as Tiwary): experiments on the wild-type enzyme are the reference. The effect is expected to be small (solvent side of the hinge), but it is untested.
- **Neutral dasatinib:** the same as theirs. The piperazine N4 (pKa ≈ 6.8) is about 20 % protonated at pH 7.4 and points into the solvent. `--lig-charge 1` is available for a check.

### Simulation settings
- **Box:** the unbound state must be reachable without the ligand meeting a periodic image of the protein. In our box (20 ns production):
  - the smallest protein–image heavy-atom distance is 2.6 nm (mean 3.1 nm);
  - along every direction out of the pocket, an image protein comes within 1.0 nm of the ligand COM only beyond d ≈ 4.1 nm (median over directions 5.9 nm).

  So a committed unbound state at d ≈ 2.5–3 nm or 0.6–1.0 nm clearance (see below) fits. Their 7 × 7 × 8 nm box has a similar volume but a less even margin.
- **NPT instead of NVT:** for a liquid at 1 bar the two give the same dynamics; NPT avoids a pressure offset from the equilibration and matches the trypsin set-up. infretis runs `md-vv` with C-rescale.
- **Thermostat:** V-rescale with τ_T = 1 ps is global and weak, so it does not damp diffusion. A Langevin thermostat at 1 ps⁻¹ doubled RAMD residence times relative to NAMD in Kokh et al. (*JCP* 2020). Their Nosé–Hoover is also deterministic.
- **Cut-offs:** Amber force fields are parameterised for about 0.9–1.0 nm with long-range dispersion correction; OPLS with a switched 1.0 nm LJ. For the OPLS build use their settings (LJ switch 0.9–1.0 nm, PME order 6, 0.12 nm grid).

### Experimental reference (corrected)
- **"τ ≈ 18 s" is a hybrid.** It combines K_d(c-Src) = 11 nM (Getlik et al. 2009) with k_on ≈ 5 µM⁻¹ s⁻¹, and that k_on was measured on **Abl** (Shan et al., *PNAS* 106, 139, 2009), not Src.
- **The often quoted "≈ 900 s" is a 15 min half-life.** It belongs to a BODIPY-labelled dasatinib on c-Src (Kwarcinski et al. 2016: k_off = 7.9 × 10⁻⁴ s⁻¹, i.e. 1/k_off ≈ 1270 s). It is not unlabelled dasatinib.
- **Unlabelled dasatinib on Abl, in cells:** t½ = 64 ± 9 min (Lyczek et al., *PNAS* 118, e2111451118, 2021).
- There is no direct k_off for unlabelled dasatinib on c-Src. The experimental bracket is roughly 20 s to 20 min. Compare against Tiwary's 21 s in the same model, and treat experiment as an order-of-magnitude check.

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

## CVs per stage: what A and B are, which λ, which CVs

> **λ superseded (8 Dec 2026):** all runs now use the single global λ ("One λ for the whole unbinding"). This table still holds for the state definitions and for which CVs to analyse at each step. Its per-stage λ column (`d_KE`, `d_T338`, `d`) is now one term each of the global λ.

infretis defines A and B **by λ only** (λ < λ_A, λ > λ_B). For each stage, the λ boundaries must therefore coincide with the state definitions in CV space. Check this on the exploration data: every configuration with λ < λ_A must be in the stated A, and every configuration with λ > λ_B must be committed to B.

The thresholds below are **provisional**. They come from the 20 ns bound basin (`cvs_prod.txt`; percentiles 50 / 95 / 99 / max) and from Tiwary's state descriptions. Stage 1 recalibrates them.

| stage | goal | A | B | λ (interfaces) | CVs for analysis and the committor fit |
|---|---|---|---|---|---|
| 0. bound basin (done: AMBER 20 ns; OPLS 500 ns, see "The bound-basin equilibration") | λ_A, CV baselines, slow side motions | — | — | — | all; gives the percentiles used below |
| 1. per-basin infinit runs on the global λ (`aire/AIRE.md`), plus unbiased basin checks from their path ends | order of events, state definitions, branching, exit channels, initial paths, commitment test for B | — | — | — | all |
| 2. step 1 → 2, the salt-bridge "water switch" | committor test of the paper's central claim | state 1: `d_KE` < 0.35 (bound: 0.28 / 0.39 / 0.47 / 0.53; the one 2 ns opening lies above 0.35) with `d` < 0.36 | state 2: `d_KE` ≳ 0.7 **and** `w_KE` ≥ 1 **and** αC out (`rmsd_aC` > 0.35 or `d_aC` beyond its bound max of 1.23) | `d_KE` | `d_KE`, `w_KE`, `d_aC`, `rmsd_aC`, `d_DFG`, `w_site`, `w_TB`. Order check: `d_T338`, `w_T338`. Side motions: `rmsd_Ploop`, `rmsd_Aloop`. Stays bound: `d` |
| 3. step 2 → 3, water at the gatekeeper | does the inserted T338 water carry the committor? | state 2 (from stage 2) | state 3: `d_T338` ≥ 0.6 (bound max 0.54) **with** an inserted water (`w_T338_ins` ≥ 0.5) | `d_T338` | `d_T338`, `w_T338`, `w_T338_ins`, `d_E339`, `w_site`, `w_lig`, `lig_rmsd`, `cos_tilt`. Whether the salt bridge stays open: `d_KE`, `w_KE` |
| 4. steps 3 → 4/5, the hinge | which hinge contact goes first (E339 vs M341) | state 3 | states 4 ∪ 5: one hinge H-bond broken, `max(d_M341_N, d_M341_O)` ≥ 0.5 (bound max 0.45 / 0.38) or `d_E339` ≥ 0.65 (bound max 0.54) | `d` | `d_M341_N`, `d_M341_O`, `d_E339`, `d`, `n_contact`, `w_lig`, `rel_x/y/z`, `cos_tilt`, `d_Ploop`, `rmsd_Ploop` |
| 5. exit, 4/5 → unbound | exit channels; a committed B | states 4/5 | **committed unbound**: `d_clear` ≥ c*, with c* (0.6–1.0 nm) from the commitment test. Also report Tiwary's d > 1.8 nm for comparison. | `d` up to about 1.2 nm, then `d_clear` (one continuous λ) | `d`, `d_clear`, `n_contact`, `w_lig`, `rel_x/y/z` (channel label), `cos_tilt`, `d_Ploop`, `rmsd_Ploop`, `rmsd_aC` |
| 6. global StapleTIS (OP loop) | one P_cross and one committor data set for the whole unbinding | state 1 | committed unbound (as stage 5) | pass 1: path CV `s` through the state centroids, or the stitched per-step λ's; later passes: the learned ln q (+ ε·s inside plateaus) | full pool + new CVs; histories for the ablation |

**New CVs** (`d_clear` and `w_T338_ins` are in `src_orderp.py` since 8 Dec 2026, columns 23–24):
- `w_T338_ins`: waters *between* T338 OG1 and ligand N2, Σ_O s(r_O–OG1 + r_O–N2 − `d_T338` − 0.10).
  - It is ≈ 1 only for a water near the OG1–N2 segment, which is the insertion of state 3.
  - It is ≈ 0 for the side-on bridging water that is present in the bound basin. That is why `w_T338` (≈ 0.88 when bound) cannot mark state 3.
- `d_clear`: minimum ligand–protein heavy-atom distance, i.e. the clearance. Use it for B and for the outer part of λ. Unlike `d`, it is not ambiguous on the protein surface.
- `s`, `z`: a path CV through the state centroids, for the first global pass.
- Channel label: not a CV per frame. Cluster `rel_x/y/z` at the first crossing of d ≈ 1.0–1.2 nm into exit channels (hinge/solvent front, under the P-loop, along αC). Use it to monitor channel fractions per ensemble.

## One λ for the whole unbinding

**Goal:** every per-basin infinit run and the final StapleTIS run of the full process (state 1 → committed unbound) use **the same λ**.
- Paths, interfaces and ensembles of the infinit runs are then already on the axis of the full run.
- Their reactive paths become its initial staples without re-evaluation, and their interfaces are a subset of its interfaces.
- `src_orderp.py`, `lam = "global"` (the default) implements it; `global_lambda()` evaluates it on CV rows.

**Definition.** Each pocket step k has a stage coordinate c_k and a ramp from its bound-basin edge a_k to "passed" b_k (provisional values from the 20 ns AMBER bound basin):

| term | c_k | a_k → b_k (nm) | step |
|---|---|---|---|
| KE | `d_KE` | 0.40 → 0.70 | salt bridge broken (1 → 2) |
| T338 | `d_T338` | 0.50 → 0.70 | shielded T338 H-bond broken (2 → 3) |
| E339 | `d_E339` | 0.55 → 0.80 | E339 contact broken (→ 4/5) |
| M341 | max(`d_M341_N`, `d_M341_O`) | 0.45 → 0.70 | M341 hinge H-bonds broken (→ 4/5) |

- Each term: s_k = clip(u_k, 0, 1) + ε (u_k − clip(u_k, 0, 1)), with u_k = (c_k − a_k)/(b_k − a_k) and ε = 0.2.
- Pocket progress: P = s_KE′ + s_T338 + s_E339 + s_M341.
- Final term: s_clear = max(0, (`d_clear` − 0.45)/(0.80 − 0.45)).
- Then **λ = min(P, 4) + s_clear**, with s_KE′ = max(s_KE, min(1, s_clear)).

**Levels** (checked on constructed CV rows):

| configuration | λ |
|---|---|
| bound basin | ≈ −0.46 (OPLS 500 ns: p50 −0.46, p95 −0.32, p99 −0.12, max 0.41; AMBER 20 ns: p99 0.04, max 0.20) |
| salt bridge open (state 2) | ≈ 1 |
| plus T338 broken (state 3) | ≈ 2 |
| one hinge contact gone, E339 or M341 (4 or 5) | ≈ 3.2 |
| both gone / on the protein surface | 4 |
| **committed unbound** | **λ ≥ 5 ⇔ `d_clear` ≥ 0.80 nm**, exactly |

**Calibration on the OPLS bound basin** (500 ns, t ≥ 10 ns, 4901 frames at 100 ps; 14 Dec 2026).

| quantity | p50 | p95 | p99 | max | ramp start a_k |
|---|---|---|---|---|---|
| λ | −0.463 | −0.324 | −0.119 | 0.407 | |
| `d_KE` | 0.269 | 0.422 | 0.502 | 0.668 | 0.40 |
| `d_T338` | 0.298 | 0.335 | 0.392 | 0.491 | 0.50 |
| `d_E339` | 0.352 | 0.387 | 0.407 | 0.462 | 0.55 |
| max(`d_M341_N/O`) | 0.318 | 0.351 | 0.367 | 0.402 | 0.45 |
| `d_clear` | 0.285 | 0.305 | 0.313 | 0.325 | 0.45 |

- **The ramps still fit.** Every ramp start except KE lies above the basin maximum, so in the basin λ moves only through the ε slopes and the salt-bridge flicker. The KE ramp starts at the basin's p94: the λ tail above −0.2 (2 % of frames) consists only of salt-bridge flickers (`d_KE` median 0.50 there, `d_T338` unchanged). That is intended: the first step's progress coordinate starts inside the basin.
- **λ_A = −0.32 for b1** (p95; what `prep_infinit.sh … auto` gives). p95 per 100 ns block: −0.38, −0.38, −0.29, −0.39, −0.19, so pool, don't take one window. Upward crossings counted at 100 ps frames: 0.28 per ns at −0.32, 0.57 per ns at −0.40 (lower bounds; the flickers are single frames). If `lam_check.txt` shows too few crossings at the 0.2 ps infretis frames, use p90 = −0.40. Not above −0.30.
- **λ_B = 0.80 for b1** stays: the highest flicker reached 0.41 (`d_KE` 0.67 nm, ligand in place).
- The AMBER guess λ_A ≈ 0.1 is outside the OPLS basin (0.12 % of frames), so it is dropped.

**Why this form:**
- **Order-agnostic.**
  - A sum of progress terms increases whatever the order of events. A direct 1 → 3 jump (T338 broken while the salt bridge stays closed) lands at λ ≈ 1, between states 1 and 3, not on a wrong branch.
  - Losing E339 first or M341 first gives the same λ, so states 4 and 5 are not forced into a sequence.
  - This matters: in Table S2 below, half the flux skips states.
- **B is exact.**
  - At `d_clear` ≥ 0.80 nm every ligand–protein distance in P is ≥ 0.80 ≥ every b_k, so all four terms are ≥ 1.
  - s_KE′ also counts the salt bridge as passed if it re-closes after the ligand left.
  - So infretis' "λ > λ_B" is the committed-unbound state itself. 0.80 nm is provisional until the commitment test.
- **λ moves inside every basin** (slope ε outside the ramps). Staple interfaces can therefore sit inside the intermediates (condition 2 of the path sampling plan).
- **No water CV in λ.** The paper's claim is that water carries the committor. If water were in the interfaces, the committor fit could not test that claim. The water CVs stay in the pool for the fit and the ablation.

**Table S2 of Tiwary et al.** (checked 8 Dec 2026 in `1700014_SM.pdf`): rates k_ij in s⁻¹, row → column. The last three columns follow from the matrix.

| from \ to | 1 | 2 | 3 | 4 | 5 | 6 | lifetime | branching of the exits | MFPT to 6 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | −0.1191 | 0.0596 | 0.0340 | 0.0170 | 0.0085 | 0 | 8.4 s | 2: 50 %, 3: 29 %, 4: 14 %, 5: 7 % | 11.1 s |
| 2 | 0.1328 | −0.8633 | 0.5313 | 0.0664 | 0.1328 | 0 | 1.16 s | 1: 15 %, 3: 62 %, 4: 8 %, 5: 15 % | 4.1 s |
| 3 | 0 | 81.55 | −228.3 | 146.8 | 0 | 0 | 4.4 ms | 2: 36 %, 4: 64 % | 1.8 s |
| 4 | 0 | 941 | 941 | −14110 | 12229 | 0 | 71 µs | 2: 7 %, 3: 7 %, 5: 87 % | 0.59 s |
| 5 | 0 | 0 | 628 | 1885 | −10051 | 7538 | 99 µs | 3: 6 %, 4: 19 %, 6: 75 % | 0.23 s |

- Only 5 → 6 leaves the pocket.
- The MFPT 1 → 6 from the matrix, 11 s, is consistent with their 21 ± 10 s from the 12 direct unbinding times.
- Table S1 (residence times, KS p-values) is an image in the PDF; the lifetimes above come from the diagonal of K.

**Do skipped states mean several pathways?** Not necessarily.
- A coarse-grained 1 → 3 count means the run did not stay in 2 for the commitment time. It may have passed through 2's region quickly, which is the same route.
- Or it may have taken a different order of events (water at T338 before the salt bridge opens), which is a different route.
- Only the trajectories can tell. With the λ above both cases are monotone, so they are not a problem for the sampling.
- The real risk is two routes separated by a barrier that λ does not see (condition 4 of the plan). Check it with the CV pool along the reactive paths of each infinit run.

**Several routes at the same λ: is 1 → 3 really different from 1 → 2 → 3?** (14 Dec 2026)
- *Is αC out in both 2 and 3?* Probably, but it is not established. Tiwary et al. defined the states by clustering in (d, w) from metadynamics; "salt bridge broken, αC out" is their structural reading of state 2, and state 3 is defined by the water at T338. Table S2 says that state 3 never returns to 1 directly (k₃₁ = 0) and goes back to 2 fast (k₃₂ = 82 s⁻¹). That fits a state 3 that still has the salt bridge broken, i.e. "2 plus a broken T338 H-bond".
- *Then 1 → 3 "skipping" 2 is most likely the same route*, passing through 2's region faster than their lag time. Both orders end at λ ≈ 2 where both bonds are broken, and the global λ, being a sum, gives them the same value there. Nothing in λ distinguishes them, which is what we want for sampling.
- *When they would be different:* only in the λ ≈ 0–2 window, if "salt bridge open, T338 intact" and "salt bridge closed, T338 broken" were separated by a barrier, so that paths could not switch between them by shooting. Then the sampled ratio would depend on the initial paths. Note that αC out is only a consequence of an open salt bridge (d_aC tracks d_KE, corr 0.56 in the basin), while T338 is not coupled to it (corr 0.03). An order with T338 first would therefore keep αC in.
- *How to tell from the data:*
  1. For every reactive infinit path, record which ramp starts first (`d_KE` > 0.40 or `d_T338` > 0.50) and `d_aC` at λ ≈ 1.
  2. Per interface, plot the crossing points in (s_KE, s_T338). One cloud: one route. Two separated clouds: two channels.
  3. If two channels: check that shooting moves paths between them (the order label changes along the Markov chain) and seed the full run from both.
- Comparison with the OPLS bound basin: in 500 ns the salt bridge flickered open hundreds of times, with αC moving out a little each time, and T338 never broke. If the pathways follow the basin's fluctuations, the salt bridge goes first.

**Per-basin infinit runs on this λ:**
- Basin i: A = λ < λ_A(i), B = λ > λ_B(i), with λ_A(i) inside the top of basin i's λ range (its p95, so crossings are frequent) and λ_B(i) at the edge of the next level.
  - First run: λ_A = −0.32 (OPLS 500 ns p95, see the calibration above) and λ_B = 0.80.
  - Lower basins count as A, so a return 2 → 1 ends a path as A.
  - Higher levels count as B, so skips end it as B. Label each path end by its λ level and CVs: that is the branching data.
- Seeds for basin i + 1: the endpoints of the reactive paths of run i. Check each with 5–20 ns unbiased MD that it is metastable; merge the basin if it is not.
- The last run goes from the hinge-free/surface level to λ_B = 5 (committed unbound).
- The full StapleTIS run then uses all interfaces at once, from λ_A(1) to 5.

**Provisional:**
- The ramps (a_k, b_k), ε and `d_clear`* = 0.80 nm come from the AMBER bound basin and Tiwary's descriptions. The OPLS 500 ns basin confirms the ramp starts (calibration table above); the ends b_k and `d_clear`* still need the infinit paths and the commitment test.
- Tiwary defined his states in (d, w). Whether his states 2–5 sit at our levels 1–4 is a hypothesis, to be checked on the first infinit paths.
- If a level holds no metastable basin in our force field, it is just a ramp, which is harmless.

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
   - In Tiwary's state network the last pocket step is a single gate: only 5 → 6 (SI Table S2).
     - States 4 and 5 lose different hinge contacts (E339 vs M341); 4 → 5 takes 87 % of the exits from 4.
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
5. **The unbound state B must be committed.** d > 1.8 nm (Tiwary) includes the attractive surface sites of their Fig. 4, from which the ligand may rebind. See "Diffusion after unbinding" for the literature and the full threat assessment.
   - If rebinding from B is not rare, the computed P_cross and k_off are too high.
   - The check is cheap, because surface diffusion is orders of magnitude faster than unbinding. Shoot short unbiased runs (≈ 10–50 ns) from configurations at d = 1.8 nm and count returns to d < 1.0 nm.
   - Move λ_B outwards (e.g. no protein contacts, or d ≥ 2.5–3 nm) until the return probability is negligible.

**Cost.**
- k_off ≈ 0.05 s⁻¹ means ln(1/P_cross) ≈ 25. With pair ratio r ≈ 2–4, that is about 20–25 interfaces on the barriers, plus interfaces inside the 4 intermediates: roughly 30–50 ensembles.
- At about 1000 staples × about 1 ns per ensemble: 30–50 µs. That is about 200+ days on the laptop GPU, or about 3–5 days on 20 HPC GPUs.
- This costs about the same as the per-step runs, but needs no state boundaries and gives one P_cross and one committor dataset.

Plan (updated 8 Dec 2026: no AWH or pulling; every run on the global λ; Aire steps in `aire/AIRE.md`):

1. **Bound basin:** 500 ns on the OPLS-AA/L + TIP4P build (`opls/equil_opls.sbatch`; done 12 Dec 2026, analysed 14 Dec; AMBER: 20 ns done).
   - Gives the state-1 distributions of all CVs and λ_A.
   - Also checks the salt bridge and the hinge and T338 H-bonds.
2. **Per-basin infinit runs** (`aire/prep_infinit.sh`, `aire/infinit.sbatch`): b1 from the bound basin to λ > 0.80, then one run per basin actually reached.
   - Each run: A = its basin and everything below, B = the next level and everything beyond. Skips end as B and are labelled afterwards; that is the branching data.
   - One infinit run cannot span a metastable basin: its full paths would last the basin's lifetime (≥ 71 µs). A short `maxlength` does not change that, it only rejects the progressing paths.
   - Between runs: 5–20 ns unbiased MD from reactive-path ends checks that the next basin is metastable. If it is not, merge it.
   - Exit directions (condition 4): cluster `rel_x/y/z`, `cos_tilt` at the ends of the last runs' reactive paths.
3. **Step 1 → 2 committor test** on b1's paths: does `w_KE` (or `d_KE` + `w_KE`) carry the committor, or does `rmsd_aC`? This is the direct test of the paper's claim.
4. **Commitment test for B** (condition 5) before the last run, whose λ_B = 5.
5. **One StapleTIS run** from state 1 to committed unbound on the same λ, seeded from all infinit runs (`aire/AIRE.md` stage 2). The rate and committor of the whole process; Table S2 via the path ends, as a check.
6. **Ablation (the protocol test):** fit the committor of each step with the full pool, then without the water CVs (`w_*`), then without the water CVs but with histories.

**Reference rates:**
- Tiwary 2017: τ = 21 ± 10 s (OPLS-AA).
- Experiment: about 20 s to 20 min, from indirect or analogue measurements (see "Experimental reference" above).
- A factor of 2–50 is therefore within the experimental spread. The mechanism (the committor) is the robust target; the absolute rate is not.

## Diffusion after unbinding: is it a threat to StapleTIS?

**What is known.**
- **Tiwary et al. 2017.**
  - Fig. 4 shows only frames with d > 1.8 nm: "an interconnected network of domains through which dasatinib moves once unbound".
  - The stabilizing surface contacts "changed from run to run". The time scales "appeared (at least qualitatively)" to be "shorter by several orders of magnitude than the residence time".
  - They note that ignoring this part makes their τ "slightly underestimated". Rebinding is not discussed.
- **Shan et al., *JACS* 133, 9181 (2011)**, unbiased binding of dasatinib and PP1 to Src:
  - The ligands "circled the target protein extensively before finding the binding site". Dasatinib bound in 1 of 4 runs (35 µs total).
  - The surface hot spots are the P-loop, the αC region, the αG helix and a new "G-loop site" between αF/αG. Non-native PP1 poses lasted ≥ 1 µs.
  - Tiwary's surface domains agree "qualitatively" with these.
- **Other systems.**
  - Trypsin–benzamidine: associated (pre-bound) states at 6–15 Å are short-lived, at µs scale (Plattner & Noé, *Nat. Commun.* 2015).
  - sEH inhibitors: "even when the bound state ligand-protein contacts are completely broken, the ligands can still be far from committing to the unbound states". The transition state lies on the protein surface (Bose, …, Dickson, *JACS* 2023).

**So "fast" means µs, not ps.** That is negligible against a 20 s residence time, but it is long compared with a staple (ps–ns). Surface sites are metastable at the scale of a path, not of the rate.

**Threat assessment for StapleTIS:**
1. **Rate definition (B not committed): real, cheap to fix.**
   - TIS requires a committed B (van Erp, Moroni & Bolhuis, *JCP* 118, 7762, 2003). Otherwise returns are counted as new events and k_off is overestimated by 1/p_esc.
     - p_esc is the probability that a ligand at its first crossing of λ_B escapes before re-entering A.
     - In their dimer example the error was a factor 5/4.
   - d > 1.8 nm (Tiwary) includes surface sites next to the pocket mouth, where p_esc may be well below 1.
   - **Fix: the commitment test.**
     - Take the λ_B crossing points of the last ensemble (the correct first-hitting distribution).
     - Shoot 10–50 ns of unbiased MD from each, and count escapes (`d_clear` ≥ 1.0 nm) vs returns (`d` < 1.0 nm).
     - Either multiply the rate by p_esc, or move λ_B outwards until p_esc ≈ 1 and P_cross has plateaued.
   - The box allows this (see "Simulation settings").
2. **Cost (staples stuck on the surface): moderate, controllable.**
   - A staple runs between neighbouring interfaces. If a µs-lived surface site lies inside an interface gap, the staple waits there and hits the `maxlength` cap (100 ns in the template), so moves are rejected.
   - Full paths are much worse:
     - in Abl–imatinib, path lengths beyond 6 Å made ∞RETIS "currently unfeasible" (Vervust et al. 2025);
     - in trypsin, RETIS failed on long paths that REPPTIS handled (Vervust et al., arXiv:2602.12835).
   - Staples cut paths at turns, like REPPTIS, which is why StapleTIS can cope. That holds only if interfaces exist where the ligand lingers.
   - **Fix:** keep λ_B close to the pocket (at commitment, not deep in the surface region); monitor the path length per ensemble.
3. **Memory at the outer interfaces: real if B sits too far out.**
   - On the surface, `d` is ambiguous: the pocket mouth and a C-lobe site can have the same `d`, and lateral surface diffusion does not change it.
   - "Surface site vs solvated, and which site" is then a hidden variable at fixed λ. That breaks the memory loss that the turn-to-turn estimator assumes, exactly in the regime PPTIS warns about: "going downhill without having reached the basin of attraction of the product state" (Moroni, Bolhuis & van Erp, *JCP* 120, 4055, 2004).
   - **Fix:** switch the outer λ to `d_clear`, and stop at the committed boundary.
   - **Test:** split staples at an outer interface by contact state and compare their forward probabilities.
4. **Exit channels: the real threat, and it comes before B.**
   - Exit routes separated by barriers orthogonal to λ (Bolhuis, *JCP* 129, 114108, 2008) are what defeated Abl–imatinib path sampling:
     - wild type escapes under αC, the mutants under the P-loop;
     - no rate converged (Vervust et al. 2025).
   - A committor λ does not help, because q is the same in both channels.
   - **Fix:** map the channels in stage 1; seed staples in every channel; monitor channel fractions and replica round trips per ensemble; if channels do not mix, run them as separate channels and add the rates.

**Verdict.**
- Diffusion *after* commitment is harmless: it lies beyond B and does not enter the rate.
- The surface region becomes a problem only if B is placed inside it (wrong rate, memory loss) or if staples get trapped there (cost). Both are avoided by a committed B close to the pocket, defined by clearance.
- The branching of the exit just before it is the part that can defeat StapleTIS, as it does for trypsin.

## Test run (30 Nov 2026, RTX 2000 Ada laptop GPU)

`runs/equil1`, 54,092 atoms, `-nb gpu -pme gpu -bonded gpu -update gpu`:

| stage | result | speed |
|---|---|---|
| EM | converged (Fmax < 500) in 2873 steps; LINCS bond-rotation warnings only in steps 16–23, on modelled residues (A-loop G421, K423, F424) and R385. These are clashes of the built loop being removed; none in any MD stage. | |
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
| `src_equil_movie.mp4` | OPLS 500 ns bound-basin run: kinase domain + dasatinib, exit direction arrow, λ and d_KE strips with a time cursor (salt-bridge flickers at 67–80, 280–290 and 400–450 ns). The 100 ns version: `src_equil_movie_100ns.mp4` |
| `src_3d_overview.png` | kinase domain with lobes, αC, P-loop, hinge, A-loop, built loops and dasatinib (last production frame) |
| `src_3d_pocket.png` | binding site: K295–E310, T338 + bridging water, E339, M341 hinge H-bonds, DFG, and the CV `d` |
| `src_3d_box.png` | the solvated system (54,092 atoms, 55 Na⁺ / 50 Cl⁻), front half of the water cut away |

## Sources

Added 4 Dec 2026 (set-up comparison, force fields, surface diffusion; full texts read unless marked):
- Mondal, Friesner, Berne, Role of desolvation in thermodynamics and kinetics of ligand binding to a kinase, *JCTC* 10, 5696 (2014) — [PMC4263462](https://pmc.ncbi.nlm.nih.gov/articles/PMC4263462); its SI has the full OPLS dasatinib topology. The Sci. Adv. 2017 SI (`1700014_SM.pdf`, Tables S1–S2, fig. S3) via Europe PMC.
- Shan, Kim, Eastwood, Dror, Seeliger, Shaw, How does a drug molecule find its target binding site? *JACS* 133, 9181 (2011) — [PMC3221467](https://pmc.ncbi.nlm.nih.gov/articles/PMC3221467).
- Shan et al., *PNAS* 106, 139 (2009): the k_on ≈ 5 µM⁻¹ s⁻¹ measured on Abl.
- Lyczek et al., *PNAS* 118, e2111451118 (2021): dasatinib dissociation from Abl in cells, t½ 64 min.
- Mondal, Tiwary, Berne, *JACS* 138, 4608 (2016); Shinobu, Re, Sugita, bioRxiv 2022.10.25.513784; Sohraby et al., *Bioinformatics* 36, 4714 (2020); Zhong et al., *IJMS* 25, 10477 (2024).
- Aldeghi, Gapsys, de Groot, *ACS Cent. Sci.* 5, 1468 (2019) and 4, 1708 (2018): force-field comparison and consensus for ΔΔG.
- Debiec, Gronenborn, Chong, *JPCB* 118, 6561 (2014): salt-bridge strength across force fields (cited by Tiwary 2017; not read).
- Kokh et al., *JCP* (2020), arXiv:2006.11066: thermostat/engine effect on RAMD residence times.
- Shekhar, Smith, Seeliger, Tiwary, *Angew. Chem. Int. Ed.* 61, e202200983 (2022); Vervust, Zhang, Riccardi, van Erp, Ghysels, *Biophys. J.* (2025), [arXiv:2504.14722](https://arxiv.org/abs/2504.14722): Abl–imatinib unbinding, parallel exits, path lengths.
- Vervust et al., [arXiv:2602.12835](https://arxiv.org/abs/2602.12835) (trypsin, REPPTIS path lengths).
- Plattner & Noé, *Nat. Commun.* 6, 7653 (2015); Bose, …, Dickson, *JACS* 145 (2023) (ChemRxiv version read); Votapka et al., SEEKR, *JPCB* 121, 3597 (2017).
- van Erp, Moroni, Bolhuis, *JCP* 118, 7762 (2003) (committed states); Moroni, Bolhuis, van Erp, *JCP* 120, 4055 (2004) (PPTIS memory loss); Bolhuis, *JCP* 129, 114108 (2008) (channels in TIS).

- Tiwary, Mondal, Berne, How and when does an anticancer drug leave its binding site? *Sci. Adv.* 3, e1700014 (2017) — [PMC5451192](https://pmc.ncbi.nlm.nih.gov/articles/PMC5451192)
- Mondal, Friesner, Berne, Role of protein flexibility in kinase–inhibitor binding (system preparation of the above) — *JCTC* 10, 5696 (2014), [PMC4263462](https://pmc.ncbi.nlm.nih.gov/articles/PMC4263462)
- Getlik et al., Hybrid compound design to overcome the gatekeeper T338M mutation in cSrc, *J. Med. Chem.* 52, 3915 (2009) — [PDB 3G5D](https://www.rcsb.org/structure/3G5D) (chicken c-Src 251–533, S345C, dasatinib)
- Kwarcinski et al., *ACS Chem. Biol.* 11, 1296 (2016): slow dasatinib-analogue dissociation from Src.
- Copeland, Pompliano, Meek, Drug–target residence time and its implications for lead optimization, *Nat. Rev. Drug Discov.* 5, 730 (2006).
- Rogal, Bolhuis, Multiple state transition path sampling, *J. Chem. Phys.* 129, 224107 (2008) — the state-to-state combination used in the plan.
- Background on dasatinib (approval 2006; BCR-ABL/Src-family/c-KIT/PDGFR/EPHA2 targets; type I binding; ABL T315I resistance): FDA Sprycel label and standard reviews. Check the specific citations before reusing them in a paper.

Added 10 Dec 2026 (structure choice; web search, abstracts and database entries, not full texts):
- Cowan-Jacob et al., The crystal structure of a c-Src complex in an active conformation suggests possible steps in c-Src activation, *Structure* 13, 861 (2005) — [PDB 1Y57](https://www.rcsb.org/structure/1Y57), ligand [MPZ](https://www.rcsb.org/ligand-validation/1Y57/MPZ) (des-methyl imatinib).
- Shukla, Meng, Roux, Pande, Activation pathway of Src kinase reveals intermediate states as novel targets for drug design, *Nat. Commun.* 5, 3397 (2014) — [PMC4465921](https://pmc.ncbi.nlm.nih.gov/articles/PMC4465921/).
- Meng, Shukla, Pande, Roux, Transition path theory analysis of c-Src kinase activation, *PNAS* 113, 9193 (2016) — [PMC4995974](https://pmc.ncbi.nlm.nih.gov/articles/PMC4995974).
- Chicken vs human sequence: UniProt [P00523](https://www.uniprot.org/uniprotkb/P00523) and [P12931](https://www.uniprot.org/uniprotkb/P12931).
- Other dasatinib-kinetics work found in the search (not read): Re, Oshima, Kappel, Sugita, *PNAS* 116, 18404 (2019) (gREST/REUS, c-Src–PP1/dasatinib); Frontiers Mol. Biosci. 9, 899805 (2022) (2D gREST/REUS protocols); supervised MD of dasatinib unbinding, *J. Biomol. Struct. Dyn.* 40 (2022); scaled MD residence times (ResearchGate 329333365; dasatinib τ = 42 s quoted, source not verified). No path-sampling (TIS family) study of dasatinib unbinding was found.

Water-model properties (cited from memory, not re-read; check before quoting numbers):
- Mahoney, Jorgensen, *J. Chem. Phys.* 114, 363 (2001): self-diffusion of TIP3P, TIP4P, TIP5P.
- González, Abascal, *J. Chem. Phys.* 132, 096101 (2010): shear viscosity of rigid water models.
- Vega, Abascal, *Phys. Chem. Chem. Phys.* 13, 19663 (2011): review of rigid non-polarizable water models.
- Izadi, Anandakrishnan, Onufriev, *J. Phys. Chem. Lett.* 5, 3863 (2014): OPC.
- Tian et al., *J. Chem. Theory Comput.* 16, 528 (2020): ff19SB (recommended with OPC).
- Huang et al., *Nat. Methods* 14, 71 (2017): CHARMM36m.
- Ahmed, Papaleo, Lindorff-Larsen, Paci, How well do force fields capture the strength of salt bridges in proteins?, *PeerJ* 6, e4967 (2018) (read).
- Abriata, Dal Peraro, Assessment of transferable forcefields for protein simulations attests improved description of disordered states and secondary structure propensities, and hints at multi-protein systems as the next challenge for optimization, *Comput. Struct. Biotechnol. J.* 19, 2626 (2021) (abstract only).
- Competing-interest statements: Tiwary et al. *Sci. Adv.* 2017 and Mondal et al. *JCTC* 2014 (read in full text, Europe PMC).

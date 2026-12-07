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
| reference kinetics | τ = 21 ± 10 s (Tiwary 2017, OPLS-AA/L + TIP4P); experiment between about 20 s and 20 min, but no direct k_off for unlabelled dasatinib on c-Src (see "Experimental reference") |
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
  - LJ types, 59 atoms with charges (the sum is 0.000), 62 bonds (correct for 59 atoms in 4 rings), 107 angles, 149 Ryckaert–Bellemans dihedrals and 17 impropers;
  - atom names identical to the 3G5D ligand.

  It can be transcribed into an `.itp` (scriptable from the PDF text, then checked term by term and by minimizing the crystal pose).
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
- **Chain B over chain A:** see the table. Same pose, three fewer modelled residues. Their numbering points to chain A, so use chain A for an exact reproduction.
- **Loops built rather than left open:** open gaps would add six artificial charged termini (two per gap), two of them about 0.7 nm from the ligand (the P-loop gap 277–279). The built residues come from the 3G5D SEQRES (= UniProt P00523), and they too built the loops. The A-loop (411–423) conformation is a guess in both cases; its slow drift is tracked by `rmsd_Aloop`.
- **S345C reverted:** experiments on the wild-type enzyme are the reference. The effect is expected to be small (solvent side of the hinge), but it is untested.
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

infretis defines A and B **by λ only** (λ < λ_A, λ > λ_B). For each stage, the λ boundaries must therefore coincide with the state definitions in CV space. Check this on the exploration data: every configuration with λ < λ_A must be in the stated A, and every configuration with λ > λ_B must be committed to B.

The thresholds below are **provisional**. They come from the 20 ns bound basin (`cvs_prod.txt`; percentiles 50 / 95 / 99 / max) and from Tiwary's state descriptions. Stage 1 recalibrates them.

| stage | goal | A | B | λ (interfaces) | CVs for analysis and the committor fit |
|---|---|---|---|---|---|
| 0. bound basin (done, 20 ns) | λ_A, CV baselines, slow side motions | — | — | — | all; gives the percentiles used below |
| 1. exploration: ~10 AWH runs on `d`, plus unbiased MD from intermediates | order of events, state definitions, exit channels, initial paths, commitment test for B | — | — | — | all, plus the new `w_T338_ins`, `d_clear` |
| 2. step 1 → 2, the salt-bridge "water switch" | committor test of the paper's central claim | state 1: `d_KE` < 0.35 (bound: 0.28 / 0.39 / 0.47 / 0.53; the one 2 ns opening lies above 0.35) with `d` < 0.36 | state 2: `d_KE` ≳ 0.7 **and** `w_KE` ≥ 1 **and** αC out (`rmsd_aC` > 0.35 or `d_aC` beyond its bound max of 1.23) | `d_KE` | `d_KE`, `w_KE`, `d_aC`, `rmsd_aC`, `d_DFG`, `w_site`, `w_TB`. Order check: `d_T338`, `w_T338`. Side motions: `rmsd_Ploop`, `rmsd_Aloop`. Stays bound: `d` |
| 3. step 2 → 3, water at the gatekeeper | does the inserted T338 water carry the committor? | state 2 (from stage 2) | state 3: `d_T338` ≥ 0.6 (bound max 0.54) **with** an inserted water (`w_T338_ins` ≥ 0.5) | `d_T338` | `d_T338`, `w_T338`, `w_T338_ins`, `d_E339`, `w_site`, `w_lig`, `lig_rmsd`, `cos_tilt`. Whether the salt bridge stays open: `d_KE`, `w_KE` |
| 4. steps 3 → 4/5, the hinge | which hinge contact goes first (E339 vs M341) | state 3 | states 4 ∪ 5: one hinge H-bond broken, `max(d_M341_N, d_M341_O)` ≥ 0.5 (bound max 0.45 / 0.38) or `d_E339` ≥ 0.65 (bound max 0.54) | `d` | `d_M341_N`, `d_M341_O`, `d_E339`, `d`, `n_contact`, `w_lig`, `rel_x/y/z`, `cos_tilt`, `d_Ploop`, `rmsd_Ploop` |
| 5. exit, 4/5 → unbound | exit channels; a committed B | states 4/5 | **committed unbound**: `d_clear` ≥ c*, with c* (0.6–1.0 nm) from the commitment test. Also report Tiwary's d > 1.8 nm for comparison. | `d` up to about 1.2 nm, then `d_clear` (one continuous λ) | `d`, `d_clear`, `n_contact`, `w_lig`, `rel_x/y/z` (channel label), `cos_tilt`, `d_Ploop`, `rmsd_Ploop`, `rmsd_aC` |
| 6. global StapleTIS (OP loop) | one P_cross and one committor data set for the whole unbinding | state 1 | committed unbound (as stage 5) | pass 1: path CV `s` through the state centroids, or the stitched per-step λ's; later passes: the learned ln q (+ ε·s inside plateaus) | full pool + new CVs; histories for the ablation |

**New CVs needed (not yet in `src_orderp.py`):**
- `w_T338_ins`: waters *between* T338 OG1 and ligand N2, Σ_O s(r_O–OG1 + r_O–N2 − `d_T338` − 0.10).
  - It is ≈ 1 only for a water near the OG1–N2 segment, which is the insertion of state 3.
  - It is ≈ 0 for the side-on bridging water that is present in the bound basin. That is why `w_T338` (≈ 0.88 when bound) cannot mark state 3.
- `d_clear`: minimum ligand–protein heavy-atom distance, i.e. the clearance. Use it for B and for the outer part of λ. Unlike `d`, it is not ambiguous on the protein surface.
- `s`, `z`: a path CV through the state centroids, for the first global pass.
- Channel label: not a CV per frame. Cluster `rel_x/y/z` at the first crossing of d ≈ 1.0–1.2 nm into exit channels (hinge/solvent front, under the P-loop, along αC). Use it to monitor channel fractions per ensemble.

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
5. **The unbound state B must be committed.** d > 1.8 nm (Tiwary) includes the attractive surface sites of their Fig. 4, from which the ligand may rebind. See "Diffusion after unbinding" for the literature and the full threat assessment.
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

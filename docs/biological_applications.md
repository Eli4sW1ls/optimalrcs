# Biological validation systems for the committor protocol

*Literature scan, 27 Nov 2026. Goal: pick (i) a small system whose committor variables are largely known, and
(ii) a biologically or clinically relevant system (ideally cancer-related) where the protocol fills a real gap.
Histories are expected to make up for missing CVs, so a system with partially known CVs is acceptable, and even
preferred, for testing that claim.*

Caveat: several 2026 preprints were read only as abstracts or snippets (marked *(abstract only)*). "No study
found" means a targeted search did not turn one up, not that none exists.

---

## 1. Recommendation in one table

| Role | System | Why | Main risk |
|---|---|---|---|
| **Toy / ground truth** | Hydrophobic cavity + C60 in water (Berne model) | The literature disagrees on whether pocket water belongs in the RC: SGOOP says yes when the ligand is held on the axis, ≈ no when free. Cheap. **Set up in `examples/systems/cavity_fullerene/`.** | Not biological; the original SI parameters were not accessible, so the model is a reconstruction |
| **Simple + relevant (cancer)** | **5-ALA (and its esters) permeating a DPPC bilayer** | Prodrug for photodynamic therapy and fluorescence-guided tumour surgery. All-atom ∞RETIS data already exist at UGent (Safaei, Ghysels, van Erp). The order parameter so far is z only; metastable headgroup states are known. No committor analysis exists. | Is "z plus a few CVs" too easy? The ester series (MAL, HAL) adds the transferability test |
| **Complex, methods benchmark** | Trypsin–benzamidine | Your data exist. Water-controlled exit routes (Ansari 2022). REPPTIS underestimates k_off (Vervust, Wils et al. 2026). | Crowded: AIMMD with a GNN committor is within 1.7× of experiment (Lichtinger & Covino 2026) |
| **Complex + cancer (flagship)** | **HSP90 N-terminal domain + resorcinol-type inhibitors**, or **c-Src–dasatinib** | Cancer targets. Hypotheses about the mechanism already exist (HSP90: α3 loop-vs-helix conformation and hydration; Src: a water molecule entering a salt bridge as the "switch"). Large experimental k_off datasets exist (HSP90). No committor or TIS study found. | Residence times of seconds or longer: needs many interfaces and/or a fast-dissociating ligand from the series |

A bridge option between trypsin and a cancer target is **urokinase (uPA) with amidine inhibitors**. uPA is a
metastasis target with a trypsin-like S1 pocket, and its amidines form the same Asp189 salt bridge as benzamidine.
No unbinding simulation was found, but kinetic data are also scarce.

---

## 2. Toy system: hydrophobic cavity + fullerene (set up)

- **Model:** Mondal, Morrone & Berne, PNAS 2013. The wall/pocket construction goes back to Setny, Baron &
  McCammon, JCTC 2010: a hemispherical pocket in an HCP "paraffin" wall with σ = 0.4152 nm and
  ε = 0.0024 kJ/mol on a 0.125 nm grid, in TIP4P water.
- **What is known (Tiwary, Mondal, Morrone & Berne, PNAS 2015):**
  - Ligand held on the axis: a sharp dewetting transition at 1.15–1.25 nm. The barrier is ≈ 80 kJ/mol (≈ 30–35 k_BT), ΔG = −72.5 kJ/mol, and τ_unbind ≈ 3.9×10³ s (from infrequent metadynamics).
  - Ligand free: unbinding is ≈ 20× faster (≈ 200 s) along an off-axis path. Wetting becomes continuous.
- **The RC question (Tiwary & Berne, JCP 2016, SGOOP):**
  - Axial case: RC = z + 0.075·w, where w is the pocket water count.
  - Free case: RC = z + 0.6·ρ + ≈0·w.
  - So water matters only when steric constraints force a dewetting step. A validated committor (and its error far from the TS, via TIS) would settle whether "≈0·w" holds or reflects SGOOP's linear basis.
- **Test design:**
  1. Fit the committor on {d, z, ρ, w_cav, w_shared, n_lig}.
  2. Refit with w removed.
  3. Refit with w removed but histories added.
  4. Compare the axial case (pull restraint) with the free case.
- **Setup notes:** see `examples/systems/cavity_fullerene/README.md`. The ligand LJ, the pocket radius and the
  cavity-atom shell are choices made here because the Berne SI was paywalled. Calibrate the binding free energy
  against ΔG ≈ −70 kJ/mol before quoting any comparison.

---

## 3. Simple, clinically relevant: 5-ALA permeation (recommended)

- **Relevance:** 5-aminolevulinic acid is converted in cells to protoporphyrin IX, the photosensitiser in
  photodynamic therapy. ALA and its esters are used clinically:
  - 5-ALA (Gleolan) for fluorescence-guided glioma surgery
  - methyl-ALA (MAL) for PDT of actinic keratosis and basal-cell carcinoma
  - hexyl-ALA (HAL) for detecting bladder cancer

  Poor membrane uptake of the zwitterionic ALA is the known bottleneck, and esterification is the standard fix.
- **What exists:**
  - Safaei, Ghysels, van Erp et al., *J. Phys. Chem. B* 2025, "Exact Kinetics of Drug Permeation Using TIS": ∞RETIS of 5-ALA across DPPC (CHARMM36, TIP3P, 323 K, NPT). The order parameter is the membrane-normal distance. Converging it took weeks of path sampling.
  - Ghysels et al., *PRR* 2021: exact permeability from RETIS. *Biophys. J.* 2023: REPPTIS for ibuprofen, which has metastable states caused by the polar group.
  - HRETIS (arXiv 2607.07453, 2026): Martini 3 beads as a coarse-grained analogue of 5-ALA.
  - Van Erp et al., arXiv 2602.05793: history-dependent free energies, reanalysing the 5-ALA trajectories.
  - Older MD work: Me-ALA predicted to permeate better than ALA (fewer H-bonds). Oxime derivatives: *Theor. Chem. Acc.* 2016.
- **What is known about the CVs:** z alone is adequate for small nonionic permeants but not for charged or
  zwitterionic ones. Those need water-defect or headgroup coordinates (Hub's chain coordinate; Bubnis et al. 2020
  committor tests for pore defects). For 5-ALA the likely extra variables are:
  - orientation of the amine/carboxylate axis
  - H-bonds to phosphate/choline
  - the number of waters carried along (a water "finger")
  - local membrane thickness
- **Gap:** no committor for drug permeation beyond z, and no study connecting the metastable headgroup states
  to a mechanism. The existing trajectories can be reanalysed directly (order.txt plus coordinates), so this
  costs little.
- **Validation:**
  1. Reproduce the published permeability.
  2. Show that a committor on z alone fails near the headgroups and that histories or extra CVs fix it.
  3. Transfer to MAL/HAL, where the experimental ranking of lipophilicity and uptake is known qualitatively.

**Simpler permeation fallbacks:** Martini 3 P2–P5/C6 beads through DPPC (HRETIS 2026), or lipid flip-flop.
Post & Hummer (*Nat. Commun.* 2025, AIMMD) found four flip-flop mechanisms, with different winners in Martini and
all-atom models. Both have the advantage that the variables are physically obvious.

---

## 4. Complex and cancer-relevant candidates

### 4a. HSP90 N-terminal domain + inhibitors (recommended flagship)
- **Relevance:** HSP90 is a chaperone for many oncogenic clients. Resorcinol-type inhibitors (ganetespib,
  luminespib) reached the clinic, and pimitespib is approved in Japan for GIST.
- **What is known:**
  - Amaral, Kokh, Wade et al., *Nat. Commun.* 2017 (k_on/k_off and thermodynamics for many ligands): ligands that bind the α3-helical conformation dissociate slowly and bind entropically; "loop binders" dissociate faster.
  - Kokh et al. τRAMD (70 ligands): transient polar contacts and steric hindrance set k_off.
  - Wolf, Stock et al. (dcTMD, *Nat. Commun.* 2020): the Asp93 H-bond persists along the exit path, and changes in friction coincide with hydration-shell rearrangement.
  - Also: scaled MD across three orders of magnitude in residence time (Schuetz et al.), SEEKR2 milestoning, and a QSKR model on 132 ligands.
- **Candidate CVs:** ligand–Asp93 distance, α3 helicity or loop state (around L107), water bridges via Thr184
  and the conserved waters, ligand hydration.
- **Gap:** no committor or path-sampling study found. Two mechanistic claims compete (protein conformation vs
  hydration and friction). Measured k_off across a ligand series allows validation against experiment beyond a
  single number.
- **Practicality:** about 30–40k atoms in GROMACS (amber/charmm). **Pick a fast-dissociating "loop binder"** from
  the Amaral/Schuetz series so that TIS is feasible; check the k_off values in the SI before committing.

### 4b. c-Src–dasatinib
- **What is known:** Tiwary, Mondal & Berne, *Sci. Adv.* 2017, "How and when does an anticancer drug leave its
  binding site?": 12 unbinding trajectories from infrequent metadynamics, residence time ≈ 21 ± 10 s, consistent
  with experiment. **A water molecule entering a salt bridge acts as the switch** for dissociation, and several
  metastable intermediates appear.
- **Gap:** the water-switch claim comes from biased dynamics along a hand-chosen CV. A committor or TIS test
  is exactly what it lacks.
- **Risk:** τ ≈ 20 s with metastable intermediates means long paths (REPPTIS or memory-reduced territory, like
  trypsin).
- **Relevance:**
  - Dasatinib is an approved CML / Ph+ ALL drug (BCR-ABL + Src family).
  - The T338 step of the mechanism involves the gatekeeper residue: Src T338 is the equivalent of ABL T315, and T315I causes clinical resistance.
  - The salt bridge, αC, hinge and DFG are conserved across the kinome, so CVs found here transfer to other kinases.
  - Residence time drives kinase drug design.
  - Details are in the README section "Why this system".
- **Set up (30 Nov 2026):** [examples/systems/src_dasatinib](../examples/systems/src_dasatinib/README.md).
  - System: 3G5D chain B with the loops built, amber99sb-ildn + GAFF2/AM1-BCC + TIP3P, 54k atoms.
  - CV pool: 23 columns (salt bridge + bridging water, T338 water, hinge, αC, loops).
  - Plan: state 3 lives about 4 ms, so full-path TIS/RETIS from bound to unbound is infeasible.
    - Per-step infinit runs (water switch 1 → 2, then 3 → 4 → 5 → 6) are connected at shared state boundaries.
    - They are then run as one StapleTIS run on a global λ. Staples are cut at turns, so dwells inside intermediates are cut too, provided λ varies inside them.
    - Fallback: combine the steps through a master equation.
  - Numbering: Tiwary's residue numbers are offset by 264 (Thr74 = T338, Glu46 = E310, Met77 = M341).

### 4c. Trypsin–benzamidine, as the benchmark that leads to uPA
- **What is known:**
  - Ansari, Rizzi & Parrinello, *Nat. Commun.* 2022: water opens two exit routes whose k_off differs by about 10×.
  - Tiwary et al. *PNAS* 2015: committor-based TS ensemble from metadynamics. Plattner & Noé 2015 (MSM).
  - Vervust, Wils et al., *JCTC* 2026: REPPTIS plus MSM path lengths; k_off underestimated.
  - Lichtinger & Covino 2026 (AIMMD with a descriptor-free GNN committor, plus a bias inside the bound well): ≈ 1.7× from experiment; standard AIMMD is about 100× off *(abstract and summary only)*.
- **Gap that is still open:** a committor per exit route plus histories to explain *why* a distance-based
  REPPTIS is off. The likely cause is the water and route-choice variables missing from the order parameter.
- **Cancer extension:** uPA (urokinase) with amidine inhibitors. The S1 pocket chemistry is the same (Asp189
  salt bridge; the extra Ser190 H-bond gives selectivity). No unbinding simulations were found.

### 4d. Others considered
| System | Status | Verdict |
|---|---|---|
| ABL–imatinib (CML) | Shekhar & Tiwary: separate exit pathways in wild type vs mutant, k_off differs about 10×. RETIS/REPPTIS (arXiv 2504.14722): parallel paths and orthogonal barriers prevent convergence | Outlook application, not validation |
| CDK2 inhibitors (roniciclib series) | WT-metaD relative residence times (R² = 0.83 vs experiment). Phe80/Lys33/Asp145 hydration network; two routes. UCL group: string method + ML RC | Plausible second cancer target; less studied mechanistically |
| BRD4 bromodomain (BET inhibitors) | ZA-loop gating (L92/L94/Y97), conserved water network, WExplore pathways for MS436 | Fast-off fragments make it feasible; water network is a clear CV; thin RC literature |
| MDM2–p53 peptide or nutlin | Phe19/Trp23/Leu26 insertion as obvious CVs. Mostly PMF/steered-MD and BD association studies | Peptide unbinding is multi-step; large system |
| T4 lysozyme L99A–benzene | 4–5 exit routes; helix gating; k_off reachable. Route populations disputed (FGH route in metaD vs τRAMD) | Good non-cancer intermediate; no committor study found |
| KcsA K⁺ conduction | No committor work; strongly force-field dependent | Too risky |

---

## 5. Competing and adjacent committor work (2024–2026)

- **Breebaart, Lazzeri, Covino & Bolhuis**, *PRL* 2026 (arXiv 2507.04052): AIMMD-TIS with isocommittor
  interfaces and a reweighted path ensemble; CB7–B2 with 14 descriptors reduced to 7; committor resolved down
  to p_B ≈ 10⁻¹⁵.
- **Lichtinger & Covino**, arXiv 2607.15101: descriptor-free equivariant GNN committor shared across systems
  (calixarene, trypsin) *(abstract only)*.
- **Kang, Trizio & Parrinello**, *Nat. Comput. Sci.* 2024; Trizio et al. 2024 (log-committor as a CV); Kang
  et al. 2025 ("Committors without descriptors", GNN). Calixarene GNN committor (arXiv 2606.31832).
- **Jung et al.**, *Nat. Comput. Sci.* 2023 (AIMMD): ions, hydrates, polymer, Mga2 in a membrane. **Post &
  Hummer** 2025 (flip-flop, nanoporation). Committor-based sampling of stalk formation (arXiv 2607.20122).
- **Minh & Sarupria**, *KIM Review* 2026: criticise how loosely AIMMD committors are validated, and data
  imbalance away from the TS. **This is the opening for TIS with histories:** validated committors from the
  states to the TS, with error bars.

---

## 6. Proposed validation design (applies to every system)

1. **Ground-truth set:** fit with the full descriptor set (known important variables included).
2. **Ablation:** remove the key variable (pocket water for the cavity; headgroup H-bonds/water finger for 5-ALA;
   α3 state or water bridge for HSP90; water switch for Src).
3. **Recovery:** refit with histories instead. The claim to demonstrate is that histories recover the committor
   quality (and the rate) lost in step 2.
4. **Kinetics:** compare rates against experiment (5-ALA permeability; HSP90 or Src k_off) and against the
   published biased or AIMMD estimates.

Suggested order: cavity–C60 (now) → 5-ALA reanalysis (existing data, cheap) → trypsin per-route committor
(existing data) → HSP90 fast-off ligand (new production).

---

## 7. Pathway multiplicity of the candidates (added 30 Nov 2026)

**What matters for StapleTIS is not the number of exits but whether shooting can move paths between them.**
- **Harmless:**
  - a *continuum* of exit points (a wide mouth, lateral position in a membrane);
  - *symmetry-equivalent* channels (two identical portals);
  - channels that *branch right at the bound state*, where every path starts, so one shot from early in a path switches channel.
- **Hard:**
  - channels separated by an **orthogonal barrier or a slow variable**: loop or helix gating, or a long-lived intermediate on only one channel.
  - The channel populations in the path ensemble then do not relax, and both k and q are biased (see [trypsin_strategy.md](trypsin_strategy.md) §4).

| System | Pathways | Type | StapleTIS risk | Verdict |
|---|---|---|---|---|
| Cavity + C60, axial | 1 | single (constrained) | none | toy; set up |
| Cavity + C60, free | off-axis route 20× faster than axial | rotational continuum in (z, ρ) | low | toy |
| **Octa-acid hosts (OAH, OAMe/TEMOA) + SAMPL5 guests** | **1 portal** (deep cavitand, closed bottom) | single, **multi-step**: intermediates labelled by the cavity water count; residence time tracks the time water stays trapped in the cavity (Debnath & Parrinello) | low | **best single-pathway host–guest**: water CVs known (Rizzi 2021), 12 host–guest pairs, published GAMBES rates to compare against |
| CB7–B2 | 2 portals | symmetry-equivalent, branch at the bound state | low (use the symmetric λ = \|z\|) | benchmark vs Breebaart (AIMMD-TIS) |
| β-cyclodextrin | 2 rims, not equivalent; "multiple pathways" (Tang & Chang) | branch at the bound state; which rim each route uses is not confirmed | low–medium | optional |
| **5-ALA / esters through DPPC** | 1 (lateral continuum) | single; metastable headgroup states are *sequential*, not parallel | low | **keep as the cancer-relevant simple case** |
| Martini permeants | 1 | single | low | cheap fallback |
| Lipid flip-flop | 4 mechanisms (Post & Hummer) | distinct, separated by membrane rearrangement (tunnelling vs pore) | high | not for validation |
| **Gramicidin A, K⁺/Na⁺ permeation** | **1 (single-file pore)** | single; known variables: ion z, water wire, carbonyl libration; no committor work found | low | single-pathway biological option (not cancer) |
| KcsA conduction | 1 pore, several knock-on mechanisms | mechanistic variants, force-field dependent | high | no |
| **c-Src–dasatinib** | ordered metastable intermediates inside the pocket; the final exit branches (states 3/4/5 → 6) and is followed by run-dependent surface diffusion (Tiwary Fig. 4); 12/12 metaD runs unbound; water entering the Glu–Lys salt bridge as the switch | sequential early steps, possibly parallel at the exit (exit directions not characterized) | medium (long paths: StapleTIS / master equation) | **cancer target; channels at the exit to be checked** |
| HSP90 N-terminal domain | one main route plus a slower route under α-helix 3 (τRAMD, one compound) | distinct, gated by the α3 loop-vs-helix state | medium | pick a loop binder with a fast k_off |
| Carbonic anhydrase II (model for cancer targets CA IX/XII) | conical pocket with one mouth; steered MD gives 6 routes over the mouth, one dominant (the substrate path) | near-continuum at the mouth | low–medium | cancer-related single-mouth option; **Zn²⁺ force field** and slow sulfonamide k_off are the caveats; weak coumarin-type inhibitors unbind fast |
| FKBP12 + small ligands | wide, shallow pocket; exit points form a cloud (WExplore, von Mises–Fisher fits) | continuum | low | simple protein–ligand single-exit case; ns–µs unbinding |
| MDM2–nutlin | open groove plus a disordered lid; no unbinding-pathway study found | probably continuum, lid as slow variable | unknown | cancer target; open question |
| BRD4–inhibitors | one pocket opening (ZA/BC loops); WExplore work focuses on poses; channel multiplicity not reported | probably single, ZA-loop gating | unknown | cancer target; needs a check |
| Trypsin–benzamidine | 2 main + 2 rare (REVO only) | distinct, loop-gated; pathway 1 has a long intermediate | **high** | per-channel plan ([trypsin_strategy.md](trypsin_strategy.md)) |
| T4L L99A–benzene | 4–5 routes | distinct, helix-gated | high | no |
| CDK2 inhibitors | 2 routes (αD helix vs β1/β2) | distinct | high | no |
| ABL–imatinib | ≥ 2, differ between wild type and mutant | distinct, large conformational change | very high | outlook only |

**Single-pathway shortlist:**
1. Octa-acid host–guest (simple; known water CVs; reference rates). Set up for OAH–G4, the slowest of the 12 published pairs (k_off ≈ 120 s⁻¹, residence time 8 ms): `examples/systems/octa_acid`.
2. 5-ALA permeation (cancer-relevant; existing ∞RETIS data).
3. c-Src–dasatinib (cancer target; sequential intermediates inside the pocket, so long paths; the exit step may branch, so channel mixing must be checked there).
4. Optionally FKBP12 fragments (cheap protein–ligand) or gramicidin A (ion channel).

CA IX/XII would be the cancer-relevant single-mouth enzyme, but only with a validated Zn²⁺ model.

---

## Sources

**Host–guest, toy and committor methods**
- Breebaart et al., Understanding reaction mechanisms from start to finish — [arXiv 2507.04052](https://arxiv.org/abs/2507.04052), [PRL](https://journals.aps.org/prl/abstract/10.1103/lk32-njx7)
- Rizzi, Bonati, Ansari, Parrinello, The role of water in host–guest interaction — [Nat. Commun. 2021 (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC7782548)
- Tiwary, Mondal, Morrone, Berne, Role of water and steric constraints in cavity–ligand unbinding — [PNAS 2015 (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC4593114), [arXiv 1507.02985](https://arxiv.org/abs/1507.02985v1)
- Tiwary & Berne, How wet should be the reaction coordinate for ligand unbinding? — [arXiv 1605.07090](https://arxiv.org/pdf/1605.07090)
- Mondal, Morrone, Berne, How hydrophobic drying forces impact the kinetics of molecular recognition — PNAS 110, 13277 (2013), doi:10.1073/pnas.1312529110 (SI not accessible)
- Setny, Baron, McCammon, How can hydrophobic association be enthalpy driven? — JCTC 6, 2866 (2010), doi:10.1021/ct1003077 (wall/pocket parameters)
- Beyerle & Tiwary, thermodynamically optimized ML RCs for hydrophobic ligand dissociation — [arXiv 2310.03819](https://ar5iv.labs.arxiv.org/html/2310.03819)
- Kang, Trizio, Parrinello, Computing the committor with the committor — [arXiv 2401.05279](https://arxiv.org/abs/2401.05279); Trizio et al. — [arXiv 2410.17029](https://arxiv.org/pdf/2410.17029); Committors without descriptors — [arXiv 2510.18018](https://www.arxiv.org/pdf/2510.18018)
- Navigating committor landscape of biomolecules (calixarene GNN) — [alphaxiv 2606.31832](https://www.alphaxiv.org/abs/2606.31832)
- Lichtinger & Covino, Accelerated descriptor-free path sampling for protein–ligand binding kinetics — [arXiv 2607.15101](https://papers.cool/arxiv/2607.15101)
- Jung et al., Machine-guided path sampling (AIMMD) — [Nat. Comput. Sci. 2023 (PMC)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10766509/)
- Minh & Sarupria, Path sampling for rare events boosted by ML — [arXiv 2602.05167](https://arxiv.org/abs/2602.05167v1)

**Permeation and membranes**
- Ghysels, Roet, Davoudi, van Erp, Exact non-Markovian permeability from rare event simulations — [PRR 2021](https://doaj.org/article/9c75e3992ce1486b82261f8d214100dd)
- RETIS/REPPTIS permeability (ibuprofen/DPPC) — [Biophys. J. 2023 (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10398259)
- Safaei, Ghysels, van Erp et al., Exact kinetics of drug permeation using TIS (5-ALA) — [J. Phys. Chem. B 2025](https://pubs.acs.org/doi/10.1021/acs.jpcb.5c05025)
- HRETIS (Martini 3 permeants in DPPC) — [arXiv 2607.07453](https://arxiv.org/html/2607.07453)
- Generalized path reweighting and history-dependent free energies — [arXiv 2602.05793](https://arxiv.org/pdf/2602.05793)
- Permeability of 5-ALA oxime derivatives — [Theor. Chem. Acc. 2016](https://link.springer.com/article/10.1007/s00214-015-1798-0)
- Bubnis & Grubmüller, poration paths, committor analysis — [Biophys. J. 2020](https://www.em.mpg.de/634626/Bubnis_2020_Biophys.pdf)
- Post & Hummer, AI-guided TPS of lipid flip-flop and nanoporation — [PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12780044/), [arXiv 2502.11894](https://arxiv.org/abs/2502.11894)
- Let's stalk about membranes — [arXiv 2607.20122](https://arxiv.org/pdf/2607.20122)

**Protein–ligand, cancer targets**
- Ansari, Rizzi, Parrinello, Water regulates the residence time of benzamidine in trypsin — [Nat. Commun. 2022 (PMC)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9481606/)
- Tiwary et al., Kinetics of protein–ligand unbinding (trypsin–benzamidine) — [PNAS 2015 (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC4321287)
- Vervust, Wils, Safaei, Zhang, Ghysels, Full path lengths and kinetics from REPPTIS (trypsin) — [arXiv 2602.12835](https://arxiv.org/abs/2602.12835)
- Amaral, Kokh, Wade et al., Protein conformational flexibility modulates kinetics and thermodynamics of drug binding (HSP90) — [Nat. Commun. 2017](https://www.nature.com/articles/s41467-017-02258-w)
- Wolf, Stock et al., Multisecond ligand dissociation dynamics from atomistic simulations (HSP90, dcTMD) — [arXiv 2001.04212](https://arxiv.org/pdf/2001.04212)
- Recent progress in simulation methods for drug binding kinetics (review) — [arXiv 2002.08983](https://arxiv.org/pdf/2002.08983)
- HSP90 QSKR / loop-middle conformation — [PMC11040708](https://pmc.ncbi.nlm.nih.gov/articles/PMC11040708/)
- SEEKR2 milestoning incl. HSP90 — [Chem. Sci. 2023](https://pubs.rsc.org/en/content/articlehtml/2023/sc/d3sc04195f)
- Tiwary, Mondal, Berne, How and when does an anticancer drug leave its binding site? (Src–dasatinib) — [Sci. Adv. 2017](https://www.columbia.edu/cu/chemistry/groups/berne/papers/SCIADV_3-E1700014_1-8_2017.pdf)
- Shekhar et al., ABL–imatinib dissociation pathways and resistance — [PMC9256798](https://pmc.ncbi.nlm.nih.gov/articles/PMC9256798)
- Path sampling challenges: RETIS and REPPTIS for ABL–imatinib — [arXiv 2504.14722](https://arxiv.org/html/2504.14722v1)
- CDK2 unbinding RC from string method + ML — [UCL JCTC manuscript](https://discovery.ucl.ac.uk/id/eprint/10146650/1/manuscript_final_JCTC_up.pdf)
- BRD4–JQ1 binding kinetics (ZA loop) — [PubMed 26263125](https://www.pubmed.gov/26263125/); WExplore BRD4 unbinding — [PMC6224774](https://pmc.ncbi.nlm.nih.gov/articles/PMC6224774); ZA channel — [PMC7848705](https://pmc.ncbi.nlm.nih.gov/articles/PMC7848705)
- p53–MDM2 binding/unbinding pathway (PMF) — [PMC7178334](https://pmc.ncbi.nlm.nih.gov/articles/PMC7178334)
- uPA inhibitors, S1 pocket and amidines — [PMC8921380](https://pmc.ncbi.nlm.nih.gov/articles/PMC8921380)
- T4L L99A: Wang, Martins, Lindorff-Larsen — [Chem. Sci. 2017](https://pubs.rsc.org/en/content/articlehtml/2017/sc/c7sc01627a); τRAMD routes — [arXiv 2010.08763](https://arxiv.org/pdf/2010.08763); weighted-ensemble routes — [PMC5859887](https://pmc.ncbi.nlm.nih.gov/articles/PMC5859887)
- β-cyclodextrin MD kinetics (Tang & Chang) — [PMC5920803](https://pmc.ncbi.nlm.nih.gov/articles/PMC5920803)
- K⁺ channel permeation mechanisms (review) — [arXiv 2103.01587](https://arxiv.org/pdf/2103.01587)

**Added for §7 (pathway multiplicity)**
- Debnath & Parrinello, Computing rates and understanding unbinding mechanism in host–guest systems (octa-acids, water intermediates) — [arXiv 2111.07300](https://arxiv.org/pdf/2111.07300)
- Barnett et al., cavity hydration of OA/TEMOA/TEXMOA — [par.nsf.gov 10157671](https://par.nsf.gov/servlets/purl/10157671)
- CB7–guest forced-dissociation pathways — [PMC3383817](https://pmc.ncbi.nlm.nih.gov/articles/PMC3383817); fast guest exchange in CB7 — [doi:10.1039/C0CP02349C](https://doi.org/10.1039/C0CP02349C)
- Tiwary, Mondal, Berne, Src–dasatinib (sequential intermediates, water switch) — [PMC5451192](https://pmc.ncbi.nlm.nih.gov/articles/PMC5451192)
- τRAMD workflow incl. HSP90 egress routes — [arXiv 2006.11066](https://arxiv.org/pdf/2006.11066); dissociation mechanisms review — [arXiv 1809.04540](https://arxiv.org/pdf/1809.04540)
- Carbonic anhydrase II inhibitor (FC5) exit routes — [PubMed 25849760](https://pubmed.ncbi.nlm.nih.gov/25849760); weak inhibitor at the hCA II mouth — [Chem. Phys. Impact 2023](https://doaj.org/article/a646a38aa9c844e5973d435993be957e)
- Dickson & Lotz, ligand release pathways with WExplore (FKBP12, exit-point clouds) — [record](https://bvbvf1.bib-bvb.de/vufind/PrimoRecord/cdi_proquest_miscellaneous_1855384805)
- WExplore BRD4–MS436 / Baz2B — [bioRxiv 346817](https://www.biorxiv.org/content/10.1101/346817v1.full.pdf), [PMC6224774](https://pmc.ncbi.nlm.nih.gov/articles/PMC6224774)
- MDM2 lid dynamics with ligands — [PMC4457491](https://pmc.ncbi.nlm.nih.gov/articles/PMC4457491); nutlin vs p53 encounter (BD) — [PMC3587439](https://pmc.ncbi.nlm.nih.gov/articles/PMC3587439)
- CDK2 roniciclib routes and string-method RC — [PMC9097281](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9097281/)

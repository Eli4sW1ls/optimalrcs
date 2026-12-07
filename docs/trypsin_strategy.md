# Trypsin–benzamidine: what to run next, and what to claim

*30 Nov 2026. Based on the existing StapleTIS fits (pathway 2, `OP_new26.py` CVs;
`examples/figures_by_potential/trypsin_benz/infretis_staple/*/zq_diag.txt`), the pathway figure of the infinit
paper (`DATA/inf-init_paper/trypsin_ben4_new.png`), `DATA/APPTIS/simulations/OP_new26.py`, the
Lichtinger & Covino supplementary data (`DATA/MSM-REPPTIS/trypsin-benz/supplementary_data/`) and the literature
in [biological_applications.md](biological_applications.md).*

---

## 0. Short answers

| Question | Recommendation |
|---|---|
| Rerun with a richer CV set and start the loop, **or** rerun with the current λ to see the committor? | **Both at once:** they are the same run. Rerun pathway 2 with the **current λ** as the order parameter and a **richer CV pool recorded** in `order.txt`. That is pass 0 of the loop (the `SeedLambda` design), it reproduces the existing run as a check, and it provides the data for the committor. Loop passes with a learned λ follow only if pass 0 passes its checks (§3). |
| Before any new run? | Two weeks of analysis on existing data: (a) the full-coordinate reactive paths of both pathways, to pick the CV pool and define the exit gates; (b) the stationarity and heavy-path problems of the current run (§1). |
| Sample the other two literature pathways (3 and 4)? | **Not now.** They have been seen only with REVO (diversity-driven resampling) and need large, rare loop rearrangements, so they probably carry little flux. Do them last, seeded by biased loop-opening runs, to show they are minor (§5). |
| Pathway by pathway or all at once? | **Pathway by pathway**, each with its own exit gate, combined afterwards as parallel channels: k = Σ k_i and q = Σ q_i (§4). A single λ-based StapleTIS run does not equilibrate the channel populations when an orthogonal barrier separates the channels. A learned λ fixes interface placement, not path-space mixing. |
| The message for this system | *Channel-resolved, validated committors with mechanism, plus diagnostics that detect a missing channel or variable.* Not "a converged total k_off from one run" (§6). |

---

## 1. What the existing data already say

**Run:** StapleTIS, pathway 2, λ = pocket-Cα–ligand COM distance (A: λ ≤ 1 Å, B: λ ≥ 15 Å). 13 CVs from
`OP_new26.py`. About 28 M frames, 29k paths after burn-in; Kish n_eff ≈ 10 M frames; maximum path weight 22–26.

| Diagnostic | No history | History [0 1 2 4 8 16] | Reading |
|---|---|---|---|
| max \|z\| of stopped Z_q, path groups, lags 64–32768 | **18–20** (at q ≈ 0.97–0.99) | **3.0–4.7** (at q ≈ 0.025 and q ≈ 0.98–0.995) | Histories remove most of the non-Markovian error, so CVs are missing, mostly on the B side. This is your "histories compensate" result in miniature. |
| block1000 grouping | 4–5 | 1.2–3.0 | Part of the remaining z is correlation between neighbouring paths in the MC chain. |
| first half vs second half of the chain, lag 1 | z ≈ −8 … −10 vs +9 … +11 | z ≈ −3 … −6 vs +4 … +8 | **The two halves of the chain disagree with opposite signs.** The path ensemble is still drifting (burn-in too short, or a slow orthogonal variable/channel switching during the run). This must be resolved before any rate or committor is quoted. |
| Who carries the residual Z at q > 0.85 (lag 4096) | | **one path (pnr 45987) carries 80 % of the variance** (participation ratio 1.6 of 8205 paths; frames at λ = 4.9–7.5 Å, weight 2.65) | A sampling and weighting artefact, not a model failure. Check what this path does (does it visit the pathway-1 region? a rare loop state?). |
| q vs λ | | q rises over λ = 2.5–4 Å, **plateaus at q ≈ 0.55 for λ = 4–5 Å**, reaches 0.97 at λ ≈ 6 Å, and is ≈ 1 beyond 6.5–10 Å | (i) There is an **intermediate with ~50 % commitment** at λ = 4–5 Å, a real metastable state on the way out. (ii) **Interfaces beyond ~10 Å are wasted.** B can move in to about 10 Å after a check (§3). |
| η² of single CVs | | λ 0.96; rel_z 0.54; dA_216 0.43; dA_175 0.40; n_hbonds 0.34; **triad distances ≈ 0** | In this λ-sampled ensemble λ dominates. The triad CVs are useless and should be dropped. |
| CV coverage (`OP_new26.py`) | | **no water CV, no loop CV** | Water selections (`water_oxygens`, `s1_bottom`) are set up in `__init__` but never returned. Ansari et al. (2022) identify water as *the* variable that selects the exit route. |

**Pathways (infinit paper, Fig. a/b):**
- Pathway 2: fast. Reactive paths of about 3 ns go straight out from the pocket.
- Pathway 1: a long-lived intermediate at d_COM ≈ 2–3 Å, about 13 ns in the example path, then exit toward negative x_pocket.

Pathway 1 is therefore hard for StapleTIS for a structural reason: its paths are long because of the
intermediate, not because the order parameter is bad.

**External check of what a committor on this system looks like** (Lichtinger & Covino 2026, AIMMD with a
descriptor-free GNN; ff14SB/GAFF2, a different force field from yours): on 102 configurations with brute-force
p_B (32–48 shots each), **R² = 0.32, RMSE = 0.34**; with OPES R² = 0.38. The sampled p_B are nearly bimodal
(0 or 1) while the predictions spread over 0.1–0.9. **Even the best descriptor-free committor for this system is
poorly calibrated.** This is the opening for a committor validated with Z_q and brute-force shots.

---

## 2. CV pool for the rerun

Record all of these in `order.txt` (the order parameter stays λ). Base the final pick on the full-coordinate
reactive paths of both pathways: keep what separates the channels, tracks progress, or changes at the q ≈ 0.55
intermediate.

| Group | CVs | Why |
|---|---|---|
| keep | λ, rel_x/y/z, angle (as cos), n_hbonds(Asp189), dA_99/175/216, dB_57/60/195 | existing; the top η² CVs |
| drop | d_triad_core, d_triad_attack | η² ≈ 0 |
| salt bridge | d(Asp189 CG – amidine C); min d(amidine N – Asp189 O); H-bonds to Ser190 OG, Gly219 O | S1 anchoring; a cleaner A definition than λ ≤ 1 Å |
| **water** | S1-pocket water count (sigmoid around Asp189/amidine); waters bridging Asp189 and the amidine; ligand hydration (first shell); waters within a gate region of each channel | Ansari et al. 2022: water selects the route and sets k_off |
| **loops** | Cα RMSD to the bound structure, or Cα pair distances, of loops 187–194, 215–221 (Trp215/Gly216), 225–230 (Plattner & Noé) and 207–224 ("loop L", Tiwary et al. 2015); a pocket-width distance (e.g. Cα 190–219) | gating; loop switching regulates affinity; probably the slow orthogonal variable behind the half-vs-half drift |
| channel-aware progress | path CVs s_1, z_1, s_2, z_2 (Branduardi type) built from frames of your full-coordinate reactive paths of each pathway | separate progress from channel choice; natural committor inputs; s_i also define the exit gates |
| ligand orientation | ring-normal tilt relative to the pocket axis; amidine-axis angle (as cos) | the reorientation step at the intermediate |

**Implemented (30 Nov 2026):** `DATA/APPTIS/simulations/OP_npneq.py`, class `TrypsinCVs` (alias `COM_Distance`,
so existing tomls only need `module = "OP_npneq.py"`).
- **27 columns.** λ and the OP_new26 CVs are identical to OP_new26 (checked on 11 frames). The triad CVs are
  dropped, and the angle is returned as `cos_angle`. Added: salt bridge, tilt, water (`w_site`, `w_mouth`,
  `w_bridge`, `w_amidine`, `w_lig`) and loops (`rmsd_L1/L2/L3/LL`, `d_L1_L2/L2_L3/L1_L3`). `CV_NAMES` in the
  module lists them in order.
- **Speed:** 1.2 ms per frame (OP_new26: 0.8 ms).
- **Reference:** `refframe.pdb` next to `conf.gro` is picked up automatically as the bound reference. The current
  `conf.gro` has the salt bridge transiently broken (amidine N–O 5.0 Å).
- **Test on an AMBER/ad hoc REPPTIS reactive path** (`water_resname="TP3"`, `water_oxygen="O"`): the salt bridge
  breaks at λ ≈ 3.5 Å, `w_bridge` → 0, `w_amidine` 2.3 → 6, `cos_tilt` 0.95 → ≈ 0, and `rmsd_L2` peaks (1.7 Å)
  in the transition region.
- **Notebook:** the line `X[:, 1] = np.cos(X[:,1])` in `infretis_staple_trypsin.ipynb` takes the cosine of an
  angle in **degrees**; with OP_npneq, drop it.
- **Path CVs added** (columns 27–30, named `PATHCV_pw1_s/z`, `PATHCV_pw2_s/z`; reference-dependent, see
  `PATHCV_DOC` in the module). They are progress and distance along reference paths of the ligand COM in the
  pocket frame. References are in `trypsin_pathcv_refs.npz`, rebuilt with `OP_npneq.py build-pathcv`.
  - pw1 = CHARMM infinit4 path 3748, assigned to pathway 1 (long intermediate, passes His57/Ser195).
  - pw2 = AMBER REPPTIS path 10918, stitched from its pieces, assigned to pathway 2 (passes Gly216).
  - They tell the channels apart for λ < 7 Å but not beyond, where the two routes pass close together.
  - Replace pw2 with a continuous CHARMM pathway-2 path when available.

**Extended (4 Dec 2026)** for the seed-λ staple run: exit-gate waters and distances, the Ser190/Gly219 amidine
H-bonds, ligand–residue contact distances and burial, side-chain χ angles (Ser190, Gln192, Ser195, Trp215, His57,
Leu99) and velocities (dλ/dt, ligand COM in the pocket frame), appended after the atom coordinates (123 columns;
earlier columns unchanged). Choice and checks in
[examples/systems/trypsin/seed_staple/README.md](../examples/systems/trypsin/seed_staple/README.md).

Two technical notes:
- Store full coordinates for a sparse subset (e.g. one accepted path in 50, plus all reactive paths), so new CVs
  never again require resampling.
- `OP_new26.py` loops over donor–hydrogen pairs in Python. Profile the calculation per frame once water and
  path CVs are added, and vectorise if it shows up in the cycle time.

---

## 3. Plan

### Phase 0: analysis only (no new MD)
1. **Reactive paths, both pathways:** compute the §2 pool on them.
   - Choose the CVs, build s_i/z_i, and define the **exit gates** B_1 and B_2.
   - B_1 and B_2 are disjoint regions just outside each exit, in the pocket frame or by s_i.
   - Also define the **pathway-1 intermediate** I (d_COM ≈ 2–3 Å region).
2. **Existing run:** classify every reactive path by channel (rel_x/rel_y/rel_z are in `order.txt`).
   - Report the pathway-1 share and the channel fraction over the MC chain.
   - Inspect pnr 45987.
   - Redo the half-vs-half Z_q with a longer burn-in (0.6, 0.8). If the sign flip stays, a slow variable is drifting, not burn-in.
3. **B placement check:** from the existing pieces, estimate P(λ = 15 | λ = 10) and the re-entry probability
   from λ = 10 Å. If it is ≥ 0.99, use λ_B ≈ 10 Å in the rerun.
4. **A definition:** from bound-state MD, use salt bridge intact **and** λ below the 99th percentile of the bound
   fluctuations, instead of λ ≤ 1 Å. The residual Z_q at q ≈ 0.025 and the lag-1 excess near λ ≈ 1.5 Å point at
   the A boundary.

### Phase 1: pathway 2, pass 0 (seed run, current λ, rich CV pool)
- StapleTIS with the same λ and the same interfaces up to the new λ_B, the §2 pool recorded, and sparse
  coordinates saved.
- **Gate to go on:**
  1. the rate and q(λ) agree with the existing run within errors;
  2. first and second halves agree (|z| ≲ 2);
  3. a committor fit on the rich pool reaches max |z| ≲ 2 *without* histories (or shows which CV the histories were standing in for);
  4. a small **brute-force validation**: about 40 configurations at q ∈ [0.1, 0.9], including the q ≈ 0.55 plateau, 20–30 shots each, compared against the predicted q with R² and calibration (directly comparable to Lichtinger & Covino's R² = 0.32).
- **Then loop passes 1–2:** learned λ (`LearnedLambda`), interfaces on isocommittor surfaces, the staple
  spacing rules from the infretis REPORT (pair ratio ≤ 4, gap gate, ≤ 10 ensembles per typical path). Success
  means the same rate with a smaller error per CPU hour, and a stable q.
- **CV-ablation experiment** (the one that matters for the method paper): fit (i) the full pool, (ii) the pool
  minus water and loops, (iii) (ii) plus histories. Report Z_q, brute-force R² and the rate for each.

### Phase 2: pathway 1
- **Treat the intermediate I as a state.** The long dwell (~10 ns) in I is what makes pathway-1 paths long.
  Run StapleTIS for A → I and I → B_1 (or REPPTIS/MSM for the I → B_1 leg, your MSM-REPPTIS framework).
  Combine the legs with the splitting probabilities (q_AB = q_IB1 · P(I first) + …).
- Seed from your full-coordinate pathway-1 reactive paths. CV pool and loop as in phase 1.

### Phase 3 (optional): pathways 3 and 4
- Seed with biased runs that force the loop opening (steered MD, τRAMD, or metadynamics on the loop CVs plus
  the channel path CV). Run a channel-restricted TIS only far enough to bound their rate. The expected outcome
  is "minor channels", and quantifying that closes the story.

---

## 4. Parallel channels: why pathway by pathway is rigorous

- Let the exits be disjoint absorbing gates B_1, …, B_n, with B = ∪ B_i.
  - Then q(x) = Σ_i q_i(x), where q_i is the probability to reach B_i first.
  - The flux adds up: k_AB = Σ_i k_{A→B_i}.
  - This is the multiple-state setting of path sampling (Rogal & Bolhuis 2008), applied to TIS (van Erp et al. 2003).
- Each channel can therefore be sampled in its own run with its own (learned) order parameter. Paths entering
  another gate end there, as absorbing non-target states.
- The global committor is the sum of the channel committors, and only the pocket region, where the q_i overlap,
  needs data from both runs.
- **Why not one run with both channels seeded:** in ∞RETIS/StapleTIS the channel populations relax only through
  shooting moves that switch channel. With an orthogonal barrier between channels (here the loops, water and
  the pathway-1 intermediate) they do not switch on the run's time scale. The seeded proportion then persists
  and biases both k and q. This is likely part of the REPPTIS k_off underestimate.
- A one-run, two-seed test is still worth doing as a **diagnostic figure**: the channel fraction against MC
  cycle, which does not converge.
- **What the learned λ does and does not fix:** isocommittor interfaces cut through every channel, so interface
  placement becomes channel-agnostic. Mixing between channels in path space is unaffected. That is a property of
  the shooting dynamics, not of λ.

---

## 5. Pathways 3 and 4 in the literature
- A review of ligand-binding kinetics methods (arXiv 2209.12537) lists 4 unbinding paths for
  trypsin–benzamidine. Paths 1–2 were seen with REVO, WExplore and LiGaMD; **paths 3–4 only with REVO**.
- WExplore reported 3 exit channels, two of them through large, rare loop motions.
- Plattner & Noé (MSM, ~150 µs) describe the gating loops and a second, switchable binding pocket.
- Tiwary et al. (metadynamics) describe intermediates with dwell times from ns to ms along the unbinding paths.
- Ansari et al. find two water-selected routes whose k_off differs by about 10×.
- So paths 3–4 need rare loop rearrangements. They are unlikely to change k_off much, but this has not been
  shown, and a channel-resolved TIS bound would show it.

---

## 6. The message for this system

**Claim:**
1. A committor for each exit channel of trypsin–benzamidine, validated by Z_q (stopped, path-grouped, |z| ≲ 2)
   and by brute-force shots. Calibration is the stated weakness of current ML committors here (R² ≈ 0.3).
2. Histories recover the committor quality lost when water and loop CVs are left out (already seen:
   max |z| 20 → 4).
3. Channel-resolved rates that add up, with each channel's mechanism read off the committor (the q ≈ 0.55
   intermediate, the role of water, loop gating).
4. The diagnostics flag what is missing (half-vs-half drift, single-path dominance, Z_q localised at a q value),
   which no single scalar metric does.

**Do not claim:** that one StapleTIS run with a scalar λ samples parallel channels in the right proportion,
or a total k_off before both main channels are done.

**How to phrase the limitation:** parallel channels separated by orthogonal barriers are a known limit of
every shooting-based path sampling method (TPS, TIS, AIMMD). The protocol handles them by decomposing into
channels, which is exact for disjoint exits, rather than hoping for mixing.

---

## Sources
- Ansari, Rizzi, Parrinello, Water regulates the residence time of benzamidine in trypsin, Nat. Commun. 2022 — [PMC9481606](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9481606/)
- Tiwary, Limongelli, Salvalaglio, Parrinello, Kinetics of protein–ligand unbinding, PNAS 2015 — [PMC4321287](https://pmc.ncbi.nlm.nih.gov/articles/PMC4321287)
- Plattner & Noé, Protein conformational plasticity and complex ligand-binding kinetics explored by atomistic simulations and MSMs, Nat. Commun. 2015 — [ncomms8653](https://link.springer.com/10.1038/ncomms8653)
- WExplore exit channels of trypsin–benzamidine — [PMC5340210](https://pmc.ncbi.nlm.nih.gov/articles/PMC5340210)
- Recent advances in computational methods for ligand binding kinetics (4-path summary) — [arXiv 2209.12537](https://arxiv.org/pdf/2209.12537)
- Lichtinger & Covino, Accelerated descriptor-free path sampling for protein–ligand binding kinetics — [arXiv 2607.15101](https://papers.cool/arxiv/2607.15101); validation numbers from their supplementary `committor_validation_summary.json`
- Vervust, Wils, Safaei, Zhang, Ghysels, Full path lengths and kinetics from REPPTIS (trypsin) — [arXiv 2602.12835](https://arxiv.org/abs/2602.12835)
- Breebaart, Lazzeri, Covino, Bolhuis, AIMMD-TIS — [arXiv 2507.04052](https://arxiv.org/abs/2507.04052)
- Rogal & Bolhuis, Multiple state transition path sampling, J. Chem. Phys. 129, 224107 (2008); van Erp, Moroni, Bolhuis, A novel path sampling method for the calculation of rate constants, J. Chem. Phys. 118, 7762 (2003)
- Staple interface spacing rules: `DATA/APPTIS/infretis/examples/staple_interface_optimum/REPORT.md`

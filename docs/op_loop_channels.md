# Parallel reaction channels in the OP loop

*30 Nov 2026. Status: detection exists as a standalone script; the channel-resolved production is designed but not
implemented. A channel-resolved MSM (`channels/channel_msm.py`, §3) gets the WQ channel mix right from one
production run, and shows that the wq2 rate deficit is not a missing channel (§2). Related: [trypsin_strategy.md](trypsin_strategy.md) §4 (the same plan for a biomolecular system),
[op_loop_plan.md](op_loop_plan.md) (loop_stag).*

## 1. The problem

A system with two or more reaction channels separated by an orthogonal barrier is not sampled in the right
proportion by one StapleTIS (or ∞RETIS) run with a scalar order parameter λ.

- **Mixing only happens through shooting.** A path changes channel only if a shooting move generates a path in the
  other channel. Swaps exchange whole paths between ensembles and keep each path in its channel.
- **Switching gets rarer up the ensembles.** A path shot from a high ensemble has to climb the other channel from
  the shooting point, which is as hard as the rare event itself. Switching happens near A or not at all.
- **The channel mix therefore relaxes far more slowly than the run.** It can stay where the seeds put it
  (loop_stag), or drift to the dominant channel and stay there (WQ, §2: seeds 8 of 9 in the minor channel, the
  production ended at 94–96% in the major one). Either way the shares are not the equilibrium ones, and a longer run
  does not reliably fix it.
- **A better λ does not fix it either.** Isocommittor interfaces cut through every channel, so interface placement
  becomes channel-agnostic. Mixing in path space is unaffected.
- **The rate error is then a missing-channel error** when a channel is absent from the ensembles (loop_stag). The
  estimate is roughly the rate through the channels that the path ensembles contain. It is not a statistical error
  and does not shrink with more cycles. A channel that is present in every ensemble but in the wrong proportion is a
  different case: the channel-resolved MSM (§3) gets the mix right from such a run (WQ, §2).

## 2. Where it has shown up

| System | Channels | Result |
|---|---|---|
| `loop_stag` (staggered channels, 2D) | 2, half the flux each (exact) | one channel in the data: rate 0.54×; both channels in the data but not mixing: 0.27× (2026-11-20) |
| `loop_wq2` (Wolfe-Quapp, 2D) | 2: x1-first through the saddle (−1.02, −0.12), 74.8% of the flux (MD); x0-first through (0.94, 0.13), 25.2% | 80 000-cycle production: 0.76 ± 0.10 of the exact rate. Reactive paths 279 x1-first / 11 x0-first, x0-first weight 4.1% instead of 25%. The x1-first rate alone is 2% from exact; the missing x0-first flux accounts for the whole deficit |
| `loop_wq22_fit2` | same as wq2 | x0-first weight 1.6%; rate 0.61 ± 0.50 |
| `loop_wq22` (22 inputs) | same as wq2 | x0-first weight 32% (17 reactive paths); rate 1.07 ± 0.46 |
| trypsin–benzamidine | 2 main + 2 rare | channel-resolved plan in [trypsin_strategy.md](trypsin_strategy.md) |

The WQ numbers come from `examples/figures_by_potential/2d_wolfe_quapp/channels_prod.py` (weighted channel share of
the reactive paths against the MD reference) and `channel_pcross.py` (per-channel local crossing probabilities, and
how often a path's channel at an interface matches its final channel).

**Not the seeds, and not a fluctuation.** The wq2 production's seed paths (`production_seeds`, one per ensemble) are
8 of 9 x0-first, the minor channel. The run moved to x1-first anyway. A seed replica (`production_s2`, same seeds,
new random seed) showed 6.1% x0-first after 35 000 of 80 000 cycles, against 4.1% in the first run. So paths do
switch channel in WQ, but the shares settle far from the MD ones within the run: most likely the major channel
(lower barrier, 11.0 against 12.3 kT) takes over, and switching back into the minor one is too rare to balance it.

**What it is not:** the iSTAR MSM does not move paths between channels. In wq2, a path's channel at an interface
matches its final channel in 93–99% of cases past the second interface (70–99% on the x0 side). Near A the label
is not meaningful yet (16% agreement at the first interface). The MSM lumps both channels into one chain, which is
only exact if the committor is the same on an isosurface in both channels; the measured local p differ by channel
by a factor of 0.6–1.8 per window.

**Correction (30 Nov, channel-resolved MSM): in WQ the channel is not missing, and the deficit is not a channel
effect.** The reactive-path share above is not a flux share. In a staple run the rate comes from the MSM of local
crossing probabilities, not from the reactive paths, and the paths of an ensemble carry the sampled channel mix,
not the physical one. Every wq2 ensemble holds thousands of x0-side paths (1 000–4 400 per ensemble below the top
two; 171 and 451 in the top two). The MSM with channel-labelled states (§3) gives:

| Run | x1-first share of P_cross (splits s = 1–9) | P_cross vs lumped | channels_prod share |
|---|---|---|---|
| wq2 production, MD labels (sign of x0 at the x1 = 0 crossing) | 0.72–0.76 ± 0.04–0.07 | 0.99–1.08 | 0.959 |
| wq2 production, labels from the `find_channels` map | 0.72–0.75 ± 0.03–0.05 | 0.99–1.04 | |
| wq2 replica `production_s2` (34 700 rows), map labels | 0.70–0.77 ± 0.03–0.07 | 1.00–1.07 | |
| wq22_fit2 production, MD labels | 0.76–0.88 ± 0.04–0.10 | 0.95–1.17 | 0.984 |
| wq22 production (4 200 rows, running), MD labels | 0.77–0.94 ± 0.04–0.09 | 0.94–1.27 | 0.68 |

MD: 0.748. So the wq2 run sampled both channels well enough. Resolving the channels changes P_cross by less than
the 10% error, and the 0.76× rate is short by the same factor in both channels (x1-first 0.72–0.75 × 0.76 / 0.748,
x0-first 0.25–0.28 × 0.76 / 0.252). The earlier "x1-first rate alone is 2% from exact" was 0.76 × 0.959, a
coincidence of two numbers that do not belong together.

**The cause of the 0.76× rate: the flux, not P_cross (30 Nov).** Brute-force MD of the same Euler–Maruyama chain
with the same λ (10⁵ walkers from A, 6.2·10⁷ exits) gives P(λ_B | λ_A) = 1.495·10⁻⁵ ± 3%, against 1.46·10⁻⁵
(production) and 1.51·10⁻⁵ (replica). P(λ₁…λ₆) agree as well. Its flux out of A is 0.2064 per frame, against
0.1592 and 0.1578 from inftools. The ratio, 0.77, is the whole deficit; the MD's own flux × P gives 6.17·10⁻⁵ against
the exact 6.12·10⁻⁵. Flux = 1/(τ[0−] + τ[0+]), per A-exit cycle:

| | MD | inftools (production) |
|---|---|---|
| τ[0−], frames in A | 2.07 | 3.006 |
| τ[0+], frames outside A | 2.78 | 3.27 |
| cycle | 4.85 | 6.28 |

- **τ[0−] is one frame too long:** a bug in `tistools/lib/istar_pathlengths.py:get_tau_staple`. For [0−] paths
  (start −1, end 0) the `start == -1` branch counts L − 2 frames, but the later `if 0 in (start, end)` block resets
  a2 because end == 0, so τ = L − 1. The [0−] RMR paths average L = 4.006, so this alone takes the rate from 0.76×
  to 0.90×. **Fixed 30 Nov** in tistools (`dev-staple`, uncommitted): the override now applies only for start ≥ 0.
- **τ[0+] is 0.5 frames too long: the tau averages pool ensembles that the probabilities do not use**
  (`inftools/istar/weights.py:PathTable.tau_sums`). A cell (start turn j, end turn k) is averaged over all
  ensembles. `get_transition_probs_weights` reads it only in ensembles min(j,k)+1 … max(j,k)+1, where the path
  really is a j → k hop. Elsewhere a path can carry the same turns while its own turn lies inside the window: in
  ensemble 3, A→1→2→2→2→1→0→0→A has turns (0, 0), but for the MSM it is [0->] → turn at 2 → [0−]. Its full
  excursion time is then charged to the 0 → 0 hop, which should hold only the excursions below λ₁. The (0, 0) cell
  averages 2.59 frames instead of 1.96 (MD 2.02), so 0.82 × 0.63 ≈ 0.5 frames, the whole τ[0+] excess. With each
  cell restricted to the ensembles its probability uses: τ[0+] 2.756 (MD 2.779). Together with the τ[0−] fix, the
  rate is **1.005× exact (production) and 1.031× (replica)**, flux 0.210 against MD 0.206; 1/MFPT agrees.
  **Fixed 30 Nov** in inftools (`main`, uncommitted): `tau_sums` keeps only the cells of `hop_cell_mask(N)`, the
  cells `get_transition_probs_weights` uses. Some cells still have negative taum (down to −7.6, low weight); not
  examined.
- **Why it shows here:** the WQ [0±] paths are 4–5 frames long, so a frame or two per cycle is 30% of the flux. With
  paths of ~70 frames (Z, stag, cc) both fixes together raise the flux by 1–2%.
- **Recomputed 30 Nov** (`python -m loop.recompute_rates`; patches in `examples/param_lambda/loop/patches/`): all 45
  `rates.json` under op_loop that have their order data, and 33 of the 36 error analyses. Each `rates.json` keeps its
  old values under `before_tau_fix`; the summary is `op_loop/recompute_rates_<date>.json`. Flux × 1.31–1.33 and
  rate / exact on WQ: wq2 0.76 → 1.005, replica 0.78 → 1.03, wq22 0.80 → 1.04, wq22_fit2 0.61 → 0.81 (± 50%).
  Everything else: flux × 1.008–1.019. loop_stag 0.543 → 0.552 (± 0.28): the fix does not explain that deficit. Not
  recomputed here (no order data on the laptop): loop_well_lgv/production(_seed), loop_z_lgv/production(_seed).
- **Per channel, after the fix** (`channel_msm`, map labels, s = 1…9, rate / the MD channel rate 0.748 or
  0.252 × 6.12·10⁻⁵): wq2 x1-first 0.95–1.04, x0-first 1.03–1.12 (total 1.005 ± 0.10); replica 0.97–1.13 and
  0.99–1.22 (± 0.18); wq22 0.97–1.06 and 1.10–1.25 (± 0.25); wq22_fit2 0.74–0.92 and 0.48–0.94 (± 0.40). Both
  channels come out right from one run with one λ. Masked λ_c productions are not needed for WQ.

## 3. Detecting channels

**Diagnostics on any production run** (cheap, no new sampling):

- **The channel-resolved MSM** (`examples/param_lambda/channels/channel_msm.py`, 2026-11-30): the iSTAR MSM with
  turn states split by channel above a split interface λ_s. Each path gets one label: common if its max λ < λ_s,
  otherwise its channel (from a `find_channels` map, or `--labels wq_band` for WQ). Transitions out of a channel-c
  state use only channel-c paths, and the crossing of λ_s splits by channel. The sampled mix therefore enters only
  at the split; above it the chain propagates the mix itself. Output: P(B_c), the channel shares with block errors,
  and the rate per channel. With no channel states it reproduces inftools' P_cross exactly. Scan s: the shares
  should not depend on it. Needs paths of every channel in every ensemble above the split; it cannot see a channel
  that is absent (loop_stag).
- *Not* the channel share of the weighted reactive paths (`channels_prod.py`): in a partial-path run it reflects the
  sampled mix, not the flux (wq2: 0.959 against 0.748, while the MSM gives 0.72–0.76).
- Per-channel local p and label agreement per interface (`channel_pcross.py`).

**Finding the channels from the loop's data** (`examples/param_lambda/channels/find_channels.py`, 2026-11-22):

1. **Band steps:** the steps t → t+1 whose committor range overlaps 0.3–0.7 (from the teacher's labels), placed at
   their midpoint. Steps, not frames: a narrow barrier is crossed in one or two steps that leave no frame in the band.
2. **Scale:** each CV divided by its RMS step, so distances count typical steps.
3. **Components:** a k-nearest-neighbour graph on the band steps (k = 10, no edge longer than 6 steps); its connected
   pieces are the candidate channels. One channel = one sheet the data cover continuously.
4. **Channels:** a component with steps from at least 5 independent paths. Smaller components close to a channel
   join it; farther ones are reported as candidate channels.
5. **Path labels:** each path takes the channel carrying most of its band steps.
6. **Channel map c(x)** (default `--map balanced`, 2026-11-30): each frame between the states takes the channel of
   the band step of its own piece that is nearest in time. A sample of these frames then votes on any point (50
   nearest). The vote is class-balanced: each reference frame is weighted by 1 / (frames of its channel in its q bin),
   so the map does not inherit the sampled channel mix. Label c where c has ≥ 0.8 of the weighted vote, common where
   the channels share the region. This is the classifier the channel-resolved MSM and a channel-aware order
   parameter need: the clustering only labels the steps it saw, the map labels any frame. The older map
   (`--map geodesic`: piece-majority labels, unweighted purity vote, geodesic spreading) is patchy on WQ and gives
   shared regions to the channel the pool sampled more. Its path labels put the MSM's x1-first share 0.03–0.08
   low; the balanced map is within 0.01 of the MD labels for s ≥ 3.
7. **Unexplored branches:** frames of paths that never reach the band, far from all labelled frames. A channel the
   data enter but never cross shows up here.

Outputs: `figures_by_potential/_shared/param_lambda/channels/<name>/` (`summary.json`, `channels.png`,
`channel_map.npz`). Run so far on loop_stag, stag_staple, loop_z (one channel each in the data, as expected for
those runs).

**WQ (loop_wq2 pool, 2026-11-30): the default kNN components fail, HDBSCAN works.** In (x0, x1) the q = 0.5 band is
one continuous curve along x1 ≈ 0 from x0 ≈ −1.5 to 1.5. It has density peaks at the two saddles, but still 50–60
crossing paths per 0.2 bin between them. So the two channels are two density modes on one sheet, not two sheets,
and connected components give 1 channel plus 8–9 fragments. `--method hdbscan` splits at the density minimum. It
finds 2 channels, cut at x0 ≈ −0.4 (the MD rule cuts at 0), and agrees with the MD labels on 95% of the pool's
band-crossing paths over three seeds. Run as `--loop loop_wq2 --cv-cols 1 2 --method hdbscan --name loop_wq2_xy`.
`--cv-cols` now applies to `--loop` as well; without it the pool's CVs include the state CV s.

**Limit:** it finds channels the data cross. A channel the sampler never crosses (loop_stag's lower channel) needs
seed paths through it first, from a targeted run or `loop/artificial_paths.py`.

## 4. Handling channels: one production per channel

**Plan:** detect the channels in the learning passes, then run one production per channel with a channel-masked
order parameter, and add the rates: k = Σ_c k_c. Errors add in quadrature, because the runs are independent.

**The channel-masked order parameter λ_c** (proposed 2026-11-20; needs no change to infretis, only a masked version
of the learned λ):

| Region (from the channel map c(x)) | λ_c |
|---|---|
| common region (near A, before the channels split) and channel c | λ, the learned order parameter |
| any other channel | min(λ, λ₁ − ε): a path in another channel cannot cross λ₁ there, so every ensemble from [1*] up holds only channel-c paths |
| another channel past its barrier (q > 0.99) | below λ_A: the region counts as A, so a path that commits through another channel is a failure for run c instead of reaching B through a shared region near B and being counted twice |

**Why run c gives the rate through channel c:**

- λ₁ must lie before the channels split, so the flux and the [0±] ensembles are those of the full system. In WQ the
  channels split right at the exit from A; λ₁ needs to sit at q ≈ 10⁻⁴ or below.
- Paths that pass q > 0.99 in one channel, turn back and then go through another are miscounted; in loop_stag they
  were estimated at ≤ 1%.
- Check against the exact answer where it exists: the per-channel rates against the MD channel shares (WQ: 0.748 and
  0.252 of 6.12·10⁻⁵), and their sum against the exact rate.

**Loop integration (to build):**

1. **Find channels** after the teacher of each pass from about pass 3 on, with `find_channels` on the pool and the
   teacher's labels. A new channel, or one that disappears, is logged.
2. **Interfaces per channel:** the dp per channel on that channel's paths with λ_c; the interfaces below the split are
   shared.
3. **Seeds per channel:** from the pool's paths of that channel. A channel without seed paths past its barrier is
   reported, and the freeze for it is refused until seeds exist.
4. **Production per channel**, each with its own rate analysis; the loop reports the channel rates and their sum.
5. **Diagnostics in every production:** the channel share of the reactive paths (§3), so that a single-λ run with an
   unbalanced channel mix is flagged even before the channel-resolved runs exist.

**Alternatives ruled out:**

- *A longer single run:* the channel mix does not equilibrate (§1).
- *Full RETIS paths so that shooting near A can switch channel:* the new path must still climb the other channel to
  the ensemble, which gets rarer the higher the ensemble.
- *Seeding both channels in one run:* fixes the start, not the mixing; the shares then reflect the seeds. Still worth
  doing as a diagnostic: the channel share against MC cycles shows whether anything mixes.
- *Splitting a single run by channel afterwards:* a useful cheap diagnostic, not exact, because the channel shares at
  the split still come from ensembles where the channels did not mix. *Revised 30 Nov:* the channel-resolved MSM
  (§3) uses the sampled shares only at the split. Choose the split low, where shooting still switches channels, and
  read the rest from per-channel local crossing probabilities. On WQ it matches MD (§2). So when every channel has
  paths in every ensemble, this is the first thing to run, and one production per channel is needed only for a
  channel the run does not contain.

## 5. Next steps for WQ

1. Finish the wq2 seed replica (§2) and record its rate and x0-first share (6.1% at 35 000 cycles; the seeds were
   8 of 9 x0-first, so the deficit is not set by the seeds).
2. ~~Run `find_channels` on the wq2 pool~~ done (§3: HDBSCAN in (x0, x1), 2 channels).
3. ~~Explain the 0.76× rate~~: the inftools flux (§2: τ[0−] off by one frame, fixed in tistools; τ[0+] pooled over
   ensembles the probabilities do not use, fixed in inftools). P_cross was right; recomputed, wq2 is 1.005× exact.
   Still to do: the four runs whose data are only on the workstation (§2), and the figures and reports that quote
   the old rates.
4. Masked λ_c productions are no longer needed for WQ; keep them for a channel a run does not contain (loop_stag's
   lower channel). Loop integration: run `channel_msm` on every production with the pass's map and report the shares
   against s.

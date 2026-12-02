# Hydrophobic cavity + C60 ligand (GROMACS)

A toy ligand-unbinding system whose committor variables are partly known and partly disputed. Setny et al. built
the dewetting pocket model; Mondal, Morrone & Berne added the fullerene ligand; Tiwary et al. computed the
kinetics; SGOOP proposed the RC. See [docs/biological_applications.md](../../../docs/biological_applications.md)
for the literature context.

```
./run_equil.sh <workdir> [free|axial]     # build -> EM -> 200 ps NVT fill -> 10 ns NVT production
python cavity_orderp.py analyze <workdir>/geometry.json <workdir>/em.gro <workdir>/fill.xtc
```

## Files
| file | what |
|---|---|
| `build.py` | builds `conf.gro`, `topol.top` (self-contained, explicit C6/C12), `index.ndx`, `geometry.json` |
| `mdp/_common.inc` | PME, 1.2 nm cut-offs, no dispersion correction (inhomogeneous) |
| `mdp/em.mdp`, `nvt_fill.mdp`, `nvt_prod.mdp` | stages; the wall is frozen in all of them |
| `mdp/pull_axial.inc` | "sterically constrained" case: ligand COM held on the pocket axis (flat-bottom on xy distance) plus a height ceiling |
| `mdp/pull_ceiling.inc` | free case: only the height ceiling (3 nm above the pocket floor) |
| `mdp/infretis.mdp` | md-vv engine settings for path sampling |
| `cavity_orderp.py` | infretis order parameter `CavityCV` → `[state, d, z, rho, w_cav, w_shared, n_lig]`, plus `analyze` for xtc files |
| `render_3d.py` | labelled PyMOL images of a built system → `figures/cavity_3d_section.png` (slab through the pocket axis), `figures/cavity_3d_oblique.png` (wall surface, pocket, C60); `pymol -cq render_3d.py -- <workdir>` |
| `infretis_template/infretis.toml` | engine/order-parameter template (interfaces are placeholders) |

## Model
- **Box:** an xy-periodic wall slab at the bottom, a TIP4P water slab above it with a **free liquid–vapour
  surface**, and a 3 nm vacuum gap. Setny et al. likewise used fixed walls with vacuum behind them. The bulk
  density sets itself, so every run is NVT with a frozen wall and needs no barostat. An NPT run with a restrained
  wall was tried and was unstable, so it was dropped.
- **Wall:** HCP grid of LJ pseudo-atoms, σ = 0.4152 nm (Setny et al. 2010).
  - Setny's grid is 0.125 nm with ε = 0.0024 kJ/mol. The default here is a 0.20 nm grid with ε scaled by (0.20/0.125)³, which keeps the same continuum wall–water attraction with about 4× fewer atoms. `--lattice 0.125` gives the original grid.
  - Wall–wall LJ is switched off: the atoms are frozen and sit closer together than σ.
- **Pocket:** a hemisphere of radius 1.0 nm (`--radius`; Setny used 0.8 nm for a methane-sized ligand) carved from
  the top surface.
  - "Cavity atoms" (`CAV`, all wall atoms within R + 0.6 nm of the pocket centre) interact with the ligand.
  - The other wall atoms (`WAL`) only repel it (C6 = 0). This follows the Berne figure captions: "cavity atoms that interact with the ligand" vs "wall atoms".
- **Ligand:** a C60 cage (truncated icosahedron, 0.1418 nm bonds, cage radius 0.351 nm).
  - GAFF `ca` LJ (σ = 0.340 nm, ε = 0.360 kJ/mol).
  - Kept rigid by an elastic network (all intra-cage pairs < 0.30 nm, k = 2×10⁴ kJ mol⁻¹ nm⁻²); intra-cage nonbonded interactions are excluded.
- **Water:** TIP4P (SETTLE plus a virtual M site); 300 K, v-rescale; dt = 2 fs.
- **Atom order:** LIG (60) | CAV | WAL | SOL. Water oxygens sit at `first_water + 4k` (see `geometry.json`).

### What is reconstructed (Berne SI not accessible)
These are **choices, not the published model**: the ligand LJ and rigidity, the pocket radius, the cavity-atom
shell, the 0.20 nm grid, and the box. The published reference values to calibrate against
(Tiwary et al. PNAS 2015):

| quantity | axial (constrained) | free |
|---|---|---|
| ΔG_bind | −72.5 kJ/mol | −69.8 kJ/mol |
| unbinding barrier | ≈ 80 kJ/mol | lower |
| τ_unbind (infrequent metaD) | 3.9×10³ s | 200 s |
| τ_bind (unbiased MD, Mondal 2013) | 476 ps | 157 ps |
| dewetting transition | z ≈ 1.15–1.25 nm (their z origin) | continuous |

Before quoting any comparison, compute the potential of mean force along d with umbrella sampling, or a
REPPTIS/RETIS free energy, and scale ε(CL–CV) if ΔG is far off.

## CVs (`cavity_orderp.py`)
| CV | definition |
|---|---|
| `d` | ligand COM to pocket centre (the centre sits on the wall plane, on the axis) |
| `z` | ligand height above the wall plane (negative = inside the pocket) |
| `rho` | lateral offset from the pocket axis |
| `w_cav` | water O inside the hemisphere: Σ s(r−R)·s(z−z_top), with s(x) = 1/(1+e^{κx}) and κ = 30 nm⁻¹ |
| `w_shared` | water O within 0.8 nm of the ligand and inside the pocket region extended 0.3 nm upward |
| `n_lig` | water O within 0.8 nm of the ligand COM |

Literature RC to test against (SGOOP, Tiwary & Berne JCP 2016):
- axial case: z + 0.075·w
- free case: z + 0.6·ρ + ≈0·w

## Status / test results (28 Nov 2026, test in the scratchpad, not kept)
- EM → 100 ps fill → 500 ps free NVT production (with `pull_ceiling.inc`): runs cleanly on GROMACS 2024.1 with
  CUDA (RTX 2000 Ada laptop GPU), **≈ 59 ns/day** at 15.7k particles, T = 300.0 K. Time split: PME mesh 43 %,
  waiting for the GPU nonbonded kernel 39 %.
- The ligand stays bound for the full 500 ps: d = 0.33–0.40 nm. It rattles laterally (ρ ≈ 0.3 nm) because the
  R = 1.0 nm pocket is wider than the cage plus its contact distance.
- The pocket stays essentially **dry** around the bound ligand (w_cav ≈ 0.4), which is the drying regime the
  model is meant to show.
- Not done yet: ΔG calibration (PMF along d), basin runs for interface placement, and the axial run.
- Possible speed-ups: `--lattice 0.25` (about 2× fewer wall atoms), a 2 nm vacuum, `fourierspacing` 0.16.
- 1 Dec 2026: rebuilt in `runs/free1` (git-ignored; build + EM only, the restrained fill was stopped after a few ps and no
  production was run) for the 3D images in `figures/`.

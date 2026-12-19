"""The toy systems as infretis + ASE runs: engine settings in ASE units from the reduced settings of the toytis
runs, the CV sources (the particle's positions), the initial configuration, and the exact committor where one
exists.

Reduced units -> ASE: sigma = 1 A, epsilon = 1 eV, m = 1 amu, so lengths, energies and masses are unchanged; the
time unit is TIME_FS = 10.18 fs (A sqrt(amu / eV)); T [K] = kT / kB; the engine takes the time step in fs and the
friction in 1/fs. The infretis ASE engine's overdamped integrator (ase checkout, OverdampedLangevin) makes the same
step as toytis' Brownian engine, x += dt F / (m gamma) + N(0, 2 kT dt / (m gamma)), so the exact committors of the
discrete toytis chains (figures_by_potential/<potential>/exact/) apply unchanged.
"""
import json
import os

import numpy as np

from loop import env

TIME_FS = 10.180505671156725          # fs per ASE time unit (1 / ase.units.fs)
KB = 8.617330337217213e-05            # eV / K (ase.units.kB)
CALCS = os.path.join(env.HERE, 'ase_calcs.py')

SYSTEMS = {
    # the infretis examples/ase flat-walls staple run (reduced kT = 1, gamma = 5, dt = 2e-4); A x <= -0.1, B x >= 0.3
    'flat1d': dict(dim=1, kT=1.0, gamma=5.0, dt=2e-4, lambda_a=-0.1, lambda_b=0.3, cv_names=['x'], state_cv=0,
                   calculator=dict(**{'class': 'FlatWalls1D'}, xleft=-0.2, xright=0.4, k=100.0),
                   start=[-0.101, 0.0, 0.0], seed_interfaces=[-0.1, 0.0, 0.1, 0.2, 0.3], maxlength=100000,
                   exact=dict(kind='flat1d', walls=(-0.2, 0.4), k=100.0)),
    # toytis sim_istarz_br_g10: Z potential, overdamped, gamma 10, kT 0.05, dt 0.002; A y <= 0.05, B y >= 0.85
    'z_br': dict(dim=2, kT=0.05, gamma=10.0, dt=0.002, lambda_a=0.05, lambda_b=0.85, cv_names=['y', 'x'], state_cv=0,
                 calculator=dict(**{'class': 'ToytisPotential'}, spec='sjoelbak_angle:RectangularGridWithAngledBarrierPotential',
                                 params={'Lx': 0.3, 'angle': 45}, dim=2),
                 start=[0.02, 0.15, 0.0], seed_interfaces=[0.05, 0.13, 0.21, 0.29, 0.37, 0.45, 0.53, 0.61, 0.69, 0.77, 0.85],
                 maxlength=200000, exact=dict(kind='zpot', file='examples/figures_by_potential/2d_zpot/exact/q_exact_staple_h0.001.npz'),
                 potential='sjoelbak_angle:RectangularGridWithAngledBarrierPotential', potential_kwargs={'Lx': 0.3, 'angle': 45},
                 # references of loop/production_report (rates.reference_flux / reference_em_factor): brute force of
                 # the chain (2026-11-26) for the flux out of A per frame and P(lambda_B | lambda_A); the rate of the
                 # chain is the grid TPT rate x 1.035 (first-order Euler-Maruyama correction)
                 flux_ref=dict(flux=0.013875625, p_b=1.685164626819038e-06,
                               source='brute force of the z_br chain, 2026-11-26 (formerly the production_report defaults)'),
                 rate_em_factor=1.035),
    # toytis test_cc_br: curved channel, overdamped, gamma 10, kT 0.05, dt 0.005; A y <= 0.15, B y >= 0.85
    'cc_br': dict(dim=2, kT=0.05, gamma=10.0, dt=0.005, lambda_a=0.15, lambda_b=0.85, cv_names=['y', 'x'], state_cv=0,
                  calculator=dict(**{'class': 'ToytisPotential'}, spec='curved_channel:CurvedChannelDoubleWell', params={}, dim=2),
                  start=[0.1, -0.15, 0.0], seed_interfaces=[0.15, 0.22, 0.29, 0.36, 0.43, 0.5, 0.57, 0.64, 0.71, 0.78, 0.85],
                  maxlength=200000, exact=dict(kind='cc', file='examples/figures_by_potential/2d_curved_channel/exact/q_exact_h0.0015.npz'),
                  potential='curved_channel:CurvedChannelDoubleWell', potential_kwargs={}),
    # M3 native embedding: z_br plus a simulated slow coordinate w that does not touch (y, x): an uncoupled double
    # well dV ((w / w0)^2 - 1)^2 with the w0 and dV (3 kT) of zw_br, so the w dynamics match the gate system and only
    # the coupling differs. The committor and rate are those of z_br (`exact` reads columns y, x; `rate_ref`).
    'zu_br': dict(dim=3, kT=0.05, gamma=10.0, dt=0.002, lambda_a=0.05, lambda_b=0.85, cv_names=['y', 'x', 'w'], state_cv=0,
                  calculator=dict(**{'class': 'ToytisPotential'}, spec='sjoelbak_angle:RectangularGridWithAngledBarrierPotential',
                                  params={'Lx': 0.3, 'angle': 45}, dim=3, base_dim=2, w_well={'w0': 0.1, 'dV': 0.15}),
                  start=[0.02, 0.15, -0.1], seed_interfaces=[0.05, 0.13, 0.21, 0.29, 0.37, 0.45, 0.53, 0.61, 0.69, 0.77, 0.85],
                  maxlength=200000, exact=dict(kind='zpot', file='examples/figures_by_potential/2d_zpot/exact/q_exact_staple_h0.001.npz'),
                  potential='sjoelbak_angle:RectangularGridWithAngledBarrierPotential', potential_kwargs={'Lx': 0.3, 'angle': 45},
                  rate_ref='z_br'),
    # M3 gate: toytis zpot_w.ZChannelsW (figures_by_potential/3d_zpot_w), w0 0.1, dV_w 3 kT, delta 0.02: w selects
    # which of two mirrored ridges is active, so the committor depends on w. Exact committor and rate: the 3D grid
    # solve of loop/exact_zw.py (about a minute on one core at h 0.004). Check of the rate from the GPU Brownian MD scan (3d_zpot_w/explore/scan_w00.1_d0.02.json,
    # dV_w = 0.15): nAB / walker steps = 4.21e-8 per step (1683 transitions; the walkers start in A and spend most of
    # the time on the A side, so this is k_AB up to the small time after reaching B). The same estimate with w frozen
    # (8 kT) gives 2.40e-8 per step against the exact Z 2.26e-8 (+6%, 961 transitions). The 3D grid solve
    # (loop/exact_zw.py) gives 2.12e-5 per time unit at h 0.012.
    'zw_br': dict(dim=3, kT=0.05, gamma=10.0, dt=0.002, lambda_a=0.05, lambda_b=0.85, cv_names=['y', 'x', 'w'], state_cv=0,
                  calculator=dict(**{'class': 'ToytisPotential'}, spec='zpot_w:ZChannelsW',
                                  params={'w0': 0.1, 'dV_w': 0.15, 'delta': 0.02, 'Lx': 0.3, 'angle': 45}, dim=3),
                  start=[0.02, 0.15, -0.1], seed_interfaces=[0.05, 0.13, 0.21, 0.29, 0.37, 0.45, 0.53, 0.61, 0.69, 0.77, 0.85],
                  maxlength=200000,
                  # exact: 3D grid committor of loop/exact_zw.py (h 0.004: k_AB 2.1153e-5; h 0.008: 2.1227e-5; matches
                  # the shooting points of 3d_zpot_w/README.md within their errors)
                  exact=dict(kind='tpt_grid3', file='examples/figures_by_potential/3d_zpot_w/exact/q_tpt_h0.004.npz'),
                  md_rate=dict(rate=1683 / 4e10 / 0.002, rel_err=1 / np.sqrt(1683),
                               source='GPU Brownian MD scan, 3d_zpot_w/explore/scan_w00.1_d0.02.json (dV_w 0.15): nAB / walker steps')),
    # M3 two channels: toytis potential_staggered_channels (the benchmark landscape of 2d_staggered_channels:
    # V_peak 7.1 kT, V_dip 3 kT at kT 0.25), overdamped, gamma 1, dt 0.005 (RMS step 0.05 against the wall width
    # 0.15). Positions (x, y): x is the state CV (A x <= -1.6, B x >= 1.6), y the transverse coordinate (upper
    # channel y > 0.6, lower y < -0.6, obstacle between). Exact committor and rate: loop/exact_stag.py.
    'stag_br': dict(dim=2, kT=0.25, gamma=1.0, dt=0.005, lambda_a=-1.6, lambda_b=1.6, cv_names=['x', 'y'], state_cv=0,
                    calculator=dict(**{'class': 'ToytisPotential'}, spec='potential_staggered_channels:PotentialStaggeredChannels',
                                    params={'V_peak': 0.5 * 0.25 / 0.07, 'V_dip': 0.75}, dim=2),
                    start=[-2.0, 0.0, 0.0], seed_interfaces=[-1.6, -1.2, -0.8, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.2, 1.6],
                    maxlength=400000,
                    exact=dict(kind='tpt_grid', ranges=[[-1.75, 1.75], [-2.05, 2.05]],
                               file='examples/figures_by_potential/2d_staggered_channels/exact/brownian_g1_dt0.005/q_tpt_h0.01.npz'),
                    potential='potential_staggered_channels:PotentialStaggeredChannels',
                    potential_kwargs={'V_peak': 0.5 * 0.25 / 0.07, 'V_dip': 0.75}),
    # Underdamped Z: the z_br landscape with ASE's Langevin (Vanden-Eijnden-Ciccotti) at the settings of the toytis run
    # sim_istarz_2603 (gamma 2, kT 0.05, m 1, dt 0.002; A y <= 0.05, B y >= 0.85). CVs (y, x, vy, vx) in the toytis
    # order: the ASE x component is toytis y (the state CV), so velocity_cvs ['x', 'y'] give (vy, vx). No exact
    # phase-space committor; the reference rate comes from long MD of the same chain (loop/md_z_lgv.py, written to
    # rate_ref['file']; until then reference_rate is None). A velocity-averaged reference of the toytis BBK chain is in
    # 2d_zpot/exact/langevin_g2 (not the same integrator).
    'z_lgv': dict(dim=2, kT=0.05, gamma=2.0, dt=0.002, lambda_a=0.05, lambda_b=0.85, cv_names=['y', 'x', 'vy', 'vx'],
                  state_cv=0, integrator='langevin', velocity_cvs=['x', 'y'],
                  calculator=dict(**{'class': 'ToytisPotential'}, spec='sjoelbak_angle:RectangularGridWithAngledBarrierPotential',
                                  params={'Lx': 0.3, 'angle': 45}, dim=2),
                  start=[0.02, 0.15, 0.0], seed_interfaces=[0.05, 0.13, 0.21, 0.29, 0.37, 0.45, 0.53, 0.61, 0.69, 0.77, 0.85],
                  maxlength=200000,
                  potential='sjoelbak_angle:RectangularGridWithAngledBarrierPotential', potential_kwargs={'Lx': 0.3, 'angle': 45},
                  rate_ref=dict(file='examples/figures_by_potential/2d_zpot/langevin_md_ase/rate.json')),
    # M5, underdamped: the 1D cos well (toytis cos_well.CosWellWalls, the md_istarwell2 / sim_istarwell2rv settings
    # kT 1, gamma 1, m 1, dt 0.005; A x <= -0.35, B x >= 0.35) with ASE's Langevin (Vanden-Eijnden-Ciccotti, not
    # toytis BBK, so the exact committor is that of the ASE chain: loop/exact_well_lgv.py, exact_tools.vec_step, checked
    # against ase step by step). CVs (x, v): lambda(x, v) from the loop, the states in x. Rate: loop/md_well_lgv.py.
    'well_lgv': dict(dim=1, kT=1.0, gamma=1.0, dt=0.005, lambda_a=-0.35, lambda_b=0.35, cv_names=['x', 'v'],
                     state_cv=0, integrator='langevin', velocity_cvs=['x'],
                     calculator=dict(**{'class': 'ToytisPotential'}, spec='cos_well:CosWellWalls', dim=1),
                     start=[-0.4, 0.0, 0.0], seed_interfaces=[-0.35, -0.25, -0.15, -0.05, 0.05, 0.15, 0.25, 0.35],
                     maxlength=40000,
                     # loop/md_well_lgv.py, 4096 walkers x 1M steps (seed 0): 3 452 009 A -> B, k_BA 0.33719 +- 0.00022
                     rate_ref=dict(rate=0.33703, rel_err=0.00067, steps_per_ab=593.4,
                                   source='loop/md_well_lgv.py: 4096 walkers x 1M steps of the ASE Langevin chain, '
                                          'k = n(A->B) / time last in A (figures_by_potential/1d_cos_well/langevin_md_ase/rate.json)'),
                     exact=dict(kind='lgv_grid1d', file='examples/figures_by_potential/1d_cos_well/exact/q_exact_ASE.npz')),
    # Wolfe-Quapp (Breebaart et al. 2025, AIMMD-TIS; loop/wq.py): their settings (kT 1, Delta G 10 kT, dt 0.05,
    # gamma 2.5, m 1) as overdamped Euler-Maruyama (ASE OverdampedLangevin), circular states of radius 0.25 at
    # (-1.15, 1.5) and (1.15, -1.5) through the state CV s (A: s <= 0, B: s >= 1; loop/wq.py). Two reactive channels.
    # wq2_br: the WQ plane only; wq22_br: plus the 20 harmonic dimensions (8 atoms, flat coordinates x0..x21).
    # CVs (s, x0, x1[, x2, ..., x21]); the fits use the positions only ([screen] cvs). Exact committor of the
    # discrete chain and its rate: loop/exact_wq.py (the harmonic dimensions do not couple, so both systems share them).
    'wq2_br': dict(dim=2, kT=1.0, gamma=2.5, dt=0.05, lambda_a=0.0, lambda_b=1.0, cv_names=['s', 'x0', 'x1'], state_cv=0,
                   calculator=dict(**{'class': 'WolfeQuapp'}, dim=2), state_source='wq',
                   start=[-1.15, 1.5, 0.0], seed_interfaces=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                   maxlength=200000,
                   exact=dict(kind='wq_grid', file='examples/figures_by_potential/2d_wolfe_quapp/exact/q_exact_h0.01.npz'),
                   rate_ref=dict(file='examples/figures_by_potential/2d_wolfe_quapp/exact/rate_md.json'),
                   # flux out of A per frame and P(lambda_B | lambda_A) of the chain (exact/flux_md.py)
                   flux_ref=dict(file='examples/figures_by_potential/2d_wolfe_quapp/exact/flux_md.json')),
    'wq22_br': dict(dim=22, kT=1.0, gamma=2.5, dt=0.05, lambda_a=0.0, lambda_b=1.0,
                    cv_names=['s'] + [f'x{j}' for j in range(22)], state_cv=0,
                    calculator=dict(**{'class': 'WolfeQuapp'}, dim=22), state_source='wq',
                    start=[-1.15, 1.5] + [0.0] * 20, seed_interfaces=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                    maxlength=200000,
                    exact=dict(kind='wq_grid', file='examples/figures_by_potential/2d_wolfe_quapp/exact/q_exact_h0.01.npz'),
                    rate_ref=dict(file='examples/figures_by_potential/2d_wolfe_quapp/exact/rate_md.json'),
                    flux_ref=dict(file='examples/figures_by_potential/2d_wolfe_quapp/exact/flux_md.json')),
}

# ---------------------------------------------------------------------------------------------------
# GROMACS systems (engine = 'gromacs'): not ASE. The engine table is infretis' gromacs engine, the CV source is the
# system's own infretis order parameter class (all its values are the CV pool, its first value the state CV),
# runs need GMXRC sourced in the loop's environment. No exact committor, no reference rate. Pass 0 is imported
# from an existing infinit run ([pass0] import_dir, controller.import_pass0), not run by the loop.
# ---------------------------------------------------------------------------------------------------
_OA = os.path.join(env.EXAMPLES, 'systems', 'octa_acid')
OA_CV_NAMES = ['d_ring', 'd_z', 'rho', 'd_site', 'cos_head', 'cos_tors', 'cos_ang',
               'L1', 'L2', 'L3', 'L4', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8',
               'n_deep', 'n_bowl', 'n_contact', 'd_com', 'g_x', 'g_y', 'n_x', 'n_y', 'n_z', 'ring_x', 'ring_y',
               'ring_z', 'z_wdeep', 'n_hyd', 'n_hyd_head', 'd_na', 'n_na_rim', 'rim_d1', 'rim_d2', 'host_rmsd',
               'd_n_rim', 'n_n_rim', 'd_n_coo', 'ring_tilt', 'n_gap', 'sw_a', 'sw_b', 'sw_c']
SYSTEMS['oah_g5'] = dict(
    # octa-acid host + G5 guest in water (GROMACS 2024, 0.1 ps per saved frame); A: d_ring <= 0.05 (dry pocket),
    # B: d_ring >= 2.0 (unbound). CVs: oa_orderp.OctaAcidCV(lam='d_ring', guest='G5'), 47 values, d_ring first.
    engine='gromacs', lambda_a=0.05, lambda_b=2.0, cv_names=list(OA_CV_NAMES), state_cv=0, maxlength=100000,
    kT=300 * KB, temperature=300, timestep=0.002, gmx_subcycles=50,
    input_path=os.path.join(_OA, 'runs', 'g5_tis', 'gromacs_input'),
    cv_source={'class': 'OctaAcidCV', 'module': os.path.join(_OA, 'runs', 'g5_tis', 'oa_orderp.py'),
               'conf': os.path.join(_OA, 'runs', 'g5_tis', 'gromacs_input', 'conf.gro'),
               'template': os.path.join(_OA, 'runs', 'g5_tis', 'gromacs_input', 'conf_template.pdb'),
               'lam': 'd_ring', 'guest': 'G5'},
    mdrun='gmx mdrun -ntmpi 1 -ntomp 2 -nb gpu -pme gpu -bonded gpu',
)


# Trypsin-benzamidine unbinding (GROMACS 2026, 0.1 ps per saved frame; examples/systems/trypsin). lambda = pocket
# C-alpha - ligand COM distance (Angstrom): A <= 1 (bound), B >= 15. CVs: OP_npneq.TrypsinCVs, 123 values, lambda first
# (systems/trypsin/cv_names.json: scalars, atom coordinates, then the extended pool and the velocities). TRYPSIN_DIR
# (default examples/systems/trypsin) holds OP_npneq.py and gromacs_input/ (conf.gro, refframe.pdb, topol.top, mdp).
_TR = os.environ.get('TRYPSIN_DIR', os.path.join(env.EXAMPLES, 'systems', 'trypsin'))
with open(os.path.join(env.EXAMPLES, 'systems', 'trypsin', 'cv_names.json')) as _f:
    TRYPSIN_CV_NAMES = json.load(_f)
# derived CVs (DERIVED_MEANS): after the source's values, the mean of two of them each (the amidine N midpoint of the
# notebook fit, N1 <-> N2 swap invariant); named in cv_names, so a model's cv_names is enough to build them
SYSTEMS['trypsin'] = dict(
    engine='gromacs', lambda_a=1.0, lambda_b=15.0, state_cv=0, maxlength=200000,
    cv_names=TRYPSIN_CV_NAMES + [f'BEN_Nmid_{c}' for c in 'xyz'],
    kT=298.15 * KB, temperature=298.15, timestep=0.002, gmx_subcycles=50,
    input_path=os.path.join(_TR, 'gromacs_input'),
    cv_source={'class': 'TrypsinCVs', 'module': os.path.join(_TR, 'OP_npneq.py'),
               'conf': os.path.join(_TR, 'gromacs_input', 'conf.gro'),
               'index': ['190 191 192 195 213 215 216 219 220 224 228', 'BEN']},
    mdrun='gmx mdrun -ntmpi 1 -ntomp 2 -nb gpu -pme gpu -bonded gpu -pin off',     # no -update gpu: md-vv
)


DERIVED_MEANS = {f'BEN_Nmid_{c}': (f'BEN_N1_{c}', f'BEN_N2_{c}') for c in 'xyz'}      # derived name -> the two source CVs


def derived_pairs(names):
    """[(i, j), ...] for the derived CVs among `names` (cv_names; they trail the source's values): derived CV k is
    the mean of the source's values i and j."""
    names = list(names)
    k = [i for i, n in enumerate(names) if n in DERIVED_MEANS]
    if not k:
        return []
    base = names[:k[0]]
    return [(base.index(DERIVED_MEANS[names[i]][0]), base.index(DERIVED_MEANS[names[i]][1])) for i in k]


def to_loop_layout(o, names):
    """Order values (n, m) of a run in the loop's layout [state, cv_0, ..., cv_n-1] with cv_names `names`: appends the
    derived CVs when the run recorded only the source's values, and puts the state CV in front when the run's order
    parameter is the CV source itself (m == n_cv, an infinit run: [cv_0 = state, ...])."""
    o = np.asarray(o)
    pairs, n = derived_pairs(names), len(names)
    k = len(pairs) if pairs and o.shape[1] == n - len(pairs) else 0          # derived CVs still to append
    state = o.shape[1] + k == n                                               # state column still to put in front
    if not (k or state):
        return o
    c, m = int(state), o.shape[1]
    out = np.empty((len(o), c + m + k), o.dtype)                              # one copy (a run's pieces are GBs)
    out[:, c:c + m] = o
    for t, (i, j) in enumerate(pairs[:k]):
        out[:, c + m + t] = 0.5 * (o[:, i] + o[:, j])
    if state:
        out[:, 0] = o[:, 0]
    return out


def is_gromacs(s):
    return s.get('engine') == 'gromacs'


def get(name, overrides=None):
    s = dict(SYSTEMS[name], name=name)
    s.update(overrides or {})
    return s


def n_atoms(s):
    """Atoms carrying the flat coordinates x0..x(dim-1): three per atom."""
    return max(1, -(-int(s['dim']) // 3))


def atom_positions(s, pos=None):
    """(n_atoms, 3) positions of the flat coordinate vector (the system's start by default), zero-padded."""
    p = np.zeros(3 * n_atoms(s))
    v = list(s['start'] if pos is None else pos)[:s['dim']]
    p[:len(v)] = v
    return p.reshape(-1, 3)


def frame_steps(subcycles=1, dt_factor=1, frame_factor=1):
    """(timestep divisor, subcycles) of the engine. `dt_factor` f: dt / f with f times the subcycles (same frames,
    finer integrator). `frame_factor` g: frames g times denser in time (each path g times more frames, so a crossing
    step jumps less far and fewer windows are skipped): the subcycles / g when they divide, else dt / g."""
    sub, f, g = int(subcycles), int(dt_factor), int(frame_factor)
    div = 1
    if g > 1:
        if sub % g == 0:
            sub //= g
        else:
            div = g
    return div * f, sub * f


def engine_table(s, subcycles=1, dt_factor=1, frame_factor=1):
    """The [engine] table of infretis.toml (overdamped Langevin through ASE, or `integrator` = 'langevin' for the
    underdamped systems; the engine converts the friction from 1/fs, so ASE gets gamma per ASE time unit).
    `dt_factor`, `frame_factor`: `frame_steps`."""
    if is_gromacs(s):
        # infretis' gromacs engine; [run] subcycles is ignored (the system's gmx_subcycles: frames 0.1 ps apart)
        return {'class': 'gromacs', 'engine': 'gmx', 'gmx': 'gmx', 'input_path': s['input_path'],
                'timestep': s['timestep'], 'subcycles': int(s['gmx_subcycles']), 'temperature': s['temperature'],
                'gmx_format': 'g96', 'maxwarn': 1}
    calc = dict(s['calculator'], module=CALCS)
    div, sub = frame_steps(subcycles, dt_factor, frame_factor)
    return {
        'class': 'ase', 'engine': 'ase', 'temperature': s['kT'] / KB, 'input_path': '.',
        'timestep': s['dt'] * TIME_FS / div, 'subcycles': sub, 'integrator': s.get('integrator', 'overdamped_lgv'),
        'langevin_fixcm': False, 'langevin_friction': s['gamma'] / TIME_FS,
        'calculator_settings': calc,
        'particles': {'mass': [1.0] * n_atoms(s), 'name': ['H'] * n_atoms(s), 'pos': atom_positions(s).tolist()},
        'box': {'periodic': [False] * s['dim']},
    }


def cv_tables(s):
    """CV sources: the particle's positions, in the toytis order (y, x, ...), then its velocities along
    `velocity_cvs` (underdamped systems)."""
    if is_gromacs(s):
        return [dict(s['cv_source'])]
    if s.get('state_source') == 'wq':          # the Wolfe-Quapp state CV first (loop/wq.py), then the flat positions
        return ([{'class': 'WQState', 'module': os.path.join(env.HERE, 'wq.py')}]
                + [{'class': 'Position', 'index': [j // 3, j % 3], 'periodic': False} for j in range(s['dim'])])
    return ([{'class': 'Position', 'index': [0, j], 'periodic': False} for j in range(s['dim'])]
            + [{'class': 'Velocity', 'index': 0, 'dim': d} for d in s.get('velocity_cvs', [])])


def write_initial(s, path, pos=None):
    """initial.traj: the particle(s) of mass 1 at `pos` (flat coordinates; default the system's start, inside A),
    the unused Cartesian components fixed."""
    from ase import Atoms
    from ase.constraints import FixCartesian
    from ase.io import write
    n = n_atoms(s)
    atoms = Atoms('H' * n, positions=atom_positions(s, pos), masses=[1.0] * n)
    fixed = [[3 * a + c >= s['dim'] for c in range(3)] for a in range(n)]
    atoms.set_constraint([FixCartesian(a, m) for a, m in enumerate(fixed) if any(m)])
    write(path, atoms)
    return path


def exact_committor(s):
    """Callable q(cv) of the exact committor (0 in A, 1 in B), or None."""
    ex = s.get('exact')
    if not ex:
        return None
    if ex['kind'] == 'flat1d':
        import sys
        sys.path.insert(0, os.path.join(env.EXAMPLES, 'figures_by_potential', '_shared', 'exact_committors'))
        import exact_tools
        lo, hi = ex['walls']
        k = ex['k']

        def force(x, xp=np):
            return xp.where(x < lo, -k * (x - lo), xp.where(x > hi, -k * (x - hi), 0.0))
        sol = exact_tools.solve_brownian_1d(force, s['dt'], s['gamma'], s['kT'], s['lambda_a'], s['lambda_b'], 4001)
        xs, qs = sol[0], sol[1]

        def q(cv):
            cv = np.atleast_2d(cv)
            out = np.clip(np.interp(cv[:, 0], xs, qs), 0, 1)
            out[cv[:, 0] <= s['lambda_a']] = 0
            out[cv[:, 0] >= s['lambda_b']] = 1
            return out
        return q
    if ex['kind'] == 'lgv_grid1d':                    # loop/exact_well_lgv.py: q(x, v) of the ASE Langevin chain
        import sys
        sys.path.insert(0, os.path.join(env.EXAMPLES, 'figures_by_potential', '_shared', 'exact_committors'))
        import exact_tools
        z = np.load(os.path.join(env.REPO, ex['file']))
        sol = dict(xs=z['xs'], vs=z['vs'], m=z['m'], A=float(z['A']), B=float(z['B']), c_map=float(z['c_map']))
        coef = exact_tools.vec_coefficients(s['dt'], s['gamma'], s['kT'], 1.0)

        def q(cv):
            cv = np.atleast_2d(cv)
            x, v = cv[:, 0], cv[:, 1]
            out = np.zeros(len(cv))
            inside = (x > s['lambda_a']) & (x < s['lambda_b'])
            for i in range(0, int(inside.sum()), 2_000_000):
                idx = np.flatnonzero(inside)[i:i + 2_000_000]
                out[idx] = exact_tools.eval_q_underdamped(exact_tools.vec_step, coef, exact_tools.coswell_force, sol,
                                                          x[idx], v[idx])
            out = np.clip(out, 0, 1)
            out[x >= s['lambda_b']] = 1
            return out
        return q
    if ex['kind'] == 'wq_grid':                       # loop/exact_wq.py: q = w(x + mu F(x)) of the 2D EM chain
        from loop import exact_wq
        sol = dict(np.load(os.path.join(env.REPO, ex['file'])))

        def q(cv):
            cv = np.atleast_2d(cv)
            out = np.empty(len(cv))
            for i in range(0, len(cv), 2_000_000):
                c = cv[i:i + 2_000_000]
                out[i:i + 2_000_000] = exact_wq.eval_q(sol, c[:, 1], c[:, 2])
            return out
        return q
    if ex['kind'] == 'tpt_grid3':                     # loop/exact_zw.py: q[iy, ix, iw] on the grid (y, x, w)
        from scipy.interpolate import RegularGridInterpolator
        z = np.load(os.path.join(env.REPO, ex['file']))
        f = RegularGridInterpolator((z['y'], z['x'], z['w']), z['q'].astype(float), bounds_error=False, fill_value=None)

        def q(cv):
            cv = np.atleast_2d(cv)
            out = np.empty(len(cv))
            for i in range(0, len(cv), 2_000_000):
                out[i:i + 2_000_000] = f(cv[i:i + 2_000_000, :3])
            out = np.clip(out, 0, 1)
            out[cv[:, s['state_cv']] <= s['lambda_a']] = 0
            out[cv[:, s['state_cv']] >= s['lambda_b']] = 1
            return out
        return q
    if ex['kind'] == 'tpt_grid':                      # toy2d.exact_committor_brownian grid (loop/exact_stag.py)
        import toy2d
        ref = dict(np.load(os.path.join(env.REPO, ex['file'])))
        sc, tc = s['state_cv'], 1 - s['state_cv']

        def q(cv):
            cv = np.atleast_2d(cv)
            out = np.empty(len(cv))
            for i in range(0, len(cv), 2_000_000):
                c = cv[i:i + 2_000_000]
                out[i:i + 2_000_000] = toy2d.interp_grid(ref, c[:, sc], c[:, tc])
            out[cv[:, sc] <= s['lambda_a']] = 0
            out[cv[:, sc] >= s['lambda_b']] = 1
            return out
        return q
    import sys
    sys.path.insert(0, os.path.join(env.EXAMPLES, 'figures_by_potential', '_shared', 'exact_committors'))
    import exact_tools
    sol = dict(np.load(os.path.join(env.REPO, ex['file'])))
    if ex['kind'] == 'zpot':
        force = exact_tools.zpot_force
    else:
        from loop.ase_calcs import load_toytis_potential
        pot = load_toytis_potential(s['potential'], s['potential_kwargs'])

        def force(y, x, xp=np):
            return pot.potential_and_force_xy(y, x, xp)[1:]

    def q(cv):
        cv = np.atleast_2d(cv)
        out = np.empty(len(cv))
        for i in range(0, len(cv), 2_000_000):
            out[i:i + 2_000_000] = exact_tools.eval_q_brownian_2d(force, sol, cv[i:i + 2_000_000, 0], cv[i:i + 2_000_000, 1])
        out = np.clip(out, 0, 1)
        out[cv[:, s['state_cv']] <= s['lambda_a']] = 0
        out[cv[:, s['state_cv']] >= s['lambda_b']] = 1
        return out
    return q

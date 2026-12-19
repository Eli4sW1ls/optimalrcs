"""Crossing probability and rate of an infretis StapleTIS run through inftools' iSTAR analysis, and the exact
values of the toy systems.

    r = staple_rate(run_dir, burn_in=0.1)       # P_cross per interface, global P_cross, flux, rate per frame and
                                                 # per reduced time unit, relative block errors
    k = exact_rate(system)                       # TPT rate of the overdamped committor on a grid

The inftools chain: istar.reading.calculate_infretis_weights (path_f / path_w per ensemble, ptype),
compute_path_taus (path lengths from load/<pnr>/order.txt), istar.weights.PathTable, istar.msm.compute_plocs
(the turn-to-turn MSM) and compute_rates. Errors: inftools' recursive block analysis of the running estimates
(istar.running + istar.block_errors), the relative error at the plateau.

Rates and crossing probabilities for results come only from runs with a frozen lambda (constraint 5).
"""
import contextlib
import io
import json
import os

import numpy as np


def relabel_a_side(table, wr):
    """Correct the A-side turn labels of runs made before the infretis fix of 2026-12-16 (in memory; a no-op for runs
    made with it, and for B-side labels, which are not touched).

    `StaplePath.check_turns` gives start and end turn 0 to a path that starts and ends in A. The turn above is at
    the interface nearest below the path's maximum (`_turn_from_end`); infretis wrote k = 1 for every [0+] LMR path and
    (0, 0), which iSTAR drops, in the other ensembles (`REPEX_state_staple._a_side_offsets`), so a path that jumped
    from beyond the second interface into A in one frame counted as a failure of the windows next to A: window-1 local p
    2-5 times too low in the Z loop (brute-force Brownian dynamics as the reference). Here: rows with start turn 0 get
    k = highest interface below the path maximum when that is larger than the recorded k, rows with end turn 0 and
    start turn j > 0 get j likewise. Returns the number of rows relabelled."""
    lv = np.asarray(wr['interfaces'], float)
    D = wr['path_data'] if 'path_data' in wr else wr
    n = table.n_paths
    kmax = np.searchsorted(lv, np.asarray(D['maxop'], float).ravel()[:n], side='right') - 1
    j, k = table.j[:n].copy(), table.k[:n].copy()
    fix_k = (j == 0) & (k >= 0) & (kmax > k)
    fix_j = (k == 0) & (j > 0) & (kmax > j)
    table.k[:n] = np.where(fix_k, kmax, k)
    table.j[:n] = np.where(fix_j, kmax, j)
    return int(fix_k.sum() + fix_j.sum())


def staple_rate(run_dir, burn_in=0.1, n_snap=40, data_file=None, toml_file=None, verbose=False):
    from inftools.istar.reading import calculate_infretis_weights, compute_path_taus
    from inftools.istar.weights import PathTable
    from inftools.istar.msm import compute_plocs, compute_rates, RATE_LABELS
    from inftools.istar.running import running_estimates
    from inftools.istar.block_errors import compute_rel_errors_2d, plateau_error
    from loop import ase_systems
    from loop.backends import infretis_backend as be
    data_file = data_file or os.path.join(run_dir, 'infretis_data.txt')
    toml_file = toml_file or os.path.join(run_dir, 'infretis.toml')
    cfg = be.read_toml(toml_file)
    dt_red = float(cfg['engine'].get('timestep', 1.0)) / ase_systems.TIME_FS      # fs -> reduced time units
    sub = int(cfg['engine'].get('subcycles', 1))
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        n_rows = sum(1 for line in open(data_file) if line.strip() and not line.startswith('#'))
        wr = calculate_infretis_weights(data_file, toml_file, nskip=int(burn_in * n_rows), verbose=verbose)
        compute_path_taus(wr, load_dir=os.path.join(run_dir, 'load'),     # the archive of a pruned run (archive_runs)
                          h5_file=be.order_h5(run_dir))
        table = PathTable(wr)
        relabel_a_side(table, wr)
        plocs, (p, q, M) = compute_plocs(table, return_msm=True)
        rates = compute_rates(M, table.tau_matrices(), plocs[-1], time_fac=1.0)
        rows = np.unique(np.linspace(max(10, table.n_paths // n_snap), table.n_paths, n_snap).astype(int))
        run = running_estimates(table, rows, pathlengths=True)
    out = dict(pcross=list(map(float, plocs)), pcross_global=float(plocs[-1]), n_paths=int(table.n_paths),
               interfaces=list(map(float, wr['interfaces'])), time_per_frame=dt_red * sub)
    for k in RATE_LABELS:
        out[k] = float(rates[k])
    out['rate_per_time'] = out['Rate'] / (dt_red * sub)                 # per reduced time unit
    try:
        sizes = np.arange(1, max(2, len(rows) // 4) + 1)
        rel_p = compute_rel_errors_2d(run['pcross'][:, -1], sizes)
        rel_r = compute_rel_errors_2d(run['rates'][:, RATE_LABELS.index('Rate')], sizes)
        out['rel_err_pcross'] = float(plateau_error(rel_p, sizes)[0])
        out['rel_err_rate'] = float(plateau_error(rel_r, sizes)[0])
    except Exception as exc:                                   # too few snapshots
        out['rel_err_pcross'] = out['rel_err_rate'] = float('nan')
        out['error_note'] = str(exc)
    return out


def _path_f_weights(wr):
    """path_f of every path in every ensemble it belongs to (path_w != 0): the weight matrix of the pieces cut at the
    middle interface M. A LML / RMR core is stored twice (previous turn + core, core + next turn), each version
    generated with probability 1/2: path_f counts each at 1/2, so the core counts once, like a LMR core;
    path_f / path_w (the iSTAR weight of the turn MSM) counts it twice, and whether a core is LML or LMR is decided after
    the M crossing, so doubling it biases a LMR / (LMR + LML) ratio low (docs/op_loop_report.md, Findings: committor
    pieces need path_f; the level test moved the outer ensembles by 5 s.e. with path_f / path_w)."""
    D = wr['path_data']
    f = np.asarray(D['path_f'], float)
    w = np.minimum(np.asarray(D['path_w'], float), 1.0)
    return np.where(w != 0, f, 0.0)


def local_probs(run_dir, burn_in=0.1, data_file=None, toml_file=None, start_turns='all', weighting=None):
    """Measured local crossing probabilities of a staple run, both directions, from the iSTAR weight matrices
    (inftools PathTable -> tistools get_transition_probs_weights: q[j][k], the probability that a path turning at
    interface j that has reached k - 1 (k > j) or k + 1 (k < j) goes on to k; the q of compute_plocs' MSM).

    p0 = q[0][1]: from lambda_A, reach lambda_1 (the [0+] pair; P(lambda_1) / P(lambda_A)).
    For the ensemble with middle interface m = 1..N-2 (window m-1, m, m+1):
      fw[m]: a path from L that crossed M reaches R (LMR / (LMR + LML)),
      bw[m]: a path from R that crossed M reaches L (RML / (RML + RMR)).
    `start_turns` = 'all' (default, 2026-12-18): the paths of every start turn j <= m-1 (fw) or j >= m+1 (bw) are pooled,
    the cell sums of the weight matrices: any path that touched L before crossing M, as the placement's passage tables
    (dp2 first_ends = 'all') count it. 'adjacent' (the earlier definition): only the paths whose start turn is exactly
    L (fw[m] = q[m-1][m+1]) or R (bw[m] = q[m+1][m-1]) of get_transition_probs_weights. They differ where many paths
    come from deeper turns (OAH-G5 dp2_verify_3 window 2: 0.94 adjacent, 0.09 pooled).
    `weighting` (pooled turns only; default 'path_f'): 'path_f' weights the pieces by path_f, the right measure when the
    turn MSM is not used (see _path_f_weights); 'staple' = path_f / path_w, the iSTAR weights of the turn MSM, which
    double the LML / RMR cores. The adjacent definition always uses the iSTAR q (staple weights).
    Both enter the MSM that gives P_cross, so a window rarely crossed in either direction is estimated from few
    paths. For committor-level interfaces without skips fw = (q_m - q_L) / (q_R - q_L) and bw = 1 - fw; the dp's pair
    p (1 / q_ratio) targets the harder direction on each side of q = 1/2 (p 0.3 at small q: fw ~ 0.23).
    n_*: unweighted paths in the denominators' cells. Returns dict(interfaces, p0, n0, fw, bw, n_fw, n_bw), fw / bw
    indexed by m - 1 (m = 1..N-2), nan where no path."""
    from inftools.istar.reading import calculate_infretis_weights
    from inftools.istar.weights import PathTable
    from inftools.istar import msm
    data_file = data_file or os.path.join(run_dir, 'infretis_data.txt')
    toml_file = toml_file or os.path.join(run_dir, 'infretis.toml')
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        n_rows = sum(1 for line in open(data_file) if line.strip() and not line.startswith('#'))
        wr = calculate_infretis_weights(data_file, toml_file, nskip=int(burn_in * n_rows))
        table = PathTable(wr)
        relabel_a_side(table, wr)
        N = table.n_int
        wm = table.weight_matrices()
        _, q = msm.get_transition_probs_weights(wm)
        if start_turns == 'all' and (weighting or 'path_f') == 'path_f':
            table.weight_k = _path_f_weights(wr)
            wm = table.weight_matrices()
        cnt = {e: np.zeros((N, N)) for e in range(N)}             # unweighted paths per cell
        for e, rows, jm, km, _w in table._cells(table.n_paths, N):
            np.add.at(cnt[e], (jm, km), 1.0)
    n0 = int(cnt[1][0][0:].sum())
    fw, bw, n_fw, n_bw = [], [], [], []
    for m in range(1, N - 1):
        # denominators as in get_transition_probs_weights: forward (j=m-1, k=m+1) over ensembles m, m+1; backward
        # (j=m+1, k=m-1) over ensembles m+1, m+2
        if start_turns == 'all':
            d_f = sum(cnt[e][:m, m:].sum() for e in (m, m + 1) if e <= N - 1)
            d_b = sum(cnt[e][m + 1:, :m + 1].sum() for e in (m + 1, m + 2) if e <= N - 1)
            wf = sum(wm[e][:m, m:].sum() for e in (m, m + 1) if e <= N - 1)
            wb = sum(wm[e][m + 1:, :m + 1].sum() for e in (m + 1, m + 2) if e <= N - 1)
            nf = sum(wm[e][:m, m + 1:].sum() for e in (m, m + 1) if e <= N - 1)
            nb = sum(wm[e][m + 1:, :m].sum() for e in (m + 1, m + 2) if e <= N - 1)
            n_fw.append(int(d_f)); n_bw.append(int(d_b))
            fw.append(float(nf / wf) if wf > 0 else float('nan'))
            bw.append(float(nb / wb) if wb > 0 and m + 1 <= N - 1 else float('nan'))
            continue
        d_f = sum(cnt[e][m - 1][m:].sum() for e in (m, m + 1) if e <= N - 1)
        d_b = sum(cnt[e][m + 1][:m + 1].sum() for e in (m + 1, m + 2) if e <= N - 1)
        n_fw.append(int(d_f)); n_bw.append(int(d_b))
        fw.append(float(q[m - 1][m + 1]) if d_f > 0 else float('nan'))
        bw.append(float(q[m + 1][m - 1]) if d_b > 0 and m + 1 <= N - 1 else float('nan'))
    return dict(interfaces=list(map(float, wr['interfaces'])), p0=float(q[0][1]) if n0 else float('nan'), n0=n0,
                fw=fw, bw=bw, n_fw=n_fw, n_bw=n_bw)


def reference_rate(system):
    """The reference rate of a system, or None: exact for 2D systems; `rate_ref` = another system's name (same
    committor, e.g. an uncoupled embedding) or a dict(rate, rel_err, source) from MD."""
    ref = system.get('rate_ref')
    if isinstance(ref, dict) and 'file' in ref:              # the rate.json of a long MD run (loop/md_z_lgv.py)
        from loop import env
        f = os.path.join(env.REPO, ref['file'])
        if not os.path.isfile(f):
            return None
        with open(f) as fh:
            md = json.load(fh)
        return dict(rate=md['k_ab'], rel_err=md['k_ab_se'] / md['k_ab'], steps_per_ab=md['steps_per_ab'],
                    source=f'long MD ({md["walkers"]} walkers x {md["steps_per_walker"]} steps, {md["n_ab"]} A -> B): '
                           f'{ref["file"]}')
    if isinstance(ref, dict):
        return dict(ref)
    if isinstance(ref, str):
        from loop import ase_systems
        out = exact_rate(ase_systems.get(ref))
        out['source'] = f'{ref}: ' + out['source']
        return out
    ex = system.get('exact') or {}
    if ex.get('kind') in ('tpt_grid', 'tpt_grid3'):
        from loop import env
        z = np.load(os.path.join(env.REPO, ex['file']))
        return dict(rate=float(z['k_ab']), steps_per_ab=float(z['steps_per_ab']),
                    source=('loop/exact_zw.py (3D' if ex['kind'] == 'tpt_grid3' else 'toy2d.exact_committor_brownian (')
                    + f'TPT on a grid, h = {float(z["h"]):g}): {ex["file"]}')
    if system.get('dim') == 2 and system.get('potential'):
        return exact_rate(system)
    return None


def _ref_system(system, key):
    """The system that holds `key`: this one, else the one its `rate_ref` names (same chain, e.g. an uncoupled
    embedding), else None."""
    if system.get(key) is not None:
        return system
    if isinstance(system.get('rate_ref'), str):
        from loop import ase_systems
        other = ase_systems.get(system['rate_ref'])
        return other if other.get(key) is not None else None
    return None


def reference_flux(system):
    """dict(flux, p_b, source) or None: the flux out of A per frame (exits from A per frame with A as the last state)
    and P(lambda_B | lambda_A) between the state boundaries of the system's chain, from `flux_ref` (inline, or
    file = a json with flux and p_b), or from the system its `rate_ref` names. Both are properties of the dynamics
    and the states, not of the order parameter. Missing values are None."""
    s = _ref_system(system, 'flux_ref')
    if s is None:
        return None
    ref = s['flux_ref']
    if 'file' in ref:
        from loop import env
        f = os.path.join(env.REPO, ref['file'])
        if not os.path.isfile(f):
            return None
        with open(f) as fh:
            d = json.load(fh)
        return dict(flux=d.get('flux'), p_b=d.get('p_b'), source=d.get('source', ref['file']))
    return dict(flux=ref.get('flux'), p_b=ref.get('p_b'), source=ref.get('source', ''))


def reference_em_factor(system):
    """The factor between the reference rate and the rate of the simulated chain: `rate_em_factor` (z_br: 1.035, a
    grid TPT rate of the continuous dynamics against the Euler-Maruyama chain), or that of the `rate_ref` system;
    1 when the reference is the chain's own MD."""
    s = _ref_system(system, 'rate_em_factor')
    return float(s['rate_em_factor']) if s is not None else 1.0


def exact_rate(system, h=0.004):
    """A -> B rate per reduced time unit of the overdamped dynamics: the TPT rate of the grid committor
    (toy2d.exact_committor_brownian, continuous dynamics with the boundary shift of a discrete check every step)."""
    import toy2d
    from loop.ase_calcs import load_toytis_potential
    if system['dim'] != 2:
        raise NotImplementedError('exact rate: 2D systems only')
    pot = load_toytis_potential(system['potential'], system['potential_kwargs'])
    # potentials without a grid() method (the Z potential): the box of exact_tools.solve_brownian_2d
    rng = {} if hasattr(pot, 'grid') else dict(y_range=(-0.03, 0.93), x_range=(-0.03, 0.33))
    ref = toy2d.exact_committor_brownian(pot, system['kT'], system['gamma'], system['dt'], system['lambda_a'],
                                         system['lambda_b'], h=h, **rng)
    return dict(rate=float(ref['k_ab']), steps_per_ab=float(ref['steps_per_ab']),
                source=f'toy2d.exact_committor_brownian (TPT on a grid, h = {h})')


def local_probs_upper(run_dir, q=0.95, n_boot=400, block=20, burn_in=0.1, seed=0, data_file=None, toml_file=None,
                      start_turns='all', weighting=None):
    """Upper bootstrap bounds of local_probs (p0, fw, bw): the q quantile over a block bootstrap of the path-table rows
    (blocks of `block` consecutive rows: consecutive paths of a staple run are correlated), each replicate recomputing
    the iSTAR cell sums with the paths' weights (fw[m] = q[m-1][m+1], bw[m] = q[m+1][m-1], p0 = q[0][1] of
    get_transition_probs_weights). A window is confidently below a limit only when this bound is: the point values
    rest on effective sample sizes of 2-60 paths per window (OAH-G5 run 3: one path held 31% of window 15's bw weight).
    `start_turns`, `weighting` as in local_probs ('all': the start turns j <= m-1 / j >= m+1 pooled, path_f weights;
    'adjacent': j = m-1 / m+1, the iSTAR staple weights).
    Returns dict(p0_hi, fw_hi, bw_hi) indexed as local_probs (nan where no path)."""
    from inftools.istar.reading import calculate_infretis_weights
    from inftools.istar.weights import PathTable
    data_file = data_file or os.path.join(run_dir, 'infretis_data.txt')
    toml_file = toml_file or os.path.join(run_dir, 'infretis.toml')
    with contextlib.redirect_stdout(io.StringIO()):
        n_rows = sum(1 for line in open(data_file) if line.strip() and not line.startswith('#'))
        wr = calculate_infretis_weights(data_file, toml_file, nskip=int(burn_in * n_rows))
        table = PathTable(wr)
        relabel_a_side(table, wr)
        N = table.n_int
        if start_turns == 'all' and (weighting or 'path_f') == 'path_f':
            table.weight_k = _path_f_weights(wr)
        cells = [(e, rows, jm, km, w) for e, rows, jm, km, w in table._cells(table.n_paths, N)]
    n_paths = int(table.n_paths)
    rng = np.random.default_rng(seed)
    nb = max(1, -(-n_paths // block))

    def sums(mult):
        """{(kind, m): (num, den)} for multiplicities `mult` per row."""
        out = {}
        for e, rows, jm, km, w in cells:
            ww = w * mult[rows]
            if e == 1:
                s = jm == 0
                out[('p0', 0)] = tuple(np.add(out.get(('p0', 0), (0.0, 0.0)), (ww[s & (km >= 1)].sum(), ww[s].sum())))
            for m in range(1, N - 1):
                if e in (m, m + 1):
                    s = (jm <= m - 1) if start_turns == 'all' else (jm == m - 1)
                    key = ('fw', m)
                    out[key] = tuple(np.add(out.get(key, (0.0, 0.0)), (ww[s & (km >= m + 1)].sum(), ww[s & (km >= m)].sum())))
                if e in (m + 1, m + 2):
                    s = (jm >= m + 1) if start_turns == 'all' else (jm == m + 1)
                    key = ('bw', m)
                    out[key] = tuple(np.add(out.get(key, (0.0, 0.0)), (ww[s & (km <= m - 1)].sum(), ww[s & (km <= m)].sum())))
        return out
    reps = {}
    for _ in range(n_boot):
        starts = rng.integers(0, nb, nb) * block
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()
        idx = idx[idx < n_paths]
        mult = np.bincount(idx, minlength=n_paths).astype(float)
        for key, (num, den) in sums(mult).items():
            reps.setdefault(key, []).append(num / den if den > 0 else np.nan)

    def hi(key, qq=q):
        v = np.array(reps.get(key, []), float)
        v = v[np.isfinite(v)]
        return float(np.quantile(v, qq)) if len(v) else float('nan')
    # the lower bounds (the 1 - q quantile) make the central interval [lo, hi] (90% at q = 0.95): the error bars of the
    # measured local p in the diagnostics figure
    return dict(p0_hi=hi(('p0', 0)), fw_hi=[hi(('fw', m)) for m in range(1, N - 1)],
                bw_hi=[hi(('bw', m)) for m in range(1, N - 1)],
                p0_lo=hi(('p0', 0), 1 - q), fw_lo=[hi(('fw', m), 1 - q) for m in range(1, N - 1)],
                bw_lo=[hi(('bw', m), 1 - q) for m in range(1, N - 1)], q=q, n_boot=n_boot, block=block)

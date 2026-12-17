"""dp2: one dynamic program for the interface set, one rule per concern, one data source.

The data: the pooled exit-time history (interfaces.ExitData: every earlier staple pass's stored paths replayed under
the new lambda, plus the long unfinished moves), unweighted frames. From it, on a grid of candidate levels:

- window balance (P_A, P_B and RPE need both directions): for the window (L, M, R) of a middle interface M,
  fw = P(reach R before L | crossed M upwards), bw = P(reach L before R | crossed M downwards), measured from the
  first passages after the crossings (every crossing counts, as the staple ensembles sample them) (`passage_tables`) where at least `dp2_min_events` passages resolve and at least
  `skip_min_series` series cross M; otherwise the model's martingale value fw = (q_M - q_L) / (q_R - q_L), bw = 1 - fw.
  Floors: fw >= p_floor, bw >= p_floor_bw (default p_floor). If no set passes, the bw floor is lowered first, then
  the fw floor (to p_floor_min): fw has priority.
- wall time: the q90 exit time of the window (L, R) from frames inside (`window_times`) <= duration_budget (frames).
- skips (soft, `pair_penalty`): the skip rate across each pair <= skip_eps / place_margin where measured (>= skip_min_series series cross
  each end); otherwise the gap rule (spacing >= c x place_margin x delta, delta = q95 |d lambda| of the crossings).
- shooting regions: the empty-region fraction of each window (per series, `empty_fraction`) <= max_empty; it yields
  to the hard minimum p_min (default 0.1) on fw and bw, which a window passes below only where no set avoids it.

The objective is the dp's: pair p = 1 / q_ratio of the model's levels towards target_p. The window constraints
depend on (prev, cur, next), so the program runs over pairs of consecutive interfaces (O(N^3) on the grid).
`check2` evaluates a set by the same rules on any data (placement data, or a run's own paths for an outcome)."""
import time

import numpy as np

from loop import interfaces as itf


def _series(ed):
    """(lam, sid, ends): the concatenated series with NaN separators, the series index per frame, the end (exclusive)
    of the series each frame belongs to."""
    lam, sid = ed.lam, ed.sid
    sep = np.flatnonzero(np.isnan(lam))
    ends = sep[np.searchsorted(sep, np.arange(len(lam)))]
    return lam, sid, np.minimum(ends, len(lam))


def p0_table(ed, nodes):
    """The [0+] pair measured: per node j, P(reach nodes[j] | a [0+] excursion), from the stored paths' [0+] ensemble
    weights (column 1 of each run's path_f / path_w table; each run normalised to 1, runs pooled equally). A path that
    returns to A without reaching nodes[j] is a failure; one that ends above A without reaching it (it ended at that
    run's own first interface, below nodes[j] under the new lambda) is censored. Only paths that start in A count. Passages taken from any stored
    path instead overestimate p0 7x (OAH-G5 verify_1-3: 0.43-0.61 vs the runs' 0.014-0.084): paths of the higher
    ensembles must cross their interfaces, so the A crossings they hold are the long excursions.
    Returns (p, resolved weight, number of [0+] paths)."""
    N = len(nodes)
    x0 = nodes[0]
    num, den = np.zeros(N), np.zeros(N)
    n_paths = 0
    wj = getattr(ed, 'wj', None)
    if wj is not None:        # joint WHAM weights: P(reach node) = weight of the paths reaching it / total weight
        wj = np.asarray(wj, float)[:ed.n]
        mx = np.array([np.nanmax(ed.lams[i]) if len(ed.lams[i]) else np.nan for i in range(len(wj))])
        tot = wj.sum()
        if tot <= 0:
            return np.full(N, np.nan), np.zeros(N), 0
        p = np.array([wj[mx >= v].sum() / tot for v in nodes])
        return p, np.ones(N), int(tot ** 2 / (wj ** 2).sum())       # n: the weights' effective sample size
    for g in ed.groups:
        W = g['W']
        if W.ndim != 2 or W.shape[1] < 2:
            continue
        w = W[:, 1]
        sel = np.flatnonzero(w > 0)
        if not len(sel):
            continue
        n_paths += len(sel)
        wn = w[sel] / w[sel].sum()
        rn, rd = np.zeros(N), np.zeros(N)
        for wi, i in zip(wn, sel):
            lam = ed.lams[g['a'] + i]
            # excursions from A only: the [0+] column also holds paths that come down from a higher interface into A
            # (infinite swap: 2RML0, 3LML0, ...); counted, they lifted verify_1's p0 0.084 -> 0.21 (iSTAR's q[0][1]
            # uses start turn 0 only)
            if not len(lam) or lam[0] > x0:
                continue
            mx = np.nanmax(lam)
            reached = mx >= nodes
            back = lam[-1] <= x0                                 # returned to A: every node not reached failed
            rn += wi * reached
            rd += wi * (reached | back)
        num += rn
        den += rd
    with np.errstate(invalid='ignore', divide='ignore'):
        p = np.where(den > 0, num / den, np.nan)
    return p, den, n_paths


def grid(model, ed, cfg, h_a, h_b):
    """Candidate levels: n_grid_q equally spaced in logit q between the state levels (as place_dp) plus
    n_grid_frames quantiles of the history's frames (where the frames crowd: traps). Returns (lam, h_pair, h_mart):
    h_pair with the effective state levels at the ends (pair p), h_mart with 0 / 1 there (martingale fw)."""
    la, lb = float(model.lambda_a), float(model.lambda_b)
    nq, nf = int(cfg.get('dp2_grid_q', 100)), int(cfg.get('dp2_grid_frames', 60))
    zg = np.linspace(itf._lg(max(h_a, 1e-12)), itf._lg(min(h_b, 1 - 1e-6)), nq + 2)[1:-1]
    lq = np.asarray(model.scale(itf._sg(zg)), float)
    x = ed.lam[np.isfinite(ed.lam)]
    x = x[(x > la) & (x < lb)]
    lf = np.quantile(x, np.linspace(0, 1, nf + 2)[1:-1]) if len(x) else np.array([])
    lam = np.unique(np.r_[lq, lf])
    lam = lam[(lam > la) & (lam < lb)]
    n_a = int(cfg.get('dp2_grid_a', 0) or 0)          # extra nodes between lambda_A and the first one (default off)
    if n_a > 0 and len(lam):
        lam = np.unique(np.r_[np.linspace(la, lam[0], n_a + 2)[1:-1], lam])
    keep = np.r_[True, np.diff(lam) > 1e-6 * (lb - la)]
    lam = np.r_[la, lam[keep], lb]
    h = np.clip(np.asarray(model.h_of_lambda(lam), float), 0, 1)
    h_pair, h_mart = h.copy(), h.copy()
    h_pair[0], h_pair[-1] = h_a, h_b
    h_mart[0], h_mart[-1] = 0.0, 1.0
    return lam, h_pair, h_mart


def free_frames(ed, lam_a):
    """Per frame of the concatenated series: True once the stored path has crossed (been on both sides of) the middle
    interface of every ensemble it holds weight in (its run's path_f / path_w columns >= 1; [0+] has middle lambda_A;
    the middles mapped to the new lambda, ExitData.groups mids). A stored path was selected for crossing those
    middles, so before that its future is conditioned on reaching them: crossings of a level below a higher
    ensemble's middle are biased towards going up (and above a lower one's towards going down). Long moves and paths
    without a weight table are free throughout.
    OAH-G5 run 3, passes 1-3 on their own paths (2026-12-13): window 1 fw from all crossings 0.48 / 0.57 / 0.70 vs
    iSTAR 0.00 / 0.075 / 0.31 (window 1's own ensemble 0.009, ensembles 3+ 0.92); free crossings 0.155 / 0.090 / 0.44,
    lows missed (iSTAR < 0.1, estimate >= 0.25) 6 -> 2 of 6, mean |log ratio| 0.32-0.43 -> 0.28-0.36. On the pooled
    history the middles mapped to the new lambda only roughly locate the selecting crossings (window 1: 0.18 / 0.17 /
    0.49), so groups carry `t_free` from the old lambda and old interfaces (interfaces.build_exit_data), used here."""
    lam, sid, _ = _series(ed)
    free = np.ones(len(lam), bool)
    starts = np.r_[0, np.flatnonzero(np.isnan(lam))[:-1] + 1] if np.isnan(lam).any() else np.array([0])
    for g in ed.groups:
        if 't_free' in g:
            for j, i in enumerate(range(g['a'], g['b'])):
                s0 = starts[i]
                free[s0:s0 + min(int(g['t_free'][j]), len(ed.lams[i]))] = False
            continue
        W, mids = g['W'], list(g['mids'])
        if W.ndim != 2:
            continue
        mids = [None, float(lam_a)] + mids[2:] if len(mids) >= 2 else [None, float(lam_a)]
        for j, i in enumerate(range(g['a'], g['b'])):
            cols = [f for f in range(1, min(W.shape[1], len(mids))) if W[j, f] > 0 and mids[f] is not None]
            if not cols:
                continue
            x = ed.lams[i]
            t_free = 0
            for f in cols:
                below = x < mids[f]
                other = np.flatnonzero(~below) if below[0] else np.flatnonzero(below)
                t_free = max(t_free, int(other[0]) if len(other) else len(x))
            s0 = starts[i]
            free[s0:s0 + min(t_free, len(x))] = False
    return free


def _first_from(lam, sid, ev, src):
    """Per event (crossing frame) in `ev` (sorted): True if its series touched the source set `src` (sorted frame
    indices) after the series' previous event, i.e. the first crossing since the path came from there."""
    if not len(ev) or not len(src):
        return np.zeros(len(ev), bool)
    j = np.searchsorted(src, ev) - 1
    last = np.where(j >= 0, src[np.maximum(j, 0)], -1)
    ok = (last >= 0) & (sid[np.maximum(last, 0)] == sid[ev])
    prev = np.r_[-1, ev[:-1]]
    prev = np.where(np.r_[False, sid[ev[1:]] == sid[ev[:-1]]], prev, -1)
    return ok & (last > prev)


def _first_mode(cfg):
    """[interfaces] passage_first: "ends" (default; the first-from-the-state condition at A / B only) or "all" (every
    window's own far end, `_passage_all`)."""
    m = (cfg or {}).get('passage_first', 'ends')
    return 'all' if m == 'all' else True


def _passage_all(lam, sid, ends, fr, nodes, m, kind, cap, max_len, rng, ew=None, ess=False):
    """fw / bw of node m for every pair with a first-from-the-far-end filter per pair (passage_tables first_ends='all'):
    fw[l, r] counts the up-crossings of m that are the first since the series touched nodes[l] (iSTAR's 'came from L':
    the path of the ensemble starts at L), bw[l, r] the down-crossings that are the first since it touched nodes[r].
    Up to `cap` crossings per far end, sampled; the passages of a crossing are shared by all the pairs that use it.
    ew (per frame of the concatenated series, `_mc_frame_weights`): weights the crossings (p = sum w success / sum w over the
    resolved ones); the counts (nres) stay the number of crossings."""
    N = len(nodes)
    x = nodes[m]
    a, b = lam[:-1], lam[1:]
    ev_all = np.flatnonzero(((a < x) & (b >= x)) if kind == 'fw' else ((a >= x) & (b < x))) + 1
    keep = fr[ev_all]
    cols = list(range(m)) if kind == 'fw' else list(range(m + 1, N))          # the far end: l (fw) or r (bw)
    msel = np.zeros((len(ev_all), len(cols)), bool)
    with np.errstate(invalid='ignore'):
        for j, c in enumerate(cols):
            src = np.flatnonzero(lam <= nodes[c]) if kind == 'fw' else np.flatnonzero(lam >= nodes[c])
            cand = np.flatnonzero(keep & _first_from(lam, sid, ev_all, src))
            if len(cand) > cap:
                cand = rng.choice(cand, cap, replace=False)
            msel[cand, j] = True
    use = np.flatnonzero(msel.any(1))
    msel = msel[use]
    ev = ev_all[use]
    n_series = len(np.unique(sid[ev])) if len(ev) else 0
    U = np.empty((len(ev), N - m - 1), np.int32)
    D = np.empty((len(ev), m), np.int32)
    seglen = np.empty(len(ev), np.int32)
    for i, t in enumerate(ev):
        seg = lam[t:min(ends[t], t + max_len)]
        seglen[i] = len(seg)
        U[i] = np.searchsorted(np.maximum.accumulate(seg), nodes[m + 1:], 'left')
        D[i] = np.searchsorted(-np.minimum.accumulate(seg), -nodes[:m], 'left')
    p = np.full((m, N - m - 1), np.nan)
    nres = np.zeros((m, N - m - 1), np.int32)
    wv = None if ew is None else np.asarray(ew, float)[ev][:, None]
    for l in range(m):
        d = D[:, l:l + 1]
        first = U < d if kind == 'fw' else d < U
        ok = (np.minimum(U, d) < seglen[:, None]) & (msel[:, l:l + 1] if kind == 'fw' else msel)
        n_ok = ok.sum(0)
        nres[l] = n_ok
        with np.errstate(invalid='ignore', divide='ignore'):
            if wv is None:
                p[l] = np.where(n_ok > 0, (first & ok).sum(0) / np.maximum(n_ok, 1), np.nan)
            else:
                sw = (ok * wv).sum(0)
                p[l] = np.where(sw > 0, ((first & ok) * wv).sum(0) / np.where(sw > 0, sw, 1.0), np.nan)
                if ess:           # the events' effective sample size caps the count that gates 'measured'
                    sw2 = (ok * wv * wv).sum(0)
                    nres[l] = np.minimum(nres[l], np.where(sw2 > 0, sw ** 2 / np.where(sw2 > 0, sw2, 1.0), 0)).astype(np.int32)
    return p, nres, n_series


def _wham_mode(cfg):
    """[interfaces] passage_weights = "wham": the crossings, p0 and the window exit times weighted by the joint WHAM path
    weight of the stored path (`ExitData.wj`: pass 0's combined iterations, interfaces.wham_path_weights), the weight of
    the path in the natural ensemble of excursions from A. No free-frame cut then (the weights are the path measure) and
    no per-run normalisation; the event counts that gate 'measured' are capped by the weights' effective sample size."""
    return (cfg or {}).get('passage_weights') == 'wham'


def _wham_frame_weights(ed):
    """Per frame of the concatenated series: the joint WHAM weight of its stored path (0 for long moves and dropped
    paths); None when `ed` has none."""
    wj = getattr(ed, 'wj', None)
    if wj is None:
        return None
    sid = ed.sid
    w = np.zeros(ed.n)
    w[:min(len(wj), ed.n)] = wj[:ed.n]
    return np.where(sid >= 0, w[np.clip(sid, 0, ed.n - 1)], 0.0)


def _mc_mode(cfg):
    """[interfaces] passage_weights = "mc": fw / bw from the crossings weighted by the sampler's MC path weights
    (`_mc_frame_weights`), with either event rule (passage_first "ends" or "all"); no RPE then."""
    return (cfg or {}).get('passage_weights') in ('mc', 'wham')     # wham: the joint weights where `ed` has them, else mc


def _mc_frame_weights(ed):
    """Per frame of the concatenated series: the MC weight of its stored path = the sum over the ensembles of the path's
    weights (the run's path_f / path_w table W, each ensemble column normalised to 1 per run, so every run counts
    alike). A crossing is only counted where the path is free of every ensemble it holds (`free_frames`), so the sum is
    over ensembles whose conditioning is satisfied at the crossing. Long unfinished moves and series without a
    weight table weigh 0."""
    sw = np.zeros(ed.n)
    for g in ed.groups:
        W = np.asarray(g['W'], float)
        if W.ndim != 2 or W.shape[1] < 2:
            continue
        cs = W[:, 1:].sum(0)
        Wn = np.where(cs > 0, W[:, 1:] / np.where(cs > 0, cs, 1.0), 0.0)
        sw[g['a']:g['b']] = Wn.sum(1)[:g['b'] - g['a']]
    sid = ed.sid
    return np.where(sid >= 0, sw[np.clip(sid, 0, ed.n - 1)], 0.0)


def _rpe_mode(cfg):
    """[interfaces] passage_weights = "rpe": fw / bw from the RPE-weighted crossings (`_passage_rpe`) where their
    effective sample size reaches rpe_min_ess (default 20), else the unweighted replay. None when off."""
    cfg = cfg or {}
    return dict(min_ess=float(cfg.get('rpe_min_ess', 20))) if cfg.get('passage_weights') == 'rpe' else None


def _passage_rpe(lam, sid, ends, ed, nodes, m, kind, cap, max_len, rng):
    """fw / bw of node m for every pair from RPE-weighted crossings (interfaces.rpe_hop_weights, ed.rpe_w): a crossing
    of m counts with the RPE weight of its frame (the hops tile the A- and B-conditional equilibrium trajectories, so
    every crossing of the equilibrium path measure is counted once and no free-frame cut is needed), only the first since
    the series touched the pair's far end (fw: nodes[l], bw: nodes[r]; iSTAR's 'came from L'), followed along the
    whole stored path. Per run: p_g = sum w success / sum w, ESS_g = (sum w)^2 / sum w^2; runs combined ESS-weighted (each
    run's RPE has its own normalisation; summing weights over runs let the poorly converged early runs dominate:
    OAH-G5 run 3 passes 3-5, mean |log ratio| vs iSTAR 0.45-0.58 summed, 0.28-0.35 per run; own paths 0.22-0.26 vs the
    unweighted replay's 0.25-0.34). Returns (p, ess) arrays (m, N - m - 1)."""
    N = len(nodes)
    G = int(getattr(ed, 'rpe_runs', 0))
    p = np.full((m, N - m - 1), np.nan)
    ess = np.zeros((m, N - m - 1))
    if not G:
        return p, ess
    w_fr, run_fr = ed.rpe_w, ed.rpe_run
    x = nodes[m]
    a, b = lam[:-1], lam[1:]
    with np.errstate(invalid='ignore'):
        ev_all = np.flatnonzero(((a < x) & (b >= x)) if kind == 'fw' else ((a >= x) & (b < x))) + 1
    ev_all = ev_all[w_fr[ev_all] > 0]
    if not len(ev_all):
        return p, ess
    cols = list(range(m)) if kind == 'fw' else list(range(m + 1, N))
    msel = np.zeros((len(ev_all), len(cols)), bool)
    with np.errstate(invalid='ignore'):
        for j, c in enumerate(cols):
            src = np.flatnonzero(lam <= nodes[c]) if kind == 'fw' else np.flatnonzero(lam >= nodes[c])
            cand = np.flatnonzero(_first_from(lam, sid, ev_all, src))
            if len(cand) > cap:
                cand = rng.choice(cand, cap, replace=False)
            msel[cand, j] = True
    use = np.flatnonzero(msel.any(1))
    msel, ev = msel[use], ev_all[use]
    wv, rv = w_fr[ev], run_fr[ev]
    U = np.empty((len(ev), N - m - 1), np.int32)
    D = np.empty((len(ev), m), np.int32)
    seglen = np.empty(len(ev), np.int32)
    for i, t in enumerate(ev):
        seg = lam[t:min(ends[t], t + max_len)]
        seglen[i] = len(seg)
        U[i] = np.searchsorted(np.maximum.accumulate(seg), nodes[m + 1:], 'left')
        D[i] = np.searchsorted(-np.minimum.accumulate(seg), -nodes[:m], 'left')
    runs = [np.flatnonzero(rv == g) for g in range(G)]
    for l in range(m):
        d = D[:, l:l + 1]
        first = U < d if kind == 'fw' else d < U
        ok = (np.minimum(U, d) < seglen[:, None]) & (msel[:, l:l + 1] if kind == 'fw' else msel)
        num_p = np.zeros(N - m - 1); den_e = np.zeros(N - m - 1)
        for ix in runs:
            if not len(ix):
                continue
            okg = ok[ix].astype(float) * wv[ix, None]
            den = okg.sum(0)
            den2 = (okg * wv[ix, None]).sum(0)
            num = (okg * first[ix]).sum(0)
            with np.errstate(invalid='ignore', divide='ignore'):
                e_g = np.where(den2 > 0, den ** 2 / np.maximum(den2, 1e-300), 0.0)
                p_g = np.where(den > 0, num / np.maximum(den, 1e-300), 0.0)
            num_p += e_g * p_g
            den_e += e_g
        with np.errstate(invalid='ignore', divide='ignore'):
            p[l] = np.where(den_e > 0, num_p / np.maximum(den_e, 1e-300), np.nan)
        ess[l] = den_e
    return p, ess


def passage_tables(ed, nodes, max_events=1000, max_len=20000, seed=0, free=True, first_ends=True, rpe=None, mc=False,
                   wham=False):
    """Per node m: fw[l, r], bw[l, r] (l < m < r, nan where unresolved), the resolved passages behind them and the
    number of series crossing m. fw from up-crossings of m (the first frame at or above it): reach nodes[r] (>=)
    before nodes[l] (<=); bw from down-crossings: reach nodes[l] first. Passages longer than max_len frames, or cut by
    the end of their series, are unresolved. Only crossings whose future is unconditioned count (`free_frames`).
    first_ends: where L is the state A (fw, l = 0) or R the state B (bw, r = N - 1), only the first crossing of m since
    the path touched that state counts: fw = P_A(R) / P_A(M) exactly (iSTAR's 'came from L'); recrossings after a
    shallow dip overestimated it (OAH-G5 run 3 window 1, own paths: 0.155 / 0.090 / 0.44 -> 0.06 / 0.01 / 0.33,
    iSTAR 0.00 / 0.075 / 0.31).
    first_ends = 'all': the same condition for every pair, not only the ends (`_passage_all`): fw[l, r] from the first
    up-crossing of m since the series touched nodes[l], bw[l, r] since nodes[r] (OAH-G5 run 3 pass 5 window 15, own
    paths, bw: all crossings 0.24, first since R 0.09, iSTAR 0.04; fw 0.77 / 0.33 / 0.58).
    rpe (`_rpe_mode`): each entry's p is replaced by the RPE-weighted one (`_passage_rpe`) where that has an effective
    sample size >= rpe['min_ess']; the counts that gate 'measured' (balance) stay the replay's. res['ess_fw'] /
    res['ess_bw'] hold the RPE ESS."""
    lam, sid, ends = _series(ed)
    ew = None
    joint = bool(wham) and getattr(ed, 'wj', None) is not None
    if joint:                  # joint WHAM path weights: the path measure, no free-frame cut
        rpe, free = None, False
        ew = _wham_frame_weights(ed)
        first_ends = 'all'
    fr = free_frames(ed, nodes[0]) if free else np.ones(len(lam), bool)
    if ew is not None:
        pass
    elif mc:                                   # MC-weighted crossings (passage_weights = "mc"), with either event rule
        rpe = None
        ew = _mc_frame_weights(ed)
    a, b = lam[:-1], lam[1:]
    N = len(nodes)
    rng = np.random.default_rng(seed)
    with np.errstate(invalid='ignore'):
        in_a = np.flatnonzero(lam <= nodes[0])
        in_b = np.flatnonzero(lam >= nodes[-1])
    out = []
    for m in range(1, N - 1):
        x = nodes[m]
        res = {}
        if first_ends == 'all':
            for kind in ('fw', 'bw'):
                res[kind] = _passage_all(lam, sid, ends, fr, nodes, m, kind, max_events, max_len, rng, ew=ew,
                                         ess=joint)
            if rpe is not None and getattr(ed, 'rpe_runs', 0):   # the RPE override applies in this mode too (2026-12-15: it was skipped)
                for kind in ('fw', 'bw'):
                    pr, er = _passage_rpe(lam, sid, ends, ed, nodes, m, kind, max_events, max_len, rng)
                    p0, n0, s0 = res[kind]
                    res[kind] = (np.where((er >= rpe['min_ess']) & np.isfinite(pr), pr, p0), n0, s0)
                    res['ess_' + kind] = er
            out.append(res)
            continue
        for kind, cross in (('fw', (a < x) & (b >= x)), ('bw', (a >= x) & (b < x))):
            ev_all = np.flatnonzero(cross) + 1                       # the first frame past m
            # first crossing since the end state, on all crossings (the previous crossing need not be free)
            fe = _first_from(lam, sid, ev_all, in_a if kind == 'fw' else in_b) if first_ends else None
            keep = fr[ev_all]
            ev = ev_all[keep]
            n_series = len(np.unique(sid[ev])) if len(ev) else 0
            # every crossing counts (not every series once, as the skip rates): the staple ensemble of m samples
            # crossings, and a series dwelling at m and recrossing it is what its local p measures. dp2_verify_1
            # (2026-12-12): per-series weights gave bw 0.34 / 0.26, fw 0.17 for three narrow windows; per
            # crossing 0.04 / 0.05 / 0.05 on the same history; the run measured 0.09 / 0.02 / 0.02
            pick = rng.choice(len(ev), min(max_events, len(ev)), replace=False) if len(ev) else np.zeros(0, int)
            use_all = np.zeros(len(ev), bool); use_all[pick] = True
            use_end = np.zeros(len(ev), bool)
            if first_ends:
                fidx = np.flatnonzero(fe[keep])
                if len(fidx):
                    use_end[rng.choice(fidx, min(max_events, len(fidx)), replace=False)] = True
            sel = use_all | use_end
            ev, use_all, use_end = ev[sel], use_all[sel], use_end[sel]
            U = np.empty((len(ev), N - m - 1), np.int32)
            D = np.empty((len(ev), m), np.int32)
            seglen = np.empty(len(ev), np.int32)
            for i, t in enumerate(ev):
                seg = lam[t:min(ends[t], t + max_len)]
                seglen[i] = len(seg)
                U[i] = np.searchsorted(np.maximum.accumulate(seg), nodes[m + 1:], 'left')
                D[i] = np.searchsorted(-np.minimum.accumulate(seg), -nodes[:m], 'left')
            p = np.full((m, N - m - 1), np.nan)
            nres = np.zeros((m, N - m - 1), np.int32)
            wv = None if ew is None else np.asarray(ew, float)[ev][:, None]
            # events per table entry: the free sample, except fw from A (l = 0) and bw towards B (r = N - 1): the
            # first-from-the-state events
            E = np.repeat(use_all[:, None], N - m - 1, axis=1)
            if first_ends and kind == 'bw':
                E[:, -1] = use_end
            for l in range(m):
                d = D[:, l:l + 1]
                first = U < d if kind == 'fw' else d < U             # the target side reached first
                ok = (np.minimum(U, d) < seglen[:, None]) & (use_end[:, None] if (first_ends and kind == 'fw'
                                                                                  and l == 0) else E)
                n_ok = ok.sum(0)
                nres[l] = n_ok
                with np.errstate(invalid='ignore', divide='ignore'):
                    if wv is None:
                        p[l] = np.where(n_ok > 0, (first & ok).sum(0) / np.maximum(n_ok, 1), np.nan)
                    else:
                        sw = (ok * wv).sum(0)
                        p[l] = np.where(sw > 0, ((first & ok) * wv).sum(0) / np.where(sw > 0, sw, 1.0), np.nan)
            res[kind] = (p, nres, n_series)
        if rpe is not None and getattr(ed, 'rpe_runs', 0):
            for kind in ('fw', 'bw'):
                pr, er = _passage_rpe(lam, sid, ends, ed, nodes, m, kind, max_events, max_len, rng)
                p0, n0, s0 = res[kind]
                res[kind] = (np.where((er >= rpe['min_ess']) & np.isfinite(pr), pr, p0), n0, s0)
                res['ess_' + kind] = er
        out.append(res)
    return out


def window_times(ed, nodes, q=0.9, n_start=300, max_len=None, prune=None, seed=0):
    """T[l, r]: the weighted q quantile of the exit time (frames) of (nodes[l], nodes[r]) from frames inside it,
    unweighted frames (each bin's sampled starts carry its frame count); exits cut by a series end count at the cut
    (a lower bound). inf where pruned: once a window's quantile exceeds `prune`, the wider ones (same l) are skipped."""
    lam, sid, ends = _series(ed)
    N = len(nodes)
    rng = np.random.default_rng(seed)
    fin = np.isfinite(lam)
    binof = np.full(len(lam), -1)
    binof[fin] = np.searchsorted(nodes, lam[fin], 'right') - 1      # bin b: nodes[b] < lam < nodes[b + 1] (ties: out)
    on_node = fin & np.isin(lam, nodes)
    binof[on_node] = -1
    Up, Dn, Sg, wts = [], [], [], []
    km = bool(getattr(ed, 'km', False))
    # durations count frames equally: the joint weights hide rare traps (OAH-G5: 7 interfaces with gaps > 1 in lambda); only
    # ed.wj_dur (off) would draw the starts in proportion to them
    ew = _wham_frame_weights(ed) if getattr(ed, 'wj_dur', False) else None
    for bi in range(N - 1):
        idx = np.flatnonzero(binof == bi)
        cnt = len(idx)
        drawn = False
        if ew is not None:
            idx = idx[ew[idx] > 0]
            cnt = float(ew[idx].sum())
            if len(idx) > n_start:
                drawn = True
                idx = rng.choice(idx, n_start, replace=True, p=ew[idx] / ew[idx].sum())
        elif cnt > n_start:
            idx = rng.choice(idx, n_start, replace=False)
        U = np.empty((len(idx), N), np.int64)
        D = np.empty((len(idx), N), np.int64)
        sl = np.empty(len(idx), np.int64)
        for i, t in enumerate(idx):
            stop = ends[t] if max_len is None else min(ends[t], t + max_len)
            seg = lam[t:stop]
            sl[i] = len(seg)
            U[i] = np.searchsorted(np.maximum.accumulate(seg), nodes, 'left')   # >= nodes[r]; len(seg) if never
            D[i] = np.searchsorted(-np.minimum.accumulate(seg), -nodes, 'left')  # <= nodes[l]
        Up.append(U); Dn.append(D); Sg.append(sl)
        if ew is not None and len(idx):              # equal weights on the weight-proportional draw (all frames: own weight)
            wts.append(np.full(len(idx), cnt / len(idx)) if drawn else ew[idx])
        else:
            wts.append(np.full(len(idx), cnt / max(len(idx), 1)))
    T = np.full((N, N), np.inf)
    for l in range(N - 2):
        for r in range(l + 2, N):                                     # a window holds at least one middle node
            t_all = np.concatenate([np.minimum(Up[bb][:, r], Dn[bb][:, l]) for bb in range(l, r)])
            w_all = np.concatenate([wts[bb] for bb in range(l, r)])
            if not len(t_all) or w_all.sum() <= 0:
                T[l, r] = 0.0
                continue
            o = np.argsort(t_all, kind='stable')
            if km:       # an exit not seen before the series ended (t = the series' length) is censored
                c_all = np.concatenate([np.minimum(Up[bb][:, r], Dn[bb][:, l]) >= Sg[bb] for bb in range(l, r)])
                T[l, r] = itf.km_quantile(t_all[o], c_all[o], w_all[o], q)
            else:
                cw = np.cumsum(w_all[o])
                T[l, r] = float(t_all[o][min(int(np.searchsorted(cw, q * cw[-1])), len(o) - 1)])
            if prune is not None and T[l, r] > prune:
                break
    return T


def skip_tables(ed, nodes):
    """Per node: up / down crossings, the series behind them, delta (q95 |d lambda| of the crossings) and the skip
    fractions: up[i, j] = up-crossings of i landing at or past j; dn[i, j] = down-crossings of j landing below i."""
    lam, sid, _ = _series(ed)
    a, b, s = lam[:-1], lam[1:], sid[1:]
    ok = np.isfinite(a) & np.isfinite(b)
    a, b, s = a[ok], b[ok], s[ok]
    N = len(nodes)
    n_up, n_dn, ser_up, ser_dn = (np.zeros(N, int) for _ in range(4))
    delta = np.full(N, np.nan)
    up_skip, dn_skip = np.zeros((N, N)), np.zeros((N, N))
    for i, x in enumerate(nodes):
        u, d = (a < x) & (b >= x), (a >= x) & (b < x)
        n_up[i], n_dn[i] = u.sum(), d.sum()
        ser_up[i] = len(np.unique(s[u])) if u.any() else 0
        ser_dn[i] = len(np.unique(s[d])) if d.any() else 0
        if (u | d).any():
            delta[i] = np.quantile(np.abs(b - a)[u | d], 0.95)
        # skip fractions with every series weighted once (its crossings share weight 1): a few series dwelling at a
        # level otherwise set the statistic (OAH-G5 replays: 26 of 857 series held 57% of the crossings, skip 0.13 vs
        # 0.41 for the rest; own runs 0.38). Passages (passage_tables) count every crossing instead.
        if u.any():
            su = s[u]
            wu = 1.0 / np.bincount(su)[su]
            o = np.argsort(b[u]); cw = np.r_[0, np.cumsum(wu[o])]
            up_skip[i] = 1 - cw[np.searchsorted(b[u][o], nodes, 'left')] / cw[-1]
        if d.any():
            sd = s[d]
            wd = 1.0 / np.bincount(sd)[sd]
            o = np.argsort(b[d]); cw = np.r_[0, np.cumsum(wd[o])]
            dn_skip[:, i] = cw[np.searchsorted(b[d][o], nodes, 'left')] / cw[-1]
    return dict(n_up=n_up, n_dn=n_dn, ser_up=ser_up, ser_dn=ser_dn, delta=delta, up=up_skip, dn=dn_skip)


def _delta_near(delta, k):
    if np.isfinite(delta[k]):
        return delta[k]
    have = np.flatnonzero(np.isfinite(delta))
    return float(delta[have[np.argmin(np.abs(have - k))]]) if len(have) else np.nan


def pair_ok(sk, nodes, cfg, margin=1.0):
    """Skip rule per pair (i, j), i < j consecutive interfaces: measured (series >= skip_min_series at both interior
    ends) -> skip_up[i -> j] and skip_dn[j -> i] <= skip_eps / margin; else spacing >= c x margin x delta (at the
    interior member). The lambda_A pair always takes the gap rule (as check's gap_a). Returns (ok, measured) (N, N)."""
    N = len(nodes)
    eps = float(cfg.get('skip_eps', cfg.get('eps', 0.01))) / margin
    c = float(cfg.get('c', 1.0)) * margin
    nmin = int(cfg.get('skip_min_series', 50))
    # the lambda_A pair: no skip / gap rule where the first window's empty shooting regions are accepted
    # (empty_region_first = false: a steep state exit, first frames jump past lambda_1; infretis only rejects those
    # moves); p0's floor places lambda_1 then
    first_free = not cfg.get('empty_region_first', True)
    ok, meas = np.zeros((N, N), bool), np.zeros((N, N), bool)
    for i in range(N - 1):
        for j in range(i + 1, N):
            if i == 0 and first_free:
                ok[i, j] = True
                continue
            m_up = i > 0 and sk['ser_up'][i] >= nmin
            m_dn = j == N - 1 or sk['ser_dn'][j] >= nmin
            if i > 0 and m_up and m_dn:
                meas[i, j] = True
                ok[i, j] = sk['up'][i, j] <= eps and (j == N - 1 or sk['dn'][i, j] <= eps)
            else:
                d = _delta_near(sk['delta'], j if i == 0 else i)
                ok[i, j] = not np.isfinite(d) or (nodes[j] - nodes[i]) >= c * d
    return ok, meas


def pair_penalty(sk, nodes, cfg, margin=1.0):
    """The skip rule, soft: per pair (i, j) w_skip x ln(rate / limit)^2 above the limit. Measured pairs (as pair_ok):
    the up and down skip rates against skip_eps / margin; unmeasured: the gap rule's stand-in, ln(c x margin x
    delta / spacing)^2 below it. Skips cost efficiency, not correctness (REPORT.md); at a trap's top the exit
    jumps over every interface the time rule allows (OAH-G5 passes 3-5: no set with hard skips), so the time rule
    wins there and the skip is charged."""
    N = len(nodes)
    eps = float(cfg.get('skip_eps', cfg.get('eps', 0.01))) / margin
    c = float(cfg.get('c', 1.0)) * margin
    nmin = int(cfg.get('skip_min_series', 50))
    w = float(cfg.get('dp2_w_skip', 3.0))
    first_free = not cfg.get('empty_region_first', True)
    pen = np.zeros((N, N))

    def over(x, lim):
        return max(np.log(max(x, 1e-12) / lim), 0.0) ** 2 if np.isfinite(x) else 0.0
    for i in range(N - 1):
        for j in range(i + 1, N):
            if i == 0 and first_free:
                continue
            m_up = i > 0 and sk['ser_up'][i] >= nmin
            m_dn = j == N - 1 or sk['ser_dn'][j] >= nmin
            if i > 0 and m_up and m_dn:
                pen[i, j] = w * (over(sk['up'][i, j], eps) + (over(sk['dn'][i, j], eps) if j < N - 1 else 0.0))
            else:
                d = _delta_near(sk['delta'], j if i == 0 else i)
                if np.isfinite(d) and d > 0:
                    pen[i, j] = w * over(c * d, nodes[j] - nodes[i])
    return pen


def balance(pt, h_mart, N, cfg):
    """fw[i, j, k], bw[i, j, k] for i < j < k (j the middle): measured where enough passages resolve, else the
    martingale value of the model's levels; src[i, j, k] True where measured."""
    nmin_ev = int(cfg.get('dp2_min_events', 100))
    nmin_ser = int(cfg.get('skip_min_series', 50))
    fw = np.full((N, N, N), np.nan)
    bw = np.full((N, N, N), np.nan)
    src = np.zeros((N, N, N), bool)
    for j in range(1, N - 1):
        hl, hm, hr = h_mart[:j, None], h_mart[j], h_mart[None, j + 1:]
        with np.errstate(invalid='ignore', divide='ignore'):
            f_mod = np.clip((hm - hl) / (hr - hl), 0, 1)
        f_mod = np.where(np.isfinite(f_mod), f_mod, 0.5)
        pf, nf, sf = pt[j - 1]['fw']
        pb, nb, sb = pt[j - 1]['bw']
        mf = (nf >= nmin_ev) & (sf >= nmin_ser) & np.isfinite(pf)
        mb = (nb >= nmin_ev) & (sb >= nmin_ser) & np.isfinite(pb)
        fw[:j, j, j + 1:] = np.where(mf, pf, f_mod)
        bw[:j, j, j + 1:] = np.where(mb, pb, 1 - f_mod)
        src[:j, j, j + 1:] = mf & mb
    return fw, bw, src


def solve(pc, w3):
    """Cheapest chain 0 -> ... -> N-1: best[i, j] = min cost of a chain ending i, j; moving to k adds pc[j, k] and the
    window cost w3[i, j, k] of j (inf: infeasible). The first pair (0, j) has no window yet. Returns the node chain or
    None; solve.reach = the highest node any chain reaches."""
    N = len(pc)
    best = np.full((N, N), np.inf)
    arg = np.full((N, N), -1, int)
    best[0, 1:] = pc[0, 1:]
    for j in range(1, N - 1):
        col = best[:j, j]
        if not np.isfinite(col).any():
            continue
        tot = col[:, None] + pc[j][None, :] + w3[:j, j, :]                  # (i, k)
        tot[:, :j + 1] = np.inf
        i_best = np.argmin(tot, axis=0)
        cand = tot[i_best, np.arange(N)]
        better = cand < best[j]
        best[j, better], arg[j, better] = cand[better], i_best[better]
    solve.reach = int(np.max(np.flatnonzero(np.isfinite(best).any(axis=0)), initial=0))
    i = int(np.argmin(best[:, N - 1]))
    if not np.isfinite(best[i, N - 1]):
        return None
    chain, j, k = [N - 1, i], i, N - 1
    while j != 0:
        j, k = int(arg[j, k]), j
        chain.append(j)
    return chain[::-1]


def place_dp2(model, paths, ed, cfg, mode='staple', log=None, tables=None):
    """The dp2 set. `paths`: the pool's stored paths (the state levels of the end pairs, as place_dp); `ed`: the
    ExitData history. Returns dict(interfaces, tier, fw, bw, T, p, ...) or None; `tables` reuses precomputed ones."""
    t0 = time.time()
    joint = getattr(ed, 'wj', None) is not None
    cfg_b = cfg
    if joint:     # joint WHAM weights (pass 1): the events' effective sample size gates 'measured', fewer series needed
        cfg_b = dict(cfg, dp2_min_events=int(cfg.get('wham_min_events', 20)),
                     skip_min_series=int(cfg.get('wham_min_series', 15)))
        if 'wham_p_floor_first' in cfg:         # the first pair's hard floor (P(reach lambda_1 | excursion from A)) in pass 1
            cfg = dict(cfg, p_floor_first=float(cfg['wham_p_floor_first']))
    margin = float(cfg.get('place_margin', 1.25))
    steps = itf._steps(paths)
    la, lb = float(model.lambda_a), float(model.lambda_b)
    h_a, h_b = itf.state_levels(model, steps, la, lb)
    known_a, known_b = h_a > 0, h_b < 1
    if tables is None:
        nodes, h_pair, h_mart = grid(model, ed, cfg, h_a, h_b)
        budget = float(cfg.get('duration_budget', 0) or 0)
        tables = dict(nodes=nodes, h_pair=h_pair, h_mart=h_mart,
                      pt=passage_tables(ed, nodes, first_ends=_first_mode(cfg), rpe=_rpe_mode(cfg), mc=_mc_mode(cfg),
                                        wham=_wham_mode(cfg)), sk=skip_tables(ed, nodes),
                      T=window_times(ed if getattr(ed, 'dur_ed', None) is None else ed.dur_ed, nodes, prune=3 * budget if budget > 0 else None,
                                     max_len=int(8 * budget) if budget > 0 else None))
    nodes, h_pair, h_mart, pt, sk, T = (tables[k] for k in ('nodes', 'h_pair', 'h_mart', 'pt', 'sk', 'T'))
    N = len(nodes)
    t_tab = time.time() - t0
    # pair cost and end-pair floors (the model's levels, as place_dp)
    p_star = float(cfg.get('target_p', 0.3))
    p = np.ones((N, N))
    for i in range(N - 1):
        for j in range(i + 1, N):
            p[i, j] = itf._pair_p(h_pair[i], h_pair[j], i == 0, j == N - 1, known_a, known_b)
    with np.errstate(divide='ignore'):
        pc = np.log(p / p_star) ** 2
    # the [0+] pair: the measured p0 (passages that leave A) where enough resolve, else the model's (as place_dp).
    # OAH-G5: the model's p0 >= 0.25 put lambda_1 at 0.44-0.81, where the runs measured p0 0.01-0.09
    if 'p0' not in tables:
        tables['p0'] = p0_table(ed, nodes)
    p0m, d0m, n0 = tables['p0']
    # measured where every pooled run resolves it (resolved weight ~ the number of runs) from >= skip_min_series paths
    n_runs = max(sum(1 for g in ed.groups if g['W'].ndim == 2 and g['W'].shape[1] > 1 and (g['W'][:, 1] > 0).any()), 1)
    if getattr(ed, 'wj', None) is not None:
        n_runs = 1                                         # one pooled set of joint weights
    n0_min = int(cfg_b.get('dp2_min_events', 100)) if joint else int(cfg.get('skip_min_series', 50))
    use0 = (d0m >= 0.5 * n_runs) & (n0 >= n0_min) & np.isfinite(p0m)       # wham: n0 = the weights' effective sample size
    p[0, 1:] = np.where(use0[1:], p0m[1:], p[0, 1:])
    with np.errstate(divide='ignore'):
        pc = np.log(p / p_star) ** 2
    okp, measp = pair_ok(sk, nodes, cfg, margin)
    f_first, f_last = float(cfg.get('p_floor_first', cfg.get('p_floor', 0.05))), float(cfg.get('p_floor_last',
                                                                                              cfg.get('p_floor', 0.05)))
    pair_feas = np.ones((N, N), bool)                  # skips are charged (pair_penalty), not forbidden
    pair_feas[0, :] &= p[0, :] >= f_first
    pair_feas[:, N - 1] &= p[:, N - 1] >= f_last
    pair_feas[0, N - 1] = False
    skip_pen = pair_penalty(sk, nodes, cfg, margin)
    pc = np.where(pair_feas, pc + skip_pen, np.inf)
    fw, bw, src = balance(pt, h_mart, N, cfg_b)
    budget = float(cfg.get('duration_budget', 0) or 0)
    time_ok = np.ones((N, N), bool) if budget <= 0 else (T <= budget)
    max_empty = float(cfg.get('max_empty', cfg.get('duration_max_empty', cfg.get('eps', 0.01))))
    # window balance, soft: below its floor a window costs w x ln(floor / p)^2 (fw weighted above bw: fw has priority).
    # A floor yields only where no spacing reaches it, and only there: OAH-G5 pass 3's plateau top (1.8697) under a
    # wall that cannot be split (crossings jump ~0.03 per frame) has fw 0.04-0.08 to the first allowed interface;
    # global floor tiers dropped the floor everywhere for one such window.
    f0, b0 = float(cfg.get('p_floor', 0.05)), float(cfg.get('p_floor_bw', cfg.get('p_floor', 0.05)))
    w_f, w_b = float(cfg.get('dp2_w_fw', 10.0)), float(cfg.get('dp2_w_bw', 3.0))
    with np.errstate(invalid='ignore', divide='ignore'):
        pen_f = np.where(np.isfinite(fw), np.maximum(np.log(f0 / np.maximum(fw, 1e-3)), 0.0) ** 2, 0.0)
        pen_b = np.where(np.isfinite(bw), np.maximum(np.log(b0 / np.maximum(bw, 1e-3)), 0.0) ** 2, 0.0)
    # the hard minimum (p_min, default 0.1; the verification's limit): a window below it costs dp2_w_min (1000) x
    # ln(p_min / p)^2, so the dp goes below it only where no set avoids it (reported as below_min)
    # place_p_min (default p_min): the placement's own hard minimum, above the verification's p_min by a margin: windows the
    # dp put at a predicted 0.12-0.16 measured 0.09-0.10 (OAH-G5 run 3, passes 4-5; the prediction's scatter ~ x1.4-1.6)
    p_min, w_m = float(cfg.get('place_p_min', cfg.get('p_min', 0.1))), float(cfg.get('dp2_w_min', 1000.0))
    with np.errstate(invalid='ignore', divide='ignore'):
        lo = np.fmin(fw, bw)
        pen_m = np.where(np.isfinite(lo), np.maximum(np.log(p_min / np.maximum(lo, 1e-3)), 0.0) ** 2, 0.0)
    w3 = w_f * pen_f + w_b * pen_b + w_m * pen_m
    # smooth time cost (off by default): a window whose q90 exit time T exceeds dp2_t_ref frames costs dp2_w_time x
    # ln(T / t_ref)^2, so the program trades a longer window against more interfaces before the hard budget binds
    w_t, t_ref = float(cfg.get('dp2_w_time', 0.0)), float(cfg.get('dp2_t_ref', 0.0) or 0.0)
    if w_t > 0 and t_ref > 0:
        with np.errstate(invalid='ignore', divide='ignore'):
            pen_t = np.where(np.isfinite(T) & (T > t_ref), np.log(np.maximum(T, 1.0) / t_ref) ** 2, 0.0)
        w3 = w3 + w_t * pen_t[:, None, :]                              # T[i, k]: the window (i, j, k) for every middle j
    w3 = np.where(time_ok[:, None, :], w3, np.inf)
    series = [(x, x, 1.0) for x in ed.lams]

    def n_below_min(ch):
        return sum(1 for e in range(1, len(ch) - 1) if lo[ch[e - 1], ch[e], ch[e + 1]] < p_min)

    # empty shooting regions (per series, `empty_fraction`): a window above max_empty is banned and the program solved
    # again, unless the bans push a window below p_min: then the previous set is kept and its empty windows accepted
    # (the p minimum outranks the empty-region cap; infretis only rejects those moves)
    banned = np.zeros((N, N), bool)
    accepted = set()
    chain, rounds, prev = None, 0, None
    for _ in range(25):
        rounds += 1
        chain = solve(pc, np.where(banned[:, None, :], np.inf, w3))
        if chain is not None and prev is not None and n_below_min(chain) > n_below_min(prev[0]):
            chain = None
        if chain is None:
            if prev is None:
                break
            chain, last_bad = prev
            for i, k in last_bad:
                banned[i, k] = False
                accepted.add((i, k))
            break
        bad = []
        for e in range(1, len(chain) - 1):
            i, j, k = chain[e - 1], chain[e], chain[e + 1]
            if (i, k) in accepted:
                continue
            n_exc, p_e = empty_fraction(series, nodes[i], nodes[j], nodes[k])
            if n_exc >= 20 and p_e > max_empty:
                bad.append((i, k))
        if not bad:
            break
        for i, k in bad:
            banned[i, k] = True
        prev = (chain, bad)
    if chain is None or len(chain) < 4:
        reach = float(nodes[solve.reach])
        if log:
            itf.common.say(f'placement (dp2): no feasible set (chains reach lambda {reach:.5f})', log=log)
        return dict(interfaces=None, reach=reach, tables=tables, fw=fw, bw=bw, src=src, pc=pc, time_ok=time_ok,
                    pair_feas=pair_feas, banned=banned, t_tables=t_tab)
    tier = (f0, b0)
    lv = [float(nodes[k]) for k in chain]
    win = [(chain[e - 1], chain[e], chain[e + 1]) for e in range(1, len(chain) - 1)]
    out = dict(interfaces=lv, tier=tier, rounds=rounds, n_grid=N, p0_measured=bool(use0[chain[1]]), t_tables=t_tab, t_total=time.time() - t0,
               below_floor=[e + 1 for e, w in enumerate(win) if fw[w] < f0 or bw[w] < b0],
               below_min=[e + 1 for e, w in enumerate(win) if lo[w] < p_min],
               empty_accepted=[[float(nodes[w[0]]), float(nodes[w[1]]), float(nodes[w[2]])] for w in win
                               if (w[0], w[2]) in accepted],
               p=[float(p[chain[e], chain[e + 1]]) for e in range(len(chain) - 1)],
               fw=[float(fw[w]) for w in win], bw=[float(bw[w]) for w in win],
               measured=[bool(src[w]) for w in win], T90=[float(T[w[0], w[2]]) for w in win],
               skip_measured=[bool(measp[chain[e], chain[e + 1]]) for e in range(len(chain) - 1)],
               skip_charged=[e for e in range(len(chain) - 1) if skip_pen[chain[e], chain[e + 1]] > 0],
               tables=tables)
    return out


def empty_fraction(series, L, M, R):
    """Excursions through (L, R) that cross M and have no frame strictly inside: (number of excursions, fraction),
    every series weighted once (its excursions share weight 1; as the skip rates: a series dwelling at the window
    otherwise sets the fraction). Excursions that jump the whole window in one step count as empty."""
    n_tot, w_tot, w_emp = 0, 0.0, 0.0
    for lam, _, _ in series:
        inside = (lam > L) & (lam < R)
        cnt = []
        edges = np.flatnonzero(np.diff(np.r_[False, inside, False]))
        for a, b in zip(edges[::2], edges[1::2] - 1):
            lo_, hi_ = max(a - 1, 0), min(b + 1, len(lam) - 1)
            seg = lam[lo_:hi_ + 1]
            if seg.min() < M <= seg.max():
                cnt.append(b - a + 1)
        jump = ((lam[:-1] <= L) & (lam[1:] >= R)) | ((lam[:-1] >= R) & (lam[1:] <= L))
        cnt += [0] * int(jump.sum())
        if cnt:
            c = np.asarray(cnt)
            n_tot += len(c)
            w_tot += 1.0
            w_emp += float(np.mean(c == 0))
    return n_tot, (w_emp / w_tot if w_tot else np.nan)


def check2(ed, interfaces, cfg, nodes_extra=()):
    """The dp2 rules on a set, on the data `ed` (an ExitData: placement history, or a run's own paths + long moves):
    per window fw, bw (measured; nan where unresolved, with the resolved passages), T90, empty fraction; per pair
    the skip rates (or gap / delta). No margin (the verify limits)."""
    lv = np.asarray(interfaces, float)
    N = len(lv)
    pt = passage_tables(ed, lv, first_ends=_first_mode(cfg), rpe=_rpe_mode(cfg), mc=_mc_mode(cfg), wham=_wham_mode(cfg))
    sk = skip_tables(ed, lv)
    budget = float(cfg.get('duration_budget', 0) or 0)
    T = window_times(ed, lv, max_len=int(8 * budget) if budget > 0 else None)
    okp, measp = pair_ok(sk, lv, cfg, 1.0)
    series = [(x, x, 1.0) for x in ed.lams]
    rows = []
    for j in range(1, N - 1):
        pf, nf, sf = pt[j - 1]['fw']
        pb, nb, sb = pt[j - 1]['bw']
        n_exc, p_e = empty_fraction(series, lv[j - 1], lv[j], lv[j + 1])
        rows.append(dict(m=j, L=lv[j - 1], M=lv[j], R=lv[j + 1], fw=float(pf[j - 1, 0]), n_fw=int(nf[j - 1, 0]),
                         bw=float(pb[j - 1, 0]), n_bw=int(nb[j - 1, 0]), T90=float(T[j - 1, j + 1]),
                         p_empty=p_e if n_exc >= 20 else np.nan, skip_ok=bool(okp[j, j + 1]), skip_measured=bool(measp[j, j + 1]),
                         skip_up=float(sk['up'][j, j + 1]),
                         gap_delta=float((lv[j + 1] - lv[j]) / _delta_near(sk['delta'], j))))
    return dict(rows=rows, pair0_ok=bool(okp[0, 1]))

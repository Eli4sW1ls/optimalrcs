"""Interface placement: a plan in the natural coordinate, a cost check and the spacing gate (constraint 9).

    plan   = plan_natural(model, view, cfg)                 # levels equally spaced in u(h), ratio cap, length budget
    placed = place(model, paths, plan, cfg, mode)           # greedy thinning until every check passes, then refill
    table  = check(paths, interfaces, cfg, mode)            # all checks on a set of sampled paths

`paths` are whole sampled paths at the sampler's resolution (one lambda value per saved frame), each with a
weight: (lam, w) pairs from `path_arrays`. Checks (defaults eps = 1%, c = 1, n_A = 3, n_sh = 3):

- skip, both directions: P(a step crossing lambda_k also crosses the next interface) <= skip_eps (default eps),
  where lambda_k has at least 100 crossings in that direction; and P(it also crosses the interface after that, two
  skipped) <= skip2_eps (default eps). A single skip only costs a little efficiency (infretis handles skipped
  interfaces), a double one is more delicate, so loop_z_dp_u sets 5% and 1%;
- gap (waived where the skip rate is measured, >= 100 crossings; `gap_if_unmeasured = false` keeps it everywhere):
  lambda_{k+1} - lambda_k >= c delta(lambda_k), delta = 95% quantile of |d lambda| over the steps crossing
  lambda_k (the only test where crossings are rare; delta borrowed from the nearest sampled level, and the
  interface marked unverified, where a level has no crossings);
- distance from the states: the 5% quantile of s - lambda_A on frames crossing the first interface >= n_A RMS
  steps of s; the same for the last interface against B;
- shooting-region occupancy per ensemble: an excursion of a path through the ensemble's window (L, R) that
  crosses M must hold frames strictly inside: P(no frame inside) <= eps and the 5% quantile of frames inside
  >= n_sh, the latter not for [0+], whose short A -> A excursions are legitimate (for RETIS the window is (lambda_0, lambda_B) with M = lambda_i, for staples the sampler's own
  (lambda_{i-1}, lambda_i, lambda_{i+1}));
- single-step turns: the fraction of turns (the staple turn rule replayed on lambda) completed within one step of
  the extremum <= eps.

Placement thins with limits stricter than the gate by `place_margin` (hysteresis). Thinning can leave a pair of
neighbours far apart in crossing probability, so `refill` then re-inserts, into every pair whose ratio exceeds
`max_ratio` (end pairs measured from the effective state levels of `state_levels`), the best-splitting candidate
that passes the same margined limits as the thinning. Config keys under
[interfaces]: refill (default true), refill_candidates (40). Where the dynamics cross a committor stretch in a few
saved frames no candidate passes: that limit is set by the sampler resolution, not by lambda.

Reference start (`[interfaces] start = "reference"`, for passes 1..`reference_passes`, 0 = every pass): instead of
thinning a fresh natural plan, start from the interface set that was just sampled, carried over to the new lambda
at the same committor levels: pass 1 from infinit's last set (`seed_reference_levels`: the mean committor at the
first crossings of each seed interface), pass k > 1 from pass k-1's set (h = lambda_{k-1}'s levels). If the carried
set is thinned and refilled as usual, and so is the natural plan; the reference result is kept unless it leaves a
pair of neighbours more than max_ratio apart (`worst_ratio`) that the plan's result closes better, or fails the gate.
The set then changes by a few interfaces per pass instead of being re-placed whole. (loop_zu_b_ref pass 1: infinit's
crowded levels near the barrier landed on the ridge, thinning removed them all and the set ended at q 0.02: worst
ratio ~50, one ensemble from q 0.02 to B, against 13 interfaces from the plan.)
"""
import json
import os

import numpy as np

import common
import natural
from loop import ase_systems


# ---------------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------------
def path_arrays(pool, model, passes=None, state_cv=0, max_paths=5000, lineage='include'):
    """[(lam, s, w), ...] of the stored whole paths of the given passes under `model` (None = the recorded lambda)."""
    passes = pool.passes() if passes is None else passes
    out = []
    for k in sorted(passes, reverse=True):
        z, m = pool.load(k)
        starts = np.r_[0, np.cumsum(z['raw_n'])[:-1]]
        W = z['raw_W']
        for i in range(len(z['raw_n'])):
            if lineage == 'exclude' and z['raw_tainted'][i]:
                continue
            cv = z['raw_cv'][starts[i]:starts[i] + z['raw_n'][i]].astype(float)
            lam = cv[:, 0] if model is None else model(cv[:, 1:])
            w = float(W[i].max()) if W.shape[1] else 1.0
            if w <= 0 or len(lam) < 2:
                continue
            out.append((lam, cv[:, 1 + state_cv], w))
            if len(out) >= max_paths:
                return out
    return out


def _steps(paths):
    """Concatenated lag-1 steps (a, b, s_b, w) over all paths."""
    a, b, sb, w = [], [], [], []
    for lam, s, wt in paths:
        a.append(lam[:-1]); b.append(lam[1:]); sb.append(s[1:]); w.append(np.full(len(lam) - 1, wt))
    return np.concatenate(a), np.concatenate(b), np.concatenate(sb), np.concatenate(w)


def rms_step_s(paths):
    d, w = [], []
    for lam, s, wt in paths:
        d.append(np.diff(s)); w.append(np.full(len(s) - 1, wt))
    d, w = np.concatenate(d), np.concatenate(w)
    return float(np.sqrt(np.average(d * d, weights=w)))


# ---------------------------------------------------------------------------------------------------
# checks
# ---------------------------------------------------------------------------------------------------
def crossing_stats(steps, level, nxt_up=None, nxt_dn=None, min_cross=100, nxt2_up=None, nxt2_dn=None):
    """Up and down crossings of `level`: counts, skip rates to the next interface in each direction (and to the one
    after it: two interfaces skipped, `nxt2_*`), and the 95% quantile of |d lambda| over the crossing steps."""
    a, b, sb, w = steps
    up = (a < level) & (b >= level)
    dn = (a >= level) & (b < level)
    out = dict(n_up=int(up.sum()), n_dn=int(dn.sum()))
    wu, wd = w[up], w[dn]
    out['skip_up'] = float(np.sum(wu[b[up] >= nxt_up]) / wu.sum()) if nxt_up is not None and up.any() else np.nan
    out['skip_dn'] = float(np.sum(wd[b[dn] < nxt_dn]) / wd.sum()) if nxt_dn is not None and dn.any() else np.nan
    out['skip2_up'] = float(np.sum(wu[b[up] >= nxt2_up]) / wu.sum()) if nxt2_up is not None and up.any() else np.nan
    out['skip2_dn'] = float(np.sum(wd[b[dn] < nxt2_dn]) / wd.sum()) if nxt2_dn is not None and dn.any() else np.nan
    out['skip_up_ok'] = out['n_up'] < min_cross or out['skip_up'] <= 0 or np.isnan(out['skip_up'])
    out['skip_dn_ok'] = out['n_dn'] < min_cross or out['skip_dn'] <= 0 or np.isnan(out['skip_dn'])
    cross = up | dn
    out['delta'] = float(np.quantile(np.abs(b[cross] - a[cross]), 0.95)) if cross.any() else np.nan
    out['first_frames_s'] = sb[up]
    return out


def turn_stats(paths, interfaces, max_paths=2000):
    """Turns under the staple turn rule replayed on lambda: fraction completed within one step of the extremum."""
    lv = np.sort(np.asarray(interfaces, float))
    n_lv = len(lv)
    one, total = 0.0, 0.0
    for lam, s, wt in paths[:max_paths]:
        mx = mn = lam[0]
        i_mx = i_mn = 0
        for i in range(1, len(lam)):
            x = lam[i]
            if x > mx:
                mx, i_mx = x, i
            if x < mn:
                mn, i_mn = x, i
            k_up = np.searchsorted(lv, mx, side='right')
            j_dn = np.searchsorted(lv, mn, side='left')
            turn_up = k_up >= 2 and x < lv[k_up - 2]
            turn_dn = j_dn + 1 < n_lv and x > lv[j_dn + 1]
            if turn_up or turn_dn:
                ext = i_mx if turn_up else i_mn
                total += wt
                if i - ext <= 1:
                    one += wt
                mx = mn = x
                i_mx = i_mn = i
    return dict(n_turns=float(total), single_step=float(one / total) if total > 0 else np.nan)


def window_stats(paths, L, M, R, min_frames=1):
    """Excursions through (L, R) that cross M: fraction without a frame strictly inside and the 5% quantile of
    the frames inside (weighted)."""
    inside_counts, w_all, empty = [], [], []
    for lam, s, wt in paths:
        inside = (lam > L) & (lam < R)
        edges = np.flatnonzero(np.diff(np.r_[False, inside, False]))
        for a, b in zip(edges[::2], edges[1::2] - 1):
            lo, hi = max(a - 1, 0), min(b + 1, len(lam) - 1)
            seg = lam[lo:hi + 1]
            if seg.min() < M <= seg.max():
                inside_counts.append(b - a + 1)
                w_all.append(wt)
        # excursions that jump the whole window in one step: a step from <= L to >= R or back
        jump = ((lam[:-1] <= L) & (lam[1:] >= R)) | ((lam[:-1] >= R) & (lam[1:] <= L))
        for _ in range(int(jump.sum())):
            inside_counts.append(0)
            w_all.append(wt)
    if not inside_counts:
        return dict(n_excursions=0, p_empty=np.nan, q05_frames=np.nan)
    c, w = np.array(inside_counts, float), np.array(w_all, float)
    o = np.argsort(c)
    cw = np.cumsum(w[o]) / w.sum()
    return dict(n_excursions=len(c), p_empty=float(np.sum(w[c == 0]) / w.sum()),
                q05_frames=float(c[o][np.searchsorted(cw, 0.05)]))


def ensembles_of(interfaces, mode):
    """(e, L, M, R) windows of the ensembles (infretis column e >= 1)."""
    lv = list(map(float, interfaces))
    out = [(1, lv[0], lv[0], lv[1])]
    for e in range(2, len(lv)):
        if mode == 'retis':
            out.append((e, lv[0], lv[e - 1], lv[-1]))
        else:
            out.append((e, lv[e - 2], lv[e - 1], lv[e]))
    return out


def _place_limits(cfg, margin):
    """Skip and gap limits of a placement gate (stricter than `check` by `margin`): skip_eps, skip2_eps divided by
    it; the gap multiple c x margin, or `place_c` if set (an absolute multiple of delta, applied as is)."""
    eps = float(cfg.get('eps', 0.01))
    c = float(cfg['place_c']) if cfg.get('place_c') is not None else float(cfg.get('c', 1.0)) * margin
    # c_low: the narrowest gap a dp placement allows (`c_min`, adaptive gap rule); the steps that refine a dp set
    # (even_regions, balance_regions) refuse below it, not below the full c
    c_low = c * float(cfg.get('c_min', cfg.get('c', 1.0))) / float(cfg.get('c', 1.0)) if cfg.get('place_c') is None \
        else c
    return dict(skip_eps=float(cfg.get('skip_eps', eps)) / margin, skip2_eps=float(cfg.get('skip2_eps', eps)) / margin,
                c=c, c_low=c_low, gap_if_unmeasured=_place_gap_waived(cfg))


def _place_gap_waived(cfg):
    """Placement gates: the gap rule (spacing >= c x the step delta) is waived where the skip rate is measured
    (>= 100 crossings), unless `place_gap_always` (default false). On loop_z_dp_c (2026-11-27) the pool's measured skip
    rate passed pairs at 0.6-1.2 delta that skipped 1.1-1.8% on the next run's own paths (above eps); at >= 1.2 delta
    the own-path rate was ~0.1%. The own-path re-check (`check` with the plain config) keeps the waiver."""
    return (bool(cfg.get('gap_if_unmeasured', True)) and not bool(cfg.get('place_gap_always', False))
            and cfg.get('method', 'plan') != 'dp')              # the dp applies the gap rule everywhere


# All check names. `plan` placement treats every one of PLAN_HARD as a failure (the original gate); the dp path only
# the hard limits of the staple theory (infretis examples/staple_interface_optimum/REPORT.md, sec. 8-9): the spacing
# gate (gaps below ~1.5-2 RMS steps cost 5x), shooting regions (NSG rejections) and the infinite-swap bandwidth
# (paths spanning > 10 ensembles leave the exact permanent). Skips and single-step turns are symptoms of a gap below
# the gate and cost efficiency, not correctness; they are reported. Override with [interfaces] hard_checks.
PLAN_HARD = ('skip_up', 'skip_dn', 'skip2_up', 'skip2_dn', 'gap', 'gap_b', 'dist_a', 'dist_b', 'empty_region',
             'region_frames', 'single_step_turns')
DP_HARD = ('gap', 'gap_a', 'gap_b', 'empty_region', 'bandwidth')


def hard_checks(cfg):
    """The check names that fail a set under this [interfaces] config (the others are reported only)."""
    if cfg.get('hard_checks') is not None:
        return tuple(cfg['hard_checks'])
    return DP_HARD if cfg.get('method', 'plan') == 'dp' else PLAN_HARD


def bandwidth(paths, interfaces, q=0.9):
    """Ensembles a path is valid in: interfaces inside its lambda range, + 1 ([i*] for every crossed i, plus the
    turn). Weighted `q` quantile over the paths; infretis keeps the exact permanent up to 10."""
    lv = np.asarray(interfaces, float)
    n = np.array([np.sum((lv > lam.min()) & (lv < lam.max())) + 1 for lam, _, _ in paths], float)
    w = np.array([wt for _, _, wt in paths], float)
    if not len(n):
        return np.nan
    o = np.argsort(n)
    return float(n[o][np.searchsorted(np.cumsum(w[o]) / w.sum(), q)])


def check(paths, interfaces, cfg, mode, verified=None):
    """Spacing checks of an interface set on the sampled paths.

    Rows per interface (crossings, skip rates, gap / delta, distances to the states) and per ensemble (empty
    shooting regions, frames inside), single-step turns and the bandwidth. `fails` holds the checks of
    `hard_checks(cfg)` that fail, `notes` the others; `ok` = no fails."""
    eps = float(cfg.get('eps', 0.01))
    lim = dict(skip=float(cfg.get('skip_eps', eps)), skip2=float(cfg.get('skip2_eps', eps)), c=float(cfg.get('c', 1.0)),
               c_min=float(cfg.get('c_min', cfg.get('c', 1.0))),
               n_a=float(cfg.get('n_a', 3)), n_sh=float(cfg.get('n_sh', 3)), empty=float(cfg.get('max_empty', eps)),
               band=float(cfg.get('max_band', 10)))
    # the gap rule stands in for an unmeasured skip rate in the plan gate; the dp gate applies it everywhere
    gap_waived = bool(cfg.get('gap_if_unmeasured', cfg.get('method', 'plan') != 'dp'))
    # gap_waive_min_cross (set by the duration step): a gap below the rule passes where the skip rate across it is
    # measured on at least that many crossings and is <= gap_waive_skip (reported as gap_low)
    wmin = cfg.get('gap_waive_min_cross')
    wskip = float(cfg.get('gap_waive_skip', lim['skip']))
    lv = [float(v) for v in interfaces]
    steps, sigma_s = _steps(paths), rms_step_s(paths)
    st = [crossing_stats(steps, lv[k], nxt_up=lv[k + 1] if k + 1 < len(lv) else None,
                         nxt_dn=lv[k - 1] if k > 0 else None, nxt2_up=lv[k + 2] if k + 2 < len(lv) else None,
                         nxt2_dn=lv[k - 2] if k >= 2 else None) for k in range(len(lv))]
    deltas = np.array([s['delta'] for s in st])
    found = []                                                      # (name, where, value), hard or not

    def delta_at(k):                                                # own delta, else the nearest measured one
        if np.isfinite(deltas[k]):
            return deltas[k]
        have = np.flatnonzero(np.isfinite(deltas))
        return float(deltas[have[np.argmin(np.abs(have - k))]]) if len(have) else np.nan

    rows = []
    for k in range(1, len(lv) - 1):
        s, d = st[k], delta_at(k)
        r = dict(k=k, lam=lv[k], n_up=s['n_up'], n_dn=s['n_dn'], skip_up=s['skip_up'], skip_dn=s['skip_dn'],
                 skip2_up=s['skip2_up'], skip2_dn=s['skip2_dn'], delta=s['delta'], unverified=not np.isfinite(s['delta']),
                 gap_up=(lv[k + 1] - lv[k]) / d if d else np.nan, gap_dn=(lv[k] - lv[k - 1]) / d if d else np.nan)
        for key, n, x in (('skip_up', s['n_up'], lim['skip']), ('skip_dn', s['n_dn'], lim['skip']),
                          ('skip2_up', s['n_up'], lim['skip2']), ('skip2_dn', s['n_dn'], lim['skip2'])):
            if n >= 100 and s[key] > x:
                found.append((key, k, s[key]))
        # gaps below c_min fail; c_min..c (the dp's adaptive gaps) are reported as gap_low
        skip_ok = bool(wmin) and s['n_up'] >= int(wmin) and np.isfinite(s['skip_up']) and s['skip_up'] <= wskip
        for name, g, here in (('gap_b' if k == len(lv) - 2 else 'gap', r['gap_up'],
                               not (gap_waived and s['n_up'] >= 100) and not skip_ok),
                              ('gap_a', r['gap_dn'] if k == 1 else np.nan, True)):  # lambda_A -> lambda_1 too
            if here and g < lim['c_min']:
                found.append((name, k, g))
            elif here and g < lim['c']:
                found.append(('gap_low', k, g))
        if k == 1:                                                  # distance of the first frames past A, RMS steps
            x = s['first_frames_s'] - lv[0]
            r['dist_a'] = float(np.quantile(x, 0.05) / sigma_s) if len(x) else np.nan
            if r['dist_a'] < lim['n_a']:
                found.append(('dist_a', k, r['dist_a']))
        if k == len(lv) - 2:                                        # the same below B
            a, b, sb, _ = steps
            dn = (a >= lv[k]) & (b < lv[k])
            r['dist_b'] = float(np.quantile(lv[-1] - sb[dn], 0.05) / sigma_s) if dn.any() else np.nan
            if r['dist_b'] < lim['n_a']:
                found.append(('dist_b', k, r['dist_b']))
        rows.append(r)
    ens = []
    for e, L, M, R in ensembles_of(lv, mode):
        ws = dict(window_stats(paths, L, M, R), e=e, L=L, M=M, R=R)
        if ws['n_excursions'] >= 20:
            # [interfaces] empty_region_first = false: no empty-region check for [0+] (the window next to A; G5: the
            # dry pocket's exit is steep, so a first window with p >= 0.1 is narrow and many excursions have no
            # frame inside it; infretis only rejects those moves, NSG)
            if ws['p_empty'] > lim['empty'] and (e != 1 or cfg.get('empty_region_first', True)):
                found.append(('empty_region', e, ws['p_empty']))
            if e >= 2 and ws['q05_frames'] < lim['n_sh']:           # [0+]: one-frame A -> A excursions are fine
                found.append(('region_frames', e, ws['q05_frames']))
        ens.append(ws)
    ts = turn_stats(paths, lv)
    if ts['n_turns'] >= 20 and ts['single_step'] > eps:
        found.append(('single_step_turns', -1, ts['single_step']))
    band = bandwidth(paths, lv)
    if band > lim['band']:
        found.append(('bandwidth', -1, band))
    hard = hard_checks(cfg)
    fails = [f for f in found if f[0] in hard]
    return dict(interfaces=lv, rows=rows, ensembles=ens, turns=ts, bandwidth=band, sigma_s=sigma_s, fails=fails,
                notes=[f for f in found if f[0] not in hard], ok=not fails, n_paths=len(paths),
                unverified=[r['k'] for r in rows if r['unverified']])


# ---------------------------------------------------------------------------------------------------
# plan
# ---------------------------------------------------------------------------------------------------
def plan_natural(model, view, cfg, log=None):
    """Interior levels equally spaced in the natural coordinate u(h) of the model on the view's increments,
    with the ratio cap and the path-length budget. Returns dict(h, lam, n_requested, predicted, ...)."""
    n = int(cfg.get('n_interfaces', 10))
    n_max = int(cfg.get('n_max', 40))
    R = float(cfg.get('max_ratio', 10.0))
    budget = float(cfg.get('length_budget', np.inf))
    inc = natural.Increments(view, model)
    hk, uk, dk = inc.natural_table()
    hh = np.linspace(0, 1, 20001) ** 3
    uu = np.interp(hh, hk, uk)

    def levels(n_req):
        u = np.linspace(0, 1, n_req + 2)[1:-1]
        h = np.interp(u, uu, hh)
        h = _cap_ratio(h, R)
        return h
    pred_longest, med = None, []
    if cfg.get('no_growth'):                      # fallback plan only: n levels, no length prediction / budget growth
        h = levels(n)
        lam = model.scale(np.asarray(h, float))
        return dict(h=list(map(float, h)), lam=[model.lambda_a] + [float(v) for v in lam] + [model.lambda_b],
                    n_requested=n, predicted_median=[], predicted_longest=None, budget=budget)
    while True:
        h = levels(n)
        pred = natural.predict_lengths(inc, np.r_[0.0, h, 1.0], n_walk=1000)
        med = [float(np.median(pred[k])) for k in sorted(pred) if np.isfinite(np.median(pred[k]))]
        pred_longest = max(med) if med else np.nan
        if not np.isfinite(pred_longest) or 1.3 * pred_longest <= budget or n >= n_max:
            break
        n += 2
    lam = model.scale(np.asarray(h, float))
    out = dict(h=list(map(float, h)), lam=[model.lambda_a] + [float(v) for v in lam] + [model.lambda_b],
               n_requested=n, predicted_median=med, predicted_longest=pred_longest, budget=budget)
    if log:
        common.say(f'plan: {len(h)} interior levels (natural coordinate, ratio <= {R:g}); predicted longest median '
                   f'{pred_longest:.0f} frames (budget {budget:g}); levels q = {np.round(h, 4).tolist()}', log=log)
    return out


def seed_reference_levels(pool, model, interfaces, passes, state_cv, lambda_a, min_cross=20, max_paths=5000):
    """Committor levels of a seed interface set (infinit's, in the recorded lambda of the given pool passes) under
    a new model: for each interface lambda_i, the weighted mean of the model's committor m over the first
    crossings of lambda_i by the A-started excursions of the stored paths. That mean is P(B | crossed lambda_i)
    (P_cross(lambda_B) = P_cross(lambda_i) <m>_first crossings), so the new lambda's isosurface at it has the
    seed interface's place in crossing probability. Levels with fewer than `min_cross` crossings are dropped.
    Returns dict(levels (seed lambda), h, n_cross)."""
    inner = np.asarray([float(v) for v in interfaces[1:-1]])
    frames, owner, weight = [], [], []
    n_paths = 0
    for k in sorted(passes, reverse=True):
        z, _ = pool.load(k)
        starts = np.r_[0, np.cumsum(z['raw_n'])[:-1]]
        W = z['raw_W']
        for i in range(len(z['raw_n'])):
            w = float(W[i].max()) if W.shape[1] else 1.0
            if w <= 0 or z['raw_n'][i] < 2:
                continue
            cv = z['raw_cv'][starts[i]:starts[i] + z['raw_n'][i]].astype(float)
            lam, s = cv[:, 0], cv[:, 1 + state_cv]
            in_a = np.flatnonzero(s <= lambda_a)
            if not len(in_a):
                continue
            # excursions: the frames after an A frame up to the next A frame
            for a, b in zip(in_a, np.r_[in_a[1:], len(s)]):
                if b - a < 2:
                    continue
                run = np.maximum.accumulate(lam[a + 1:b])
                j = np.searchsorted(run, inner, side='left')       # first frame with lam >= lambda_i
                hit = j < len(run)
                for li in np.flatnonzero(hit):
                    frames.append(cv[a + 1 + j[li], 1:])
                    owner.append(li)
                    weight.append(w)
            n_paths += 1
            if n_paths >= max_paths:
                break
        if n_paths >= max_paths:
            break
    if not frames:
        return dict(levels=inner.tolist(), h=[], n_cross=[0] * len(inner))
    m = np.clip(model.q(np.asarray(frames)), 0.0, 1.0)
    owner, weight = np.asarray(owner), np.asarray(weight)
    h, n_cross, kept = [], [], []
    for li in range(len(inner)):
        sel = owner == li
        n_cross.append(int(sel.sum()))
        if sel.sum() >= min_cross:
            h.append(float(np.average(m[sel], weights=weight[sel])))
            kept.append(float(inner[li]))
    return dict(levels=kept, h=h, n_cross=n_cross)


def reference_set(model, h, interfaces_ab, min_rel_step=1e-3):
    """[lambda_A] + the model's isosurfaces at the levels h (strictly increasing, inside the states) + [lambda_B]."""
    la, lb = float(interfaces_ab[0]), float(interfaces_ab[-1])
    h = np.clip(np.asarray(h, float), 1e-9, 1 - 1e-9)
    lam = np.asarray(model.scale(h), float) if len(h) else np.zeros(0)
    out = [la]
    for x in lam:
        if la < x < lb and x - out[-1] > min_rel_step * (lb - la):
            out.append(float(x))
    if lb - out[-1] <= min_rel_step * (lb - la) and len(out) > 1:
        out.pop()
    return out + [lb]


def _cap_ratio(h, R):
    h = [float(v) for v in h]
    changed = True
    while changed and len(h) < 200:
        changed = False
        for k in range(len(h) - 1):
            a, b = h[k], h[k + 1]
            if b <= 0.5 and b / a > R:
                h.insert(k + 1, float(np.sqrt(a * b))); changed = True; break
            if a >= 0.5 and (1 - a) / (1 - b) > R:
                h.insert(k + 1, float(1 - np.sqrt((1 - a) * (1 - b)))); changed = True; break
            if a < 0.5 < b and (b / a > R or (1 - a) / (1 - b) > R):        # a pair that straddles q = 0.5
                h.insert(k + 1, 0.5); changed = True; break
    return np.array(h)


# ---------------------------------------------------------------------------------------------------
# the gate
# ---------------------------------------------------------------------------------------------------
def place(model, paths, plan_lam, cfg, mode, log=None, max_rounds=50):
    """Thin the planned interface set until every check passes on `paths`. Greedy forward pass (skip, gap,
    distance) as in the spacing note, then the ensemble and turn checks with one interface removed per round
    (the upper interface of the failing window). Then, if `model` is given and cfg `refill` (default true), `refill`
    re-inserts interfaces into pairs more than max_ratio apart that the thinning left behind, under the same limits. Returns dict(interfaces, check, removed, rounds, refilled)."""
    # placement uses stricter limits than the gate (`check`), so that an interface set that passes on the stored
    # paths does not fail on the next pass's own paths, which sample the new interfaces better (hysteresis)
    margin = float(cfg.get('place_margin', 1.25))
    lim = _place_limits(cfg, margin)
    cfg = dict(cfg, eps=float(cfg.get('eps', 0.01)) / margin,
               n_a=float(cfg.get('n_a', 3)) * margin, n_sh=float(cfg.get('n_sh', 3)) * margin, max_empty=float(cfg.get('max_empty', cfg.get('eps', 0.01))) / margin)
    cfg.update(lim)
    eps, c, n_a = cfg['skip_eps'], cfg['c'], cfg['n_a']
    gap_waived = bool(cfg.get('gap_if_unmeasured', True))
    la, lb = float(plan_lam[0]), float(plan_lam[-1])
    inner = [float(v) for v in plan_lam[1:-1]]
    steps = _steps(paths)
    sigma_s = rms_step_s(paths)
    removed = []
    # forward pass
    placed = [la]
    for lv in inner:
        st_prev = crossing_stats(steps, placed[-1], nxt_up=lv)
        st = crossing_stats(steps, lv, nxt_dn=placed[-1])
        reasons = []
        if st_prev['n_up'] >= 100 and placed[-1] > la and np.isfinite(st_prev['skip_up']) and st_prev['skip_up'] > eps:
            reasons.append(f'skip_up {st_prev["skip_up"]:.3f}')
        if st['n_dn'] >= 100 and np.isfinite(st['skip_dn']) and st['skip_dn'] > eps:
            reasons.append(f'skip_dn {st["skip_dn"]:.3f}')
        delta = st_prev['delta'] if placed[-1] > la else st['delta']
        measured = gap_waived and placed[-1] > la and st_prev['n_up'] >= 100
        if np.isfinite(delta) and lv - placed[-1] < c * delta and not measured:
            reasons.append(f'gap {(lv - placed[-1]) / delta:.2f}')
        if len(placed) == 1:
            d = st['first_frames_s'] - la
            if len(d) >= 20 and np.quantile(d, 0.05) / sigma_s < n_a:
                reasons.append(f'dist_a {np.quantile(d, 0.05) / sigma_s:.1f}')
        if reasons:
            removed.append((lv, '; '.join(reasons)))
        else:
            placed.append(lv)
    # the last interface against B
    while len(placed) > 1:
        st = crossing_stats(steps, placed[-1], nxt_up=lb)
        a, b, sb, w = steps
        dn = (a >= placed[-1]) & (b < placed[-1])
        d = lb - sb[dn]
        bad = (np.isfinite(st['delta']) and lb - placed[-1] < c * st['delta']
               and not (gap_waived and st['n_up'] >= 100)) or \
              (st['n_up'] >= 100 and np.isfinite(st['skip_up']) and st['skip_up'] > eps) or \
              (dn.sum() >= 20 and np.quantile(d, 0.05) / sigma_s < n_a)
        if not bad:
            break
        removed.append((placed[-1], 'last interface too close to B'))
        placed.pop()
    placed.append(lb)
    # ensemble and turn checks
    rounds = 0
    while rounds < max_rounds:
        rounds += 1
        res = check(paths, placed, cfg, mode)
        if res['ok'] or len(placed) <= 3:
            break
        kind, where, value = res['fails'][0]
        if kind in ('empty_region', 'region_frames'):
            k = min(where, len(placed) - 2)                     # the upper interface of the window (never lambda_B)
        elif kind in ('skip_up', 'skip2_up', 'gap'):
            k = min(where + 1, len(placed) - 2)
        elif kind in ('skip_dn', 'skip2_dn', 'dist_a', 'gap_a'):
            k = max(where, 1)
        elif kind in ('dist_b', 'gap_b'):
            k = len(placed) - 2
        else:                                                   # single-step turns: drop the closest pair's upper member
            gaps = np.diff(placed)
            k = int(np.argmin(gaps)) + 1 if len(gaps) > 2 else 1
            k = min(max(k, 1), len(placed) - 2)
        removed.append((placed[k], f'{kind} {value:.3g} (ensemble/interface {where})'))
        placed.pop(k)
    res = check(paths, placed, cfg, mode)
    if log:
        common.say(f'placement: {len(placed)} interfaces kept of {len(plan_lam)} planned; removed '
                   + (', '.join(f'{v:.4f} ({r})' for v, r in removed) if removed else 'none')
                   + ('' if res['ok'] else f'; still failing: {res["fails"]}'), log=log)
    refilled = []
    if model is not None and res['ok'] and cfg.get('refill', True):
        # the same (margined) limits as the thinning: with the bare gate, refill re-added what thinning had just
        # removed (Z: 0.8455 'too close to B' in every round) and its interfaces failed the next run's re-check
        placed, refilled = refill(model, paths, placed, cfg, mode, R=float(cfg.get('max_ratio', 10.0)),
                                  n_cand=int(cfg.get('refill_candidates', 40)), steps=steps)
        if refilled:
            res = check(paths, placed, cfg, mode)
            if log:
                common.say('placement refill (placement limits): added '
                           + ', '.join(f'{r["lam"]:.4f} (q {r["q"]:.3g}; ratio {r["ratio_before"]:.0f} -> '
                                       f'{r["ratio_after"]:.1f})' for r in refilled), log=log)
    return dict(interfaces=placed, check=res, removed=removed, rounds=rounds, refilled=refilled)


# ---------------------------------------------------------------------------------------------------
# measured committor levels ([interfaces] levels = "measured")
# ---------------------------------------------------------------------------------------------------
def _lg(q):
    q = np.clip(np.asarray(q, float), 1e-12, 1 - 1e-12)
    return np.log(q / (1 - q))


def _sg(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, float)))


def measured_levels(run_dir, model, burn_in=0.1, max_paths=4000, min_cross=20, include_a=False, q_max=None):
    """Committor levels of a finished run's interfaces, measured, and the model's levels of the same surfaces.

    Measured: inftools iSTAR (`rates.staple_rate`) gives P_A(lambda_k), the probability that a path that left A
    reaches interface k. For interfaces that are isocommittor surfaces, the committor is a martingale along the
    dynamics, so P_A(lambda_k) = q_1st / q_k with q_1st the mean committor of the first frames past lambda_A, and
    q_k = P_A(lambda_B) / P_A(lambda_k) (gambler's ruin, exact for any q_k). This needs no model.

    Model: the run's interfaces are surfaces of the lambda the run used, which need not be `model`'s lambda (the
    loop refits lambda every pass). The model's level of surface k is the median of logit `model.q` over the frames
    just past an up-crossing of lambda_k in the run's own paths (the recorded lambda, column 0 of the order), of
    model.h_of_lambda(model(cv)): the level a placement with `model` assigns to those frames.

    Returns dict(run, interfaces, pcross, q_meas, h_model, n_cross) for the interior interfaces with at least
    `min_cross` up-crossings and a positive P_A. With `include_a` also lambda_A itself (P_A = 1, so q_meas =
    P_A(lambda_B), the mean committor of the first frames past lambda_A): anchors the levels between lambda_A and the
    first interface, which are otherwise extrapolated (loop_z_dp: first pair p 0.17 from the model's levels against
    0.022 measured, 2026-11-25).

    `q_max` ([interfaces] levels_q_max): a measured level at or above it is replaced by the model's level of that
    surface (listed in `model_levels`). A flat P_A above an interface (iSTAR local p = 1 on a few paths) gives q_meas
    = 1 - 1e-16, which is no measurement of the committor; G5 pass 1: q_meas 1 at lambda 1.645 and 1.746 from 29 and 53
    paths (model 0.22, 0.35), so every pair above 1.3 had p ~ 0 and no set was feasible."""
    from loop.backends import infretis_backend as be
    lv, P, data_file, toml_file = _run_pcross(run_dir, burn_in)
    raw = be.raw_paths(run_dir, data_file=data_file, toml_file=toml_file, max_paths=max_paths)
    a_l, b_cv = [], []
    names = list(getattr(model, 'cv_names', ()))
    for o in raw['ops']:
        o = np.asarray(o)
        if names:       # an infinit run whose order parameter is the CV source itself (G5, trypsin): [cv_0 = state, ...] and
            o = ase_systems.to_loop_layout(o, names)      # no derived CVs; the loop's layout is [lambda, cv_0, ...]
        a_l.append(o[:-1, 0]); b_cv.append(o[1:])
    lam0 = np.concatenate(a_l)
    nxt = np.concatenate(b_cv)
    out = dict(run=run_dir, interfaces=[], pcross=[], q_meas=[], h_model=[], n_cross=[], scale='P_B')
    rows = []
    for k in range(0 if include_a else 1, len(lv) - 1):
        up = (lam0 < lv[k]) & (nxt[:, 0] >= lv[k])
        if up.sum() < min_cross or not P[k] > 0:
            continue
        hm = float(_sg(np.median(_lg(model.h_of_lambda(model(nxt[up, 1:]))))))   # the level placement sees
        rows.append((lv[k], float(P[k]), hm, int(up.sum())))
    if P[-1] > 0:                      # q_k = P_B / P_k (gambler's ruin)
        q_of = lambda Pk: P[-1] / Pk
    else:
        # the run never reached B (Z: P_B ~ 1e-6, 2000 cycles): the ratios q_k / q_j = P_j / P_k still hold, which is
        # all the pair p uses below q = 1/2; the scale is the model's level at the highest such interface. Without
        # this the levels fell back to the model's and the first pair was planned 10x too high (loop_z_dp_w pass 3:
        # 0.32 planned, 0.031 measured)
        low = [r for r in rows if r[2] < 0.5]
        if not low:
            out['pcross_global'] = 0.0
            return out
        ref = low[-1]
        C = ref[2] * ref[1]
        q_of = lambda Pk: C / Pk
        out['scale'] = f'ratio (no B reached; scale: model q {ref[2]:.3g} at {ref[0]:.4f})'
        rows = low
    out['model_levels'] = []
    for lam_k, Pk, hm, n in rows:
        qm = q_of(Pk)
        if q_max is not None and qm >= q_max and 0 < hm < 1:
            out['model_levels'].append(round(float(lam_k), 4))
            qm = hm
        if not 0 < qm < 1:
            continue                                                 # q_meas 0 or 1: no finite logit to map to
        out['interfaces'].append(lam_k); out['pcross'].append(Pk)
        out['q_meas'].append(float(qm)); out['h_model'].append(hm); out['n_cross'].append(n)
    out['pcross_global'] = float(P[-1]) if P[-1] > 0 else float(q_of(1.0))   # q at lambda_A (P = 1)
    return out


def refine_frames(paths, factor, kind='brownian', seed=0, n_bins=50):
    """The stored paths with `factor` - 1 frames inserted between neighbours: what a run with frames `factor` times
    denser would store, for placing its interfaces (gap rule, skips, shooting regions) on a run saved at the coarse
    spacing. kind 'brownian': a Brownian bridge between the stored frames, with the frame variance of lambda (and of s)
    binned in lambda (overdamped dynamics: the step shrinks by sqrt(factor)); 'linear': straight lines (ballistic
    at the frame scale). s gets the same normals scaled by its own variance (fully correlated with lambda)."""
    f = int(factor)
    if f <= 1:
        return paths
    rng = np.random.default_rng(seed)
    lam0 = np.concatenate([lam[:-1] for lam, _, _ in paths])
    w = np.concatenate([np.full(len(lam) - 1, wt) for lam, _, wt in paths])
    edges = np.quantile(lam0, np.linspace(0, 1, n_bins + 1))
    kb = np.clip(np.searchsorted(edges, lam0, side='right') - 1, 0, n_bins - 1)

    def binned_var(col):                    # weighted mean squared frame step of lambda (0) or s (1), per lambda bin
        d2 = np.concatenate([np.diff(p[col]) ** 2 for p in paths])
        return np.bincount(kb, d2 * w, n_bins) / np.maximum(np.bincount(kb, w, n_bins), 1e-300)
    var_l, var_s = binned_var(0), binned_var(1)
    frac = np.arange(f) / f                                               # positions within a step, 0 = the stored frame
    out = []
    for lam, s, wt in paths:
        n = len(lam) - 1
        z = np.zeros((n, f))
        if kind == 'brownian' and f > 1:
            e = rng.standard_normal((n, f)) / np.sqrt(f)
            W = np.cumsum(e, axis=1)
            z = np.c_[np.zeros(n), W[:, :-1]] - frac[None, :] * W[:, -1:]   # bridge: 0 at both stored frames
        k = np.clip(np.searchsorted(edges, lam[:-1], side='right') - 1, 0, n_bins - 1)

        def fill(x, var):
            y = x[:-1, None] + np.diff(x)[:, None] * frac[None, :] + np.sqrt(var[k])[:, None] * z
            return np.r_[y.ravel(), x[-1]]
        lam_f = fill(lam, var_l)
        s_f = lam_f if s is lam else fill(s, var_s)
        out.append((lam_f, s_f, wt))
    return out


class CurveLevels:
    """Committor levels of a seed lambda from a run's crossing probability: q(lambda) = P_A(lambda_B) / P_A(lambda)
    (`measured_levels`' gambler's ruin, applied to the whole curve), log-linear in P_A between the given points. The
    forward p of a pair is then exactly the measured ratio P_A(lambda_j) / P_A(lambda_i); the backward p assumes the
    seed lambda's surfaces are isocommittors. What placement needs: h_of_lambda, scale, lambda_a, lambda_b, and the
    measured first-frame level h_state_a = P_A(lambda_B) (E[q] of the first frames past lambda_A)."""

    def __init__(self, lam, pcross, lambda_a, lambda_b):
        lam, P = np.asarray(lam, float), np.asarray(pcross, float)
        ok = np.isfinite(P) & (P > 0)
        lam, P = lam[ok], P[ok]
        if lam.size and lam.max() > lambda_b and not np.isclose(lam, lambda_b).any():   # a curve past lambda_B
            o = np.argsort(lam)
            lam, P = np.r_[lam, lambda_b], np.r_[P, np.exp(np.interp(lambda_b, lam[o], np.log(P[o])))]
        ok = (lam >= lambda_a) & (lam <= lambda_b + 1e-12)
        o = np.argsort(lam[ok])
        lam, P = lam[ok][o], np.minimum.accumulate(P[ok][o])             # P_A non-increasing in lambda
        if len(lam) < 2 or lam[-1] < lambda_b - 1e-12:
            raise ValueError('the crossing probability does not reach lambda_B (P_B = 0): no committor scale')
        self.lambda_a, self.lambda_b = float(lambda_a), float(lambda_b)
        self.lam, self.logq = lam, np.log(P[-1]) - np.log(P)              # log q, non-decreasing in lambda
        self.h_state_a = float(P[-1] / P[0])

    def h_of_lambda(self, lam):
        lam = np.asarray(lam, float)
        h = np.exp(np.interp(lam, self.lam, self.logq))
        return np.where(lam <= self.lambda_a, 0.0, np.where(lam >= self.lambda_b, 1.0, h))

    def scale(self, h):
        """lambda of level h (the first lambda at that level where the curve is flat)."""
        y = self.logq + 1e-12 * np.arange(len(self.logq))                 # strictly increasing for the inverse
        return np.interp(np.log(np.clip(np.asarray(h, float), 1e-300, 1.0)), y, self.lam)

    def __call__(self, cv):                                               # the order parameter is lambda itself
        return np.asarray(cv, float)[:, 0]


def _run_pcross(run_dir, burn_in):
    """(interfaces, P_A at each, data file, toml file) of a finished run: the iSTAR estimate of a staple run
    (rates.staple_rate), or for infinit's pass 0 (RETIS iterations, pass0.json) the WHAM curve infinit writes
    (last_infretis_pcross.txt, P(reach lambda) on a lambda grid) at the interfaces of its last iteration, whose
    data file holds the paths (the run directory's own infretis_data.txt is empty there)."""
    p0 = os.path.join(run_dir, 'pass0.json')
    if os.path.isfile(p0):
        with open(p0) as f:
            if json.load(f).get('staple'):                   # an imported staple run (controller.import_staple_pass0)
                p0 = None
    if p0 is None or not os.path.isfile(p0):
        from loop import rates
        r = rates.staple_rate(run_dir, burn_in=burn_in)
        return [float(v) for v in r['interfaces']], np.asarray(r['pcross'], float), None, None
    with open(p0) as f:
        it = json.load(f)['iterations'][-1]
    lv = [float(v) for v in it['interfaces']]
    grid, pc = np.loadtxt(os.path.join(run_dir, 'last_infretis_pcross.txt'), ndmin=2).T
    # P(reach lambda) = the curve at the first grid point at or above lambda (reaching it implies reaching lambda)
    i = np.minimum(np.searchsorted(grid, lv, side='left'), len(grid) - 1)
    P = np.where(np.asarray(lv) <= grid[0], 1.0, pc[i])
    return lv, P, os.path.join(run_dir, os.path.basename(it['data_file'])), os.path.join(run_dir, it['toml'])


class LevelMap:
    """The model with its committor levels re-mapped to measured ones (`measured_levels`): logit q_meas against
    logit h_model, piecewise linear through the measured points (both made non-decreasing), and outside them the
    model's logit shifted by the offset of the nearest point. The surfaces (lambda) are the model's; only the
    level a placement assigns to each surface changes. Provides what placement uses: h_of_lambda, scale,
    lambda_a, lambda_b (anything else is the model's)."""

    def __init__(self, model, meas):
        self.model, self.meas = model, meas
        # with the lambda_A anchor (measured_levels include_a): its q_meas = P_B is E[q(first frame past A)], the
        # state level the end pair needs (state_levels), measured instead of averaged over mapped model levels
        if meas['interfaces'] and abs(meas['interfaces'][0] - float(model.lambda_a)) < 1e-12:
            self.h_state_a = float(meas['q_meas'][0])
        x, y = _lg(meas['h_model']), _lg(meas['q_meas'])
        o = np.argsort(x)
        x, y = x[o], np.maximum.accumulate(y[o])
        keep = np.r_[True, np.diff(x) > 1e-9]
        self.x, self.y = x[keep], y[keep]

    def __getattr__(self, name):
        return getattr(self.model, name)

    def __call__(self, cv):
        return self.model(cv)

    def _fwd(self, z):
        z = np.asarray(z, float)
        if len(self.x) == 1:
            return z + (self.y[0] - self.x[0])
        out = np.interp(z, self.x, self.y)
        out = np.where(z < self.x[0], z + (self.y[0] - self.x[0]), out)
        return np.where(z > self.x[-1], z + (self.y[-1] - self.x[-1]), out)

    def _inv(self, w):
        w = np.asarray(w, float)
        if len(self.x) == 1:
            return w - (self.y[0] - self.x[0])
        y = self.y + 1e-9 * np.arange(len(self.y))               # strictly increasing for the inverse
        out = np.interp(w, y, self.x)
        out = np.where(w < y[0], w - (self.y[0] - self.x[0]), out)
        return np.where(w > y[-1], w - (self.y[-1] - self.x[-1]), out)

    def h_of_lambda(self, lam):
        h = np.asarray(self.model.h_of_lambda(lam), float)
        return np.where((h <= 0) | (h >= 1), h, _sg(self._fwd(_lg(h))))

    def scale(self, h):
        return self.model.scale(_sg(self._inv(_lg(h))))

    def table(self):
        m = self.meas
        return [dict(lam=l_, h_model=float(hm), q_meas=float(qm), n_cross=n_) for l_, hm, qm, n_ in
                zip(m['interfaces'], m['h_model'], m['q_meas'], m['n_cross'])]


def level_model(model, run_dir, cfg, log=None):
    """`model`, or with [interfaces] levels = "measured" its LevelMap from the finished run in `run_dir`. Falls back
    to `model` (logged) when the run cannot be analysed or has fewer than 2 usable interfaces."""
    if cfg.get('levels', 'model') != 'measured' or not run_dir:
        return model
    try:
        meas = measured_levels(run_dir, model, burn_in=float(cfg.get('levels_burn_in', 0.1)),
                               include_a=bool(cfg.get('levels_include_a', True)),   # anchors lambda_A: first pair
                               q_max=cfg.get('levels_q_max'))
        if not meas.get('pcross_global', 0) > 0:
            raise ValueError('the run did not reach B (P_cross 0) and has no interface below q = 1/2 to scale on')
        if len(meas['interfaces']) < 2:
            raise ValueError(f'{len(meas["interfaces"])} usable interfaces')
        lm = LevelMap(model, meas)
        if log:
            common.say(f'levels (measured, {os.path.relpath(run_dir, os.path.dirname(os.path.dirname(run_dir)))}'
                       + ('' if meas.get('scale', 'P_B') == 'P_B' else f'; {meas["scale"]}') + '): '
                       + ', '.join(f'{r["lam"]:.4f}: model q {r["h_model"]:.3g} -> measured {r["q_meas"]:.3g}'
                                   for r in lm.table())
                       + (f'; model levels at {meas["model_levels"]} (measured q >= {cfg.get("levels_q_max")})'
                          if meas.get('model_levels') else ''), log=log)
        return lm
    except Exception as e:                                       # noqa: BLE001
        if log:
            common.say(f'levels: measured levels from {run_dir} failed ({type(e).__name__}: {e}); model levels', log=log)
        return model


# ---------------------------------------------------------------------------------------------------
# refill
# ---------------------------------------------------------------------------------------------------
def q_ratio(qa, qb):
    """The crossing-probability ratio of a pair of committor levels qa < qb, as in `_cap_ratio`: qb / qa below
    q = 1/2, (1 - qa) / (1 - qb) above it, the larger of the two for a pair that straddles 1/2."""
    qa, qb = max(float(qa), 1e-12), min(float(qb), 1 - 1e-12)
    lo, hi = qb / qa, (1 - qa) / (1 - qb)
    if qb <= 0.5:
        return lo
    if qa >= 0.5:
        return hi
    return max(lo, hi)


def _local_check(paths, steps, lv, k, gate, mode):
    """The gate restricted to what inserting interface k changes: skip/gap of k - 1, k, k + 1 and the
    shooting-region tests of the ensembles whose middle interface is one of them (turns: see `refill`). Only the
    checks in `hard_checks(gate)` refuse (for the dp: gap, empty regions; skips and the distances to the states are
    reported only, as in `check`: loop_z_dp_w pass 3 refused the split of a 3900-frame window for skip_up 1.5% at
    0.8107 although skips no longer fail a set)."""
    hard = hard_checks(gate)
    eps, c, n_sh = gate['eps'], gate['c'], gate['n_sh']
    max_empty = float(gate.get('max_empty', eps))
    skip_eps, skip2_eps = float(gate.get('skip_eps', eps)), float(gate.get('skip2_eps', eps))
    gap_waived = bool(gate.get('gap_if_unmeasured', True))
    for j in (k - 1, k, k + 1):
        if j <= 0 or j >= len(lv) - 1:
            continue
        st = crossing_stats(steps, lv[j], nxt_up=lv[j + 1], nxt_dn=lv[j - 1],
                            nxt2_up=lv[j + 2] if j + 2 < len(lv) else None, nxt2_dn=lv[j - 2] if j >= 2 else None)
        if 'skip_up' in hard and st['n_up'] >= 100 and np.isfinite(st['skip_up']) and st['skip_up'] > skip_eps:
            return False, f'skip_up at {lv[j]:.4f}'
        if 'skip_dn' in hard and st['n_dn'] >= 100 and np.isfinite(st['skip_dn']) and st['skip_dn'] > skip_eps:
            return False, f'skip_dn at {lv[j]:.4f}'
        if 'skip2_up' in hard and st['n_up'] >= 100 and np.isfinite(st['skip2_up']) and st['skip2_up'] > skip2_eps:
            return False, f'skip2_up at {lv[j]:.4f}'
        if 'skip2_dn' in hard and st['n_dn'] >= 100 and np.isfinite(st['skip2_dn']) and st['skip2_dn'] > skip2_eps:
            return False, f'skip2_dn at {lv[j]:.4f}'
        wmin, wskip = gate.get('gap_waive_min_cross'), float(gate.get('gap_waive_skip', skip_eps))
        up_ok = bool(wmin) and st['n_up'] >= int(wmin) and np.isfinite(st['skip_up']) and st['skip_up'] <= wskip
        dn_ok = bool(wmin) and st['n_dn'] >= int(wmin) and np.isfinite(st['skip_dn']) and st['skip_dn'] <= wskip
        gap_bad = ((lv[j + 1] - lv[j] < c * st['delta'] and not (gap_waived and st['n_up'] >= 100) and not up_ok)
                   or (lv[j] - lv[j - 1] < c * st['delta'] and not (gap_waived and st['n_dn'] >= 100) and not dn_ok))
        if np.isfinite(st['delta']) and gap_bad:
            return False, f'gap at {lv[j]:.4f}'
        if not np.isfinite(st['delta']):
            return False, f'no crossings of {lv[j]:.4f}'           # refill only where the paths verify the level
        if gate.get('end_dist') and ('dist_a' in hard or 'dist_b' in hard) and (j == 1 or j == len(lv) - 2):
            n_a, sig = gate.get('n_a', 3), gate.get('sigma_s') or rms_step_s(paths)
            if j == 1 and len(st['first_frames_s']) and np.quantile(st['first_frames_s'] - lv[0], 0.05) / sig < n_a:
                return False, f'dist_a at {lv[j]:.4f}'
            if j == len(lv) - 2:
                a_, b_, sb_, w_ = steps
                dn_ = (a_ >= lv[j]) & (b_ < lv[j])
                if dn_.any() and np.quantile(lv[-1] - sb_[dn_], 0.05) / sig < n_a:
                    return False, f'dist_b at {lv[j]:.4f}'
    mids = {lv[j] for j in (k - 1, k, k + 1) if 0 < j < len(lv) - 1}
    for e, L, M, R in ensembles_of(lv, mode):
        if M not in mids:
            continue
        ws = window_stats(paths, L, M, R)
        if ws['n_excursions'] >= 20 and (ws['p_empty'] > max_empty or (e >= 2 and ws['q05_frames'] < n_sh)):
            return False, f'region of ensemble {e}'
    return True, ''


def state_levels(model, steps, la, lb):
    """Effective committor levels of the states for the end pairs: h_A = the weighted mean of h at the first frames
    past lambda_A (up-crossings), 1 - h_B the same of 1 - h at the first frames below lambda_B (down-crossings).
    With committor-level interfaces, P(reach lambda_1 before A | crossed lambda_A) = E[q(first frame)] / q(lambda_1)
    (optional stopping), so q_ratio(h_A, h_1) is the end pair's crossing-probability ratio; h(lambda_A) itself is 0.
    Without crossings of a state its level is 0 (A) or 1 (B): unknown, and `_pair_p` uses the forward measure.

    Caveat: the export's ramps near the states hold h above the committor there (Z, frozen lambda: first frames past
    A have model h 3.3e-5 vs exact 1.8e-6; first frames below B 0.990 vs 0.998), so the end pairs' ratios are
    underestimated (Z: 11 and 13 vs about 100 and 64 from the exact committor and the production run) and refill
    adds fewer interfaces there than the cap would ask for, never more."""
    a, b, _, w = steps
    up = (a < la) & (b >= la)
    dn = (a > lb) & (b <= lb)
    # no crossing: 0 (A) / 1 (B), i.e. unknown (`_pair_p`); a measured level is kept however small (before
    # 2026-11-30 it was clipped to 1e-9 and anything below 1e-8 counted as unknown: a run that measured P_B 6e-9 made
    # the first pair's p 1 - h_1)
    h_a = float(np.clip(np.average(np.clip(model.h_of_lambda(b[up]), 0, 1), weights=w[up]), 1e-300, 0.5)) if up.any() else 0.0
    h_b = float(np.clip(np.average(np.clip(model.h_of_lambda(b[dn]), 0, 1), weights=w[dn]), 0.5, 1 - 1e-15)) if dn.any() else 1.0
    # a LevelMap anchored at lambda_A measured h_A itself (P_B = E[q(first frame)]); the mean of the mapped levels
    # overshoots it (the map is anchored on the median, the first-frame levels are skewed: loop_wq2 planned the
    # first pair at 0.11-0.28, the runs measured 0.02-0.08)
    h_meas = getattr(model, 'h_state_a', None)
    if h_meas is not None and up.any() and abs(la - float(model.lambda_a)) < 1e-12:
        h_a = float(np.clip(h_meas, 1e-300, 0.5))
    return h_a, h_b


def _pair_p(h_i, h_j, first, last, h_a_known, h_b_known):
    """Local crossing probability of a pair of committor levels (1 / q_ratio), the end pairs as in `worst_ratio`."""
    if first and not h_a_known:
        return max(1.0 - h_j, 1e-12)
    if last and not h_b_known:
        return max(h_i, 1e-12)
    return 1.0 / q_ratio(h_i, h_j)


def _ban_measured(banned, pair_ban, lam, local, cfg):
    """Ban in `banned` / `pair_ban` the windows the last run measured below p_floor (see place_dp). Returns a
    description of the windows banned."""
    floor, min_n = float(cfg.get('p_floor', 0.05)), int(cfg.get('p_floor_min_paths', 20))
    lv, done = np.asarray(local['interfaces'], float), []
    if floor <= 0:
        return done
    for m, (f, b, nf, nbk) in enumerate(zip(local['fw'], local['bw'], local['n_fw'], local['n_bw']), start=1):
        bad = [d for d, v, n in (('fw', f, nf), ('bw', b, nbk)) if n >= min_n and not v >= floor]
        if not bad:
            continue
        L, M, R = lv[m - 1], lv[m], lv[m + 1]
        wide = (lam[None, :] - lam[:, None]) >= 0.9 * (R - L)           # windows (i, j) at least ~as wide
        inside = (lam[:, None] < M) & (lam[None, :] > M)                # ... that contain M
        banned |= wide & inside
        done.append((round(float(M), 3), '/'.join(bad)))
    n0 = local.get('n0', 0)
    floor0 = float(cfg.get('p_floor_first', floor))
    if n0 >= min_n and not local['p0'] >= floor0:                       # [0+]: first interfaces no nearer A
        pair_ban[0, lam >= 0.95 * lv[1]] = True
        done.append(('[0+]', round(float(local['p0']), 3)))
    return done


def place_dp(model, paths, cfg, mode, n_grid=120, max_rounds=25, log=None, local=None):
    """Interfaces chosen at once by dynamic programming over a grid of committor levels.

    Objective: sum over neighbour pairs of ln(p / target_p)^2, p = 1 / q_ratio of the model's levels (the harder
    direction on each side of q = 1/2; end pairs from the effective state levels, `_pair_p`).
    Limits on the stored paths, `place_margin` stricter than `check`:
    - per pair: the gap rule (spacing >= c x delta, the lambda_A and lambda_B gaps included; with c_min < c, gaps
      down to c_min x delta are allowed at a cost, gap_weight x ln(c / gap)^2: where that buys a better p) and, if
      they are hard checks (`hard_checks`), the skip rates;
    - per window: empty shooting regions (NSG) and the other hard window checks; a failing window is banned and the
      program solved again;
    - bandwidth: while typical paths span more than max_band ensembles, target_p is lowered by 0.05 (not below
      min_target_p, default 0.2);
    - every pair p >= p_floor (default 0.05, as the re-check), at least two interior interfaces (one alone biases
      infretis' P: REPORT.md sec. 7.3.3);
    - measured windows: `local` = rates.local_probs of the last run. A window (L, M, R) of that run whose forward or
      backward p was measured below p_floor by at least p_floor_min_paths paths is banned, with every window at
      least as wide that contains M, so the dp splits it (the model's p overshoots there: loop_wq2 near B predicted
      0.08-0.15, measured 0.00-0.05); likewise [0+] with p0 below the floor bans first interfaces at or beyond the
      last run's. ban_measured = false switches it off.
    Returns None if no set is feasible."""
    margin = float(cfg.get('place_margin', 1.25))
    hard, lim = hard_checks(cfg), _place_limits(cfg, margin)
    eps = float(cfg.get('eps', 0.01))
    gate = dict(cfg, eps=eps / margin, n_a=float(cfg.get('n_a', 3)) * margin, n_sh=float(cfg.get('n_sh', 3)) * margin,
                max_empty=float(cfg.get('max_empty', eps)) / margin, **lim)
    waived = lim['gap_if_unmeasured'] and cfg.get('method', 'plan') != 'dp'   # dp: the gap rule everywhere
    steps = _steps(paths)
    a, b, _, w = steps
    la, lb = float(model.lambda_a), float(model.lambda_b)
    h_a, h_b = state_levels(model, steps, la, lb)
    known_a, known_b = h_a > 0, h_b < 1

    # grid: n_grid levels equally spaced in logit q between the state levels, mapped to lambda
    zg = np.linspace(_lg(max(h_a, 1e-12)), _lg(min(h_b, 1 - 1e-6)), n_grid + 2)[1:-1]
    lam_g = np.asarray(model.scale(_sg(zg)), float)
    keep = np.r_[True, np.diff(lam_g) > 1e-6 * (lb - la)] & (lam_g > la) & (lam_g < lb)
    lam, h = np.r_[la, lam_g[keep], lb], np.r_[h_a, _sg(zg)[keep], h_b]
    N = len(lam)

    # per node: crossings, step size delta (95% quantile) and skip rates to every other node
    n_up, delta = np.zeros(N, int), np.full(N, np.nan)
    n_dn = np.zeros(N, int)
    skip_up, skip_dn = np.zeros((N, N)), np.zeros((N, N))            # [i, j]: crossings of i (up) / j (down) landing past
    for i, L in enumerate(lam):
        up, dn = (a < L) & (b >= L), (a >= L) & (b < L)
        n_up[i], n_dn[i] = up.sum(), dn.sum()
        if (up | dn).any():
            delta[i] = np.quantile(np.abs(b - a)[up | dn], 0.95)
        if up.any():
            o = np.argsort(b[up]); cw = np.r_[0, np.cumsum(w[up][o])]
            skip_up[i] = 1 - cw[np.searchsorted(b[up][o], lam)] / cw[-1]
        if dn.any():
            o = np.argsort(b[dn]); cw = np.r_[0, np.cumsum(w[dn][o])]
            skip_dn[:, i] = cw[np.searchsorted(b[dn][o], lam)] / cw[-1]

    # pair feasibility (gap rule, skips) and p
    use_skip = 'skip_up' in hard or 'skip_dn' in hard
    p_floor = float(cfg.get('p_floor', 0.05))
    p_floor_first = float(cfg.get('p_floor_first', p_floor))
    # [interfaces] p_floor_last: the floor of the last pair (last interface, lambda_B) alone (default p_floor).
    # REPORT.md (staple_interface_optimum): with a learned lambda keep r <= ~4 (p >= ~0.25) on every pair; the dp's
    # end pairs were left at p 0.11-0.13 (OAH-G5 pass 2, 2026-12-10) because only the target cost pulled them up
    p_floor_last = float(cfg.get('p_floor_last', p_floor))
    # gap rule per pair, adaptive: >= c delta is free, c_min..c costs gap_weight x ln(c / gap)^2, < c_min is out.
    # gap_weight 1 (default; 3 before 2026-11-30): a gap at half of c costs 0.5 against ln(p / target)^2 = 1.4 at p 0.1,
    # so a narrower gap is taken where it lifts a pair's p. Replays: Z pass 7 unchanged (p already ~0.3); Z pass 4 and
    # loop_wq2 passes 3-5 get 1-3 more interfaces and a better first pair / pairs near B (REPORT.md: gaps below the
    # gate cost ~5x, a pair at p ~ 0.05 ~6x, so neither side is free).
    c_full = lim['c']
    c_low = c_full * float(cfg.get('c_min', cfg.get('c', 1.0))) / float(cfg.get('c', 1.0))
    w_gap = float(cfg.get('gap_weight', 1.0))
    feasible, p, gap, gap_pen = np.zeros((N, N), bool), np.ones((N, N)), np.full((N, N), np.inf), np.zeros((N, N))
    for i in range(N - 1):
        for j in range(i + 1, N):
            d = delta[j] if i == 0 else delta[i]                         # step size at the interior member
            if np.isfinite(d) and not (waived and i > 0 and n_up[i] >= 100):
                gap[i, j] = (lam[j] - lam[i]) / d
                if gap[i, j] < c_low:
                    continue
                gap_pen[i, j] = w_gap * np.log(c_full / gap[i, j]) ** 2 if gap[i, j] < c_full else 0.0
            if use_skip and ((0 < i and n_up[i] >= 100 and skip_up[i, j] > lim['skip_eps'])
                             or (j < N - 1 and n_dn[j] >= 100 and skip_dn[i, j] > lim['skip_eps'])):
                continue
            p[i, j] = _pair_p(h[i], h[j], i == 0, j == N - 1, known_a, known_b)
            # the re-check would fail it anyway; [interfaces] p_floor_first: the floor of the first pair (lambda_A,
            # first interface) alone (default p_floor)
            floor_ij = p_floor_first if i == 0 else p_floor
            if j == N - 1:
                floor_ij = max(floor_ij, p_floor_last) if i == 0 else p_floor_last
            feasible[i, j] = p[i, j] >= floor_ij

    def cost(p_star):
        return np.where(feasible & ~pair_ban, np.log(p / p_star) ** 2 + gap_pen, np.inf)

    def solve(wcost, pc):
        """best[prev, cur]: cheapest chain A -> ... -> prev -> cur; the window (prev, next) of the ensemble at cur
        is charged when next is chosen. Returns (chain of node indices, objective) or (None, inf)."""
        best, argp = np.full((N, N), np.inf), np.zeros((N, N), int)
        best[0, 1:] = pc[0, 1:]
        for cur in range(1, N - 1):
            col = best[:cur, cur]
            if not np.isfinite(col).any():
                continue
            tot = col[:, None] + wcost[:cur, :]                             # (prev, next)
            ip = np.argmin(tot, axis=0)
            cand = tot[ip, np.arange(N)] + pc[cur]
            cand[:cur + 1] = np.inf
            better = cand < best[cur]
            best[cur, better], argp[cur, better] = cand[better], ip[better]
        prev = int(np.argmin(best[:, N - 1]))
        if not np.isfinite(best[prev, N - 1]):
            return None, np.inf
        chain, cur, nxt = [N - 1, prev], prev, N - 1
        while cur != 0:
            cur, nxt = int(argp[cur, nxt]), cur
            chain.append(cur)
        return chain[::-1], float(best[chain[1], N - 1]) if len(chain) > 1 else np.inf

    # windows (prev, next) banned: A, x, B (a single interior interface), and two interfaces skipped in one step
    banned = np.zeros((N, N), bool)
    banned[0, N - 1] = True
    for i in range(1, N - 1):
        if 'skip2_up' in hard and n_up[i] >= 100:
            banned[i, :] |= skip_up[i] > lim['skip2_eps']
        if 'skip2_dn' in hard and n_dn[i] >= 100:
            banned[:, i] |= skip_dn[:, i] > lim['skip2_eps']
    pair_ban = np.zeros((N, N), bool)                                   # [0+] windows (A, first) that failed
    nb = _ban_measured(banned, pair_ban, lam, local, cfg) if local and cfg.get('ban_measured', True) else []
    p_star, p_min = float(cfg.get('target_p', 0.3)), float(cfg.get('min_target_p', 0.2))
    rounds, chain, obj = [], None, np.inf
    for _ in range(max_rounds):
        chain, obj = solve(np.where(banned, np.inf, 0.0), cost(p_star))
        if chain is None:
            break
        lv = [float(lam[k]) for k in chain]
        chk = check(paths, lv, gate, mode)
        rounds.append(dict(n=len(lv), objective=obj, target_p=p_star, fails=chk['fails'][:6]))
        win = [f for f in chk['fails'] if f[0] in ('empty_region', 'region_frames') and f[1] >= 1]
        for _, e, _ in win:                                             # ban the failing windows, solve again
            if e == 1:
                pair_ban[0, chain[1]] = True
            else:
                banned[chain[e - 2], chain[min(e, len(chain) - 1)]] = True
        if win:
            continue
        if any(f[0] == 'bandwidth' for f in chk['fails']) and p_star - 0.05 >= p_min - 1e-9:
            p_star -= 0.05                                              # fewer interfaces: shorter spans
            continue
        break
    if chain is None:
        return None
    lv, hs = [float(lam[k]) for k in chain], h[chain]
    ps = [float(p[chain[i], chain[i + 1]]) for i in range(len(chain) - 1)]
    gs = [float(gap[chain[i], chain[i + 1]]) for i in range(len(chain) - 1)]
    if nb and log:
        common.say(f'placement (dp): windows banned by the last run\'s measured p < floor: {nb}', log=log)
    out = dict(interfaces=lv, check=check(paths, lv, cfg, mode), removed=[], refilled=[], rounds=rounds,
               objective=obj, p=ps, gaps=gs, h=[float(x) for x in hs], target_p=p_star, n_grid=N)
    if log:
        common.say(f'placement (dp): {len(lv)} interfaces, local p {[round(x, 2) for x in ps]} (target {p_star:g}), '
                   f'{len(rounds)} round(s); q = {[float(f"{x:.2g}") for x in hs[1:-1]]}; '
                   f'bandwidth {out["check"]["bandwidth"]:.0f}; gaps below c x margin ({c_full:.2f} delta): '
                   f'{[round(g_, 2) for g_ in gs if g_ < c_full] or "none"}', log=log)
    return out


def window_frames(paths, L, M, R, stat='mean', near=None):
    """(length, number of staple paths) of the shooting region of the staple ensemble with window (L, M, R).

    Every stored path is cut into the staple paths it would contain under the trial interfaces: from each run of
    frames inside (L, R) that crosses M (seed.window_cores), follow the path outward on both sides until the
    sampler's turn rule fires or A / B is reached (seed.extend_turn, checked against infretis' turn_detected); a
    path that ends before a turn is cut at its end. The region of one staple path is its number of frames strictly
    inside (L, R); the result is the unweighted mean (`stat` = 'mean') or median over the distinct staple paths.

    `near` = (lambda_A, interface below L or None, interface above R or None, lambda_B): the interfaces the turn rule
    sees. One interface beyond each side of the window covers turns of paths that go up to two interfaces past it;
    further ones change little and would make every window depend on the whole set.

    Why this measure (loop_z_dp, 2026-11-24):
    - Unweighted, per staple path: that is what the sampler's paths are. The former estimate (path_f-weighted median
      per run inside the window) was up to 100x short on the plateau, where many paths cross a window quickly and a
      few wander for thousands of frames.
    - Cut at the trial set's turns: an extra interface ends staple paths sooner. A sum over the whole stored path
      cannot see that, so no split ever looked useful.
    - Mean: the plateau distribution is bimodal (~10 or ~5000 frames), and a median from a short run flips."""
    vals = window_lengths(paths, L, M, R, near=near)
    if not vals:
        return (np.nan, 0)
    return (float(np.mean(vals) if stat == 'mean' else np.median(vals)), len(vals))


def window_lengths(paths, L, M, R, near=None, ext=None):
    """The shooting-region length of every distinct staple path of the window (L, M, R) cut from `paths` (see
    `window_frames`). `ext` = (min, max) of lambda per path, to skip paths that never enter the window."""
    from loop import seed as seed_mod
    la, below, above, lb = near if near is not None else (-np.inf, None, None, np.inf)
    intf = [v for v in (la, below, L, M, R, above, lb) if v is not None and np.isfinite(v)]
    intf = sorted(set(intf))
    m_idx = intf.index(M)
    vals = []
    idx = range(len(paths)) if ext is None else np.flatnonzero((ext[0] < M) & (ext[1] > M))
    for i in idx:
        lam = paths[i][0]
        seen = set()
        for a_, b_ in seed_mod.window_cores(lam, L, M, R):
            if seen and any(s_ <= a_ <= t_ for s_, t_ in seen):
                continue                                         # this run belongs to a staple path already counted
            t = seed_mod.extend_turn(lam, intf, m_idx, b_, +1)
            s = seed_mod.extend_turn(lam, intf, m_idx, a_, -1)
            s = 0 if s is None else s
            t = len(lam) - 1 if t is None else t
            seen.add((s, t))
            seg = lam[s:t + 1]
            vals.append(int(np.count_nonzero((seg > L) & (seg < R))))
    return vals


def window_profile(paths, qs, L, M, R, qL, qM, qR, near=None, ext=None, with_index=False):
    """Per distinct staple path of the window (L, M, R) cut from `paths` (as `window_lengths`): the region length,
    the whole staple path length, and the predicted NCR probability of a shot from it. `qs` = committor levels of
    every frame of every path (same shapes as the lambda arrays); qL, qM, qR the levels of the interfaces.

    NCR: a shot from frame x reaches M before the window edge with phi = (q(x) - qL) / (qM - qL) left of M,
    (qR - q(x)) / (qR - qM) right of it (optional stopping at isocommittor surfaces); the two halves are independent
    given x, so P(no crossing of M | x) = (1 - phi)^2, averaged over the region frames. Validated on loop_z_dp
    (production_measured, its repeat, offline_noswap, 2026-11-25): correlation 0.90 with the observed NCR share of
    the moves not rejected as too long (mean error 0.07); with `length_acceptance`, A_len x (1 - NCR) against the
    observed acceptance: correlation 0.85, mean error 0.07 (predicted high, most in the plateau ensembles).
    Returns (region lengths, path lengths, NCR per path) as arrays, with `with_index` also the index in `paths` of
    the stored path each staple path was cut from."""
    from loop import seed as seed_mod
    la, below, above, lb = near if near is not None else (-np.inf, None, None, np.inf)
    intf = sorted(set(v for v in (la, below, L, M, R, above, lb) if v is not None and np.isfinite(v)))
    m_idx = intf.index(M)
    reg, ln, ncr, src = [], [], [], []
    idx = range(len(paths)) if ext is None else np.flatnonzero((ext[0] < M) & (ext[1] > M))
    for i in idx:
        lam, q = paths[i][0], qs[i]
        seen = set()
        for a_, b_ in seed_mod.window_cores(lam, L, M, R):
            if seen and any(s_ <= a_ <= t_ for s_, t_ in seen):
                continue
            t = seed_mod.extend_turn(lam, intf, m_idx, b_, +1)
            s = seed_mod.extend_turn(lam, intf, m_idx, a_, -1)
            s = 0 if s is None else s
            t = len(lam) - 1 if t is None else t
            seen.add((s, t))
            seg, qseg = lam[s:t + 1], q[s:t + 1]
            inside = (seg > L) & (seg < R)
            if not inside.any():
                continue
            x, qx = seg[inside], qseg[inside]
            phi = np.where(x < M, (qx - qL) / max(qM - qL, 1e-300), (qR - qx) / max(qR - qM, 1e-300))
            reg.append(int(inside.sum()))
            ln.append(t - s + 1)
            ncr.append(float(np.mean((1.0 - np.clip(phi, 0.0, 1.0)) ** 2)))
            src.append(int(i))
    out = (np.asarray(reg, float), np.asarray(ln, float), np.asarray(ncr, float))
    return out + (np.asarray(src, int),) if with_index else out


def length_acceptance_w(n, w, m=3000, seed=0):
    """`length_acceptance` of region lengths `n` with weights `w` (a weighted resample of `m`)."""
    n, w = np.asarray(n, float), np.asarray(w, float)
    ok = (n > 0) & (w > 0)
    if ok.sum() < 5:
        return np.nan
    n, w = n[ok], w[ok] / w[ok].sum()
    return length_acceptance(n[np.random.default_rng(seed).choice(len(n), m, p=w)], m=m, seed=seed)


def length_acceptance(n, m=3000, seed=0):
    """Expected acceptance of the flexible-length rule, A = E[min(1, n_i / n_j)] with n_i, n_j drawn independently
    from the shooting-region lengths `n` of one ensemble (subsampled to `m`). Scale-free: only the spread of the
    lengths within the ensemble matters, not their size. Validated on loop_z_dp (production_measured, offline runs,
    2026-11-24): against the observed share of moves not rejected as too long, correlation 0.84 with the logged
    regions and 0.75 with regions cut from the stored paths (mean error 0.05-0.06); it ranks the ensembles right but
    compresses the low end (predicted 0.62-0.67 where 0.47-0.55 is observed, ensembles with 30-800x spread)."""
    n = np.asarray(n, float)
    n = n[n > 0]
    if len(n) < 5:
        return np.nan
    if len(n) > m:
        n = np.random.default_rng(seed).choice(n, m, replace=False)
    return float(np.minimum(n[:, None] / n[None, :], 1.0).mean())


def region_frames(paths, interfaces, stat='mean'):
    """Shooting-region length per staple ensemble e = 2 .. n-1 of an interface set (`window_frames` of the window
    (lambda_{e-2}, lambda_e) around lambda_{e-1}, turns with one interface beyond each side). Returns
    {e: (length, n staple paths)}. Placement passes the newest run's own paths (`region_paths`), not the whole pool."""
    lv = [float(v) for v in interfaces]
    return {e: window_frames(paths, lv[e - 2], lv[e - 1], lv[e], stat, near=_near(lv, e)) for e in range(2, len(lv))}


def _near(lv, e):
    """(lambda_A, interface below the window, interface above it, lambda_B) of ensemble e (window lv[e-2], lv[e])."""
    return (lv[0], lv[e - 3] if e - 3 >= 0 else None, lv[e + 1] if e + 1 < len(lv) else None, lv[-1])


def region_paths(pool, model, state_cv=0, n_passes=1, max_paths=5000):
    """The paths the shooting-region lengths are measured on: the whole accepted paths of the newest `n_passes`
    pool passes (the last run: a learning pass or a verification run), replayed under `model`."""
    return path_arrays(pool, model, passes=pool.passes()[-int(n_passes):], state_cv=state_cv, max_paths=max_paths)


def balance_regions(model, paths, placed, cfg, mode, log=None, sweeps=3, n_cand=14, min_gain=0.01, rpaths=None):
    """Make the shooting-region lengths uniform: move interior interfaces, one at a time, to the position between
    their neighbours that minimises the squared spread of ln(region length) over the ensembles (`region_frames` on
    `rpaths`, the last run's own paths; default `paths`) plus
    `balance_p_weight` (default 0.3) x the sum of (ln(p / target_p))^2 over all pairs, the end pairs included, keeping
    only moves that pass the local gate (skip rates to the neighbours above all: a path that crosses an interface
    must not reach the next one in one step) and leave both adjacent pairs with a crossing probability of at least
    target_p / 3 and at most p_max (default 0.9, unless the pair was already above it). Sweeps over the interfaces until no move improves the spread by `min_gain` (relative)."""
    p_floor = float(cfg.get('balance_p_min', cfg.get('merge_p_min', float(cfg.get('target_p', 0.3)) / 3)))
    p_max = float(cfg.get('p_max', 0.9))
    margin = float(cfg.get('place_margin', 1.25))
    gate = dict(cfg, eps=float(cfg.get('eps', 0.01)) / margin, c=float(cfg.get('c', 1.0)) * margin,
                n_a=float(cfg.get('n_a', 3)) * margin, n_sh=float(cfg.get('n_sh', 3)) * margin, max_empty=float(cfg.get('max_empty', cfg.get('eps', 0.01))) / margin, end_dist=True,
                gap_if_unmeasured=_place_gap_waived(cfg),
                sigma_s=rms_step_s(paths))
    gate.update(_place_limits(cfg, margin))
    if cfg.get('method', 'plan') == 'dp':
        gate['c'] = gate['c_low']                    # a dp set's narrowest gap (c_min), not the full c
    steps = _steps(paths)
    rp, stat = (paths if rpaths is None else rpaths), cfg.get('region_stat', 'mean')   # region lengths: own paths
    lv = [float(v) for v in placed['interfaces']]
    cache = {}
    target_p, w_p = float(cfg.get('target_p', 0.3)), float(cfg.get('balance_p_weight', 0.3))
    h_a, h_b = state_levels(model, steps, lv[0], lv[-1])
    h_a_known, h_b_known = h_a > 0, h_b < 1

    def win(v, e):
        nr = _near(v, e)
        key = tuple(round(x, 9) if x is not None else None for x in (v[e - 2], v[e - 1], v[e], nr[1], nr[2]))
        if key not in cache:
            cache[key] = window_frames(rp, v[e - 2], v[e - 1], v[e], stat, near=nr)[0]
        return cache[key]

    def spread(v):
        f = np.array([win(v, e) for e in range(2, len(v))])
        if not np.all(np.isfinite(f)) or np.any(f <= 0):
            return np.inf
        return float(np.sum((np.log(f) - np.mean(np.log(f))) ** 2)) + w_p * p_dev(v)

    def p_dev(v):
        # sum of (ln(p / target_p))^2 over all pairs, the end pairs too (levels of the states as in place_dp)
        h = np.r_[0.0, np.clip(model.h_of_lambda(np.asarray(v[1:-1])), 1e-9, 1 - 1e-9), 1.0]
        n = len(v)
        ps = [_pair_p(h[j], h[j + 1], j == 0, j + 1 == n - 1, h_a_known, h_b_known) if j > 0 or j + 1 < n - 1
              else 1.0 for j in range(n - 1)]
        return float(np.sum([np.log(max(x, 1e-12) / target_p) ** 2 for x in ps]))

    def pair_p(v, k):
        # end pairs from the effective state levels (before 2026-11-30: not checked)
        h = np.r_[h_a, np.clip(model.h_of_lambda(np.asarray(v[1:-1])), 1e-9, 1 - 1e-9), h_b]
        n = len(v)
        return [_pair_p(h[j], h[j + 1], j == 0, j + 1 == n - 1, h_a_known, h_b_known) if n > 2 else np.nan
                for j in (k - 1, k)]

    def p_ok(v, k, p_before):
        # both adjacent pairs keep p >= p_floor, and none is pushed above p_max (a pair crossed almost surely adds an
        # ensemble and no information) unless it already was that high before the move
        cap = max(p_max, np.nanmax(p_before) if np.any(np.isfinite(p_before)) else 0.0)
        return all(np.isnan(x) or p_floor <= x <= cap for x in pair_p(v, k))

    J = spread(lv)
    start, moves = J, []
    for _ in range(sweeps):
        moved = False
        for k in range(1, len(lv) - 1):
            best, best_J = None, J
            p_before = pair_p(lv, k)
            for lc in np.linspace(lv[k - 1], lv[k + 1], n_cand + 2)[1:-1]:
                if abs(lc - lv[k]) < 1e-9:
                    continue
                trial = lv[:k] + [float(lc)] + lv[k + 1:]
                Jt = spread(trial)
                if Jt < best_J * (1 - min_gain) and p_ok(trial, k, p_before) and \
                        _local_check(paths, steps, trial, k, gate, mode)[0]:
                    best, best_J = trial, Jt
            if best is not None:
                moves.append((lv[k], best[k]))
                lv, J, moved = best, best_J, True
        if not moved:
            break
    rf = region_frames(rp, lv, stat)
    if log:
        common.say(f'placement (balance): {len(moves)} moves, objective {start:.2f} -> {J:.2f}; '
                   f'{stat} region frames per window {[int(v[0]) if np.isfinite(v[0]) else None for v in rf.values()]}', log=log)
    return dict(placed, interfaces=lv, check=check(paths, lv, cfg, mode), balanced=moves,
                region_frames={int(e): v[0] for e, v in rf.items()})


# ---------------------------------------------------------------------------------------------------
# refinement on finished runs (acceptance: low crossing probability, long shooting regions)
# ---------------------------------------------------------------------------------------------------
def run_acceptance(run_dir):
    """Shooting moves per ensemble (infretis numbering) of a run, from the worker logs (sim.log is rewritten by a
    resume): {e: dict(moves, acc, ncr, too_long, sh_median)} with fractions of the moves and the median
    shooting-region length (frames) of the moves."""
    import glob
    import re
    from collections import Counter, defaultdict
    st, shn = defaultdict(Counter), defaultdict(list)
    for f in sorted(glob.glob(os.path.join(run_dir, 'worker*.log'))):
        ens = None
        with open(f, errors='ignore') as fh:
            for line in fh:
                m = re.search(r'starting st_sh in (\d+) ', line)
                if m:
                    ens = int(m.group(1))
                    continue
                m = re.search(r'staple_sh: ens=(\d+) .*sh_region=\((\d+), (\d+)\)', line)
                if m:
                    shn[int(m.group(1))].append(int(m.group(3)) - int(m.group(2)) + 1)
                    continue
                m = re.search(r'Move was \w+ with status (\w+)', line)
                if m and ens is not None:
                    st[ens][m.group(1)] += 1
                    ens = None
    out = {}
    for e, c in sorted(st.items()):
        n = sum(c.values())
        out[e] = dict(moves=n, acc=c['ACC'] / n, ncr=c['NCR'] / n,
                      too_long=(c['BTL'] + c['FTL'] + c['BTX'] + c['FTX']) / n,
                      sh_median=float(np.median(shn[e])) if shn[e] else np.nan)
    return out


def measured_levels_multi(run_dirs, model, burn_in=0.1, include_a=False):
    """`measured_levels` of several finished runs with the same interfaces, combined: per interface present in all
    of them the geometric mean of the measured levels q_meas (one run's iSTAR crossing probabilities scatter by up to
    1.5x per pair on the Z, 2026-11-24), the mean of the model levels, the summed crossing counts."""
    ms = [measured_levels(d, model, burn_in=burn_in, include_a=include_a) for d in run_dirs]
    if len(ms) == 1:
        return ms[0]
    common_l = [l_ for l_ in ms[0]['interfaces'] if all(np.any(np.isclose(m['interfaces'], l_, atol=1e-9)) for m in ms)]
    out = dict(run=list(run_dirs), interfaces=[], pcross=[], q_meas=[], h_model=[], n_cross=[])
    for l_ in common_l:
        idx = [int(np.flatnonzero(np.isclose(m['interfaces'], l_, atol=1e-9))[0]) for m in ms]
        out['interfaces'].append(float(l_))
        out['pcross'].append(float(np.exp(np.mean([np.log(m['pcross'][i]) for m, i in zip(ms, idx)]))))
        out['q_meas'].append(float(_sg(np.mean([_lg(m['q_meas'][i]) for m, i in zip(ms, idx)]))))
        out['h_model'].append(float(_sg(np.mean([_lg(m['h_model'][i]) for m, i in zip(ms, idx)]))))
        out['n_cross'].append(int(sum(m['n_cross'][i] for m, i in zip(ms, idx))))
    out['pcross_global'] = float(np.exp(np.mean([np.log(m['pcross_global']) for m in ms])))
    return out


def refine_measured(model, run_dirs, cfg, mode, state_cv=0, log=None, max_steps=12, n_cand=8, probes=()):
    """Refine the interface set of finished runs (same set and lambda) for convergence of the rate.

    `refine_objective` = "variance" (default): minimise the predicted variance of ln k per MD step,
        J = ln sum_e L_e + ln sum_j (1 - p_j) / (p_j acc_{j+1})
    with p_j = q_j / q_{j+1} the crossing probability of pair j from the measured levels (anchored at lambda_A:
    `measured_levels(include_a=True)`), acc_{j+1} the predicted acceptance of the ensemble whose middle is lambda_j
    (below; ensemble 001: observed), L_e its mean staple path length (MD cost of a move, equal moves per ensemble).
    Why: block variances of the pairs of three loop_z_dp productions (2026-11-25) follow (1 - p) / (p acc) per move
    (free log fit: exponents 1.12 and -0.99, R^2 0.82; the first pair is ~3x below it, iSTAR pools it: its term is
    scaled by `refine_first_pair_factor`, default 1/3), while the
    acceptance-balanced set (objective "acceptance", below) converged no faster per MD step: its five extra
    interfaces near B sat in pairs at p 0.9-0.97 that carried ~1 % of the variance. Insert, move and remove; no p
    floor or cap (the objective prices p).
    Window statistics are reweighted (`refine_reweight`, default true): every staple path cut from a stored path gets
    that path's path_f / path_w in the data ensembles whose middle lies inside the window (each ensemble normalised to
    1, pooled; else the ensemble with the nearest middle). Against the shooting regions logged by the sampler
    (loop_z_dp, three productions, every window scored on every run, 2026-11-25): correlation of the predicted path
    length with the observed MD per move 0.91 -> 0.96 in-sample, 0.64 -> 0.82 for narrowed and 0.68 -> 0.81 for
    widened windows; regions 1.34x the logged ones in-sample (1.56x unweighted). Unweighted, a window wider than the
    data's scored ~0.6x its own run's value (another set's runs hold its long excursions in the wrong proportion).
    Excursions the data runs hardly sampled stay short (a plateau window from runs whose interfaces end below it:
    0.2x, n_eff 27-37); every window reports n_eff and whether it is wider than any the runs sampled (`widened`),
    and a change is only taken if every widened window has n_eff >= `refine_min_neff_widened` (default 50).
    `refine_support_guard` (default false): only changes whose windows all lie inside windows the runs sampled.

    `refine_objective` = "acceptance" (2026-11-24/25): every ensemble sampled alike:
    predicted shooting acceptance high and even over the ensembles, and staple path lengths even over them.

    Per ensemble e of a trial set, from the runs' own paths cut into the staple paths of e (`window_profile`) and the
    committor levels measured on the runs (`measured_levels_multi`, LevelMap):
    - acc_e = A_len x (1 - NCR): A_len = `length_acceptance` of the region lengths (the flexible-length rule,
      min(1, n_old / n_new), only the spread of lengths inside the ensemble matters), NCR = the predicted share of
      shots whose segment does not cross the middle interface;
    - L_e = mean staple path length (the MD cost of a move in e).
    Objective (minimised), with smin / smax the soft minimum / maximum over the ensembles at temperature
    `refine_tau` (default 0.15 in ln units: smin(x) = -tau ln mean exp(-x / tau); at 0.05 only the single worst
    ensemble counted, and with two ensembles tied at the bottom no single change helped, so the greedy stopped):
        - smin(ln acc)                                         the worst acceptance up
        + `refine_w_acc_spread` (default 1)  x (smax - smin)(ln acc)   acceptance even
        + `refine_w_len_spread` (default 1)  x (smax - smin)(ln L)     path lengths even (log max / min)
        + `refine_w_len_mean` (default 0.25) x smax(ln L)              the longest paths short
    Worst-case terms, not means: a mean over the ensembles can be raised by adding easy ensembles (second try,
    2026-11-25: four interfaces near B with pairs at p 0.83-0.88, mean acceptance 0.48 -> 0.49, the worst ensemble
    unchanged at 0.26), and a spread of path lengths can be lowered by making every ensemble long (first try: 13 -> 8
    interfaces, one end pair at p 0.06). `refine_p_cap` (default p_max): no insertion or move creates a pair crossed
    with a higher p (a move may keep a pair that already was higher); 0.7 blocked the split of the plateau windows
    near B, where pairs at p ~0.9 cannot be avoided.
    Greedy steps over all candidate changes: insert an interface (n_cand positions in every pair) or move one
    (n_cand positions between its neighbours); removing one only with `refine_allow_remove` = true. Take the best
    if it lowers the objective by at least `refine_min_gain` (default 0.02; an extra ensemble has to earn its cost),
    at most `max_steps` steps. Every candidate passes the local gate and keeps every pair it changes, the end pairs
    included, within [min(balance_p_min, p before), max(p_max, p before)]. `refine_max_paths` (default 6000): own
    paths used (random subset), for speed.

    Why (loop_z_dp production_measured, 2026-11-24): 42 % acceptance overall but 29-31 % in ensemble 7 (47 % NCR:
    pair 0.238 -> 0.417 crossed with p 0.15) and 12-16 % in ensemble 9 (lengths spread 400-800x: 45 % too long);
    staple path lengths 250 to 5900 frames over the ensembles.

    Returns dict(interfaces, check, steps, before, after, acceptance, levels); before / after = per ensemble
    acc_pred, acc_len, ncr, path_len, frames (mean region), spread (q90 / q10 of region lengths), and p per pair."""
    from loop.backends import infretis_backend as be
    run_dirs = list(run_dirs)
    lv = [float(v) for v in be.read_toml(os.path.join(run_dirs[0], 'infretis.toml'))['simulation']['interfaces']]
    for d in run_dirs[1:]:
        other = [float(v) for v in be.read_toml(os.path.join(d, 'infretis.toml'))['simulation']['interfaces']]
        if len(other) != len(lv) or not np.allclose(other, lv, atol=1e-9):
            raise ValueError(f'{d} was run with other interfaces than {run_dirs[0]}')
    own, Wown = [], []
    for d in run_dirs:
        raw = be.raw_paths(d)
        for o, W in zip(raw['ops'], raw['W']):
            W = np.asarray(W, float)
            if W.max() > 0:
                own.append((o[:, 0], o[:, 1 + state_cv], float(W.max())))
                Wown.append(W / len(run_dirs))                        # runs pooled with equal weight
    n_max = int(cfg.get('refine_max_paths', 6000))
    if len(own) > n_max:
        keep = np.sort(np.random.default_rng(0).choice(len(own), n_max, replace=False))
        own, Wown = [own[i] for i in keep], [Wown[i] for i in keep]
    Wown = np.array(Wown)                                             # path_f / path_w per path and data ensemble
    reweight = bool(cfg.get('refine_reweight', True))
    ext = (np.array([float(p[0].min()) for p in own]), np.array([float(p[0].max()) for p in own]))
    variance = cfg.get('refine_objective', 'variance') == 'variance'
    meas = measured_levels_multi(run_dirs, model, burn_in=float(cfg.get('levels_burn_in', 0.1)), include_a=variance)
    lm = LevelMap(model, meas)
    qs = [np.clip(np.asarray(lm.h_of_lambda(p[0]), float), 1e-12, 1 - 1e-12) for p in own]
    steps = _steps(own)
    h_a, h_b = state_levels(lm, steps, lv[0], lv[-1])
    acc_obs = run_acceptance(run_dirs[0])
    acc_1 = float(np.mean([run_acceptance(d).get(1, {}).get('acc', np.nan) for d in run_dirs]))   # ensemble 001
    q_a = float(meas['pcross_global'])                     # measured level of lambda_A: P_A(lambda_B)
    first_fac = float(cfg.get('refine_first_pair_factor', 1 / 3))
    w_as, w_ls = float(cfg.get('refine_w_acc_spread', 1.0)), float(cfg.get('refine_w_len_spread', 1.0))
    w_lm = float(cfg.get('refine_w_len_mean', 0.25))
    tau = float(cfg.get('refine_tau', 0.15))
    p_cap = float(cfg.get('refine_p_cap', cfg.get('p_max', 0.9)))
    allow_remove = bool(cfg.get('refine_allow_remove', variance))
    min_gain = float(cfg.get('refine_min_gain', 0.02))
    p_max = float(cfg.get('p_max', 0.9))
    p_floor = float(cfg.get('balance_p_min', cfg.get('merge_p_min', 0.1)))
    margin = float(cfg.get('place_margin', 1.25))
    gate = dict(cfg, eps=float(cfg.get('eps', 0.01)) / margin, c=float(cfg.get('c', 1.0)) * margin,
                n_a=float(cfg.get('n_a', 3)) * margin, n_sh=float(cfg.get('n_sh', 3)) * margin,
                max_empty=float(cfg.get('max_empty', cfg.get('eps', 0.01))) / margin, end_dist=True,
                gap_if_unmeasured=_place_gap_waived(cfg),
                sigma_s=rms_step_s(own))
    gate.update(_place_limits(cfg, margin))
    cache = {}
    data_lv = list(lv)                                                # the set the runs sampled (W's ensembles)

    def weights(src, L, M, R):
        """Weight of every staple path (cut from stored path src[k]) in window (L, M, R): pooled over the data
        ensembles f whose middle lies inside (L, R) (else the one whose middle is nearest M), each with the paths'
        path_f / path_w in f normalised to total 1."""
        mids = {f: data_lv[f - 1] for f in range(2, len(data_lv))}
        pool = [f for f, m_ in mids.items() if L < m_ < R] or [min(mids, key=lambda f: abs(mids[f] - M))]
        w = np.zeros(len(src))
        for f in pool:
            wf = Wown[src, f]
            if wf.sum() > 0:
                w += wf / wf.sum()
        return w

    def win(v, e):
        nr = _near(v, e)
        key = tuple(round(x, 9) if x is not None else None for x in (v[e - 2], v[e - 1], v[e], nr[1], nr[2]))
        if key not in cache:
            L, M, R = v[e - 2], v[e - 1], v[e]
            qL, qM, qR = np.clip(lm.h_of_lambda(np.array([L, M, R])), 1e-12, 1 - 1e-12)
            reg, ln, ncr, src = window_profile(own, qs, L, M, R, qL, qM, qR, near=nr, ext=ext, with_index=True)
            w = weights(src, L, M, R) if reweight and len(src) else np.ones(len(reg))
            if len(reg) < 5 or w.sum() <= 0:
                cache[key] = None
            else:
                w = w / w.sum()
                al = length_acceptance_w(reg, w) if reweight else length_acceptance(reg)
                nc = float(w @ ncr)
                o_ = np.argsort(reg); cw = np.cumsum(w[o_])
                q10, q90 = reg[o_][np.searchsorted(cw, 0.1)], reg[o_][min(np.searchsorted(cw, 0.9), len(reg) - 1)]
                cache[key] = dict(acc_pred=al * (1 - nc), acc_len=al, ncr=nc, path_len=float(w @ ln),
                                  frames=float(w @ reg), spread=float(q90 / max(q10, 1.0)), n=len(reg),
                                  n_eff=float(1.0 / (w ** 2).sum()),
                                  widened=not any(a <= L + 1e-12 and R <= b + 1e-12 for a, b in
                                                  ((data_lv[f - 2], data_lv[f]) for f in range(2, len(data_lv)))))
        return cache[key]

    def pairs(v):
        if variance:          # p_j = q_j / q_{j+1} (martingale), q(lambda_A) measured (= P_A(lambda_B)), q(lambda_B) = 1
            # (not h_of_lambda(lambda_A): the model's level of the state surface itself is 0)
            q = np.r_[q_a, np.clip(lm.h_of_lambda(np.asarray(v[1:-1])), 1e-15, 1.0), 1.0]
            return [float(min(q[j] / q[j + 1], 1.0)) for j in range(len(v) - 1)]
        h = np.r_[h_a, np.clip(lm.h_of_lambda(np.asarray(v[1:-1])), 1e-9, 1 - 1e-9), h_b]
        return [1.0 / q_ratio(h[j], h[j + 1]) for j in range(len(v) - 1)]

    def var_terms(v):
        """(1 - p_j) / (p_j acc_{j+1}) per pair j (pair j is estimated by ensemble j + 1, middle lambda_j; ensemble
        001 is not modelled: its observed acceptance), and the summed staple path length of ensembles 002-."""
        w = [win(v, e) for e in range(2, len(v))]
        if any(x is None or not np.isfinite(x['acc_pred']) or x['acc_pred'] <= 0 for x in w):
            return None, None
        acc = [acc_1] + [x['acc_pred'] for x in w]
        pv = pairs(v)
        t = [(1 - p) / max(p, 1e-12) / a for p, a in zip(pv, acc)]
        t[0] *= first_fac
        return t, float(sum(x['path_len'] for x in w))

    def objective(v):
        if variance:        # ln(predicted variance of ln k x MD steps), up to a constant
            t, cost = var_terms(v)
            return np.inf if t is None else float(np.log(cost) + np.log(sum(t)))
        w = [win(v, e) for e in range(2, len(v))]
        if any(x is None or not np.isfinite(x['acc_pred']) or x['acc_pred'] <= 0 for x in w):
            return np.inf
        la_ = np.log([x['acc_pred'] for x in w])
        ll_ = np.log([x['path_len'] for x in w])
        smin = lambda x: float(-tau * np.log(np.mean(np.exp(-(x - x.min()) / tau))) + x.min())
        smax = lambda x: -smin(-x)
        return float(-smin(la_) + w_as * (smax(la_) - smin(la_)) + w_ls * (smax(ll_) - smin(ll_)) + w_lm * smax(ll_))

    def p_ok(v, js, before_p):
        if variance:                                  # the objective prices p itself
            return True
        pv = pairs(v)
        for j in js:
            if not (0 <= j < len(v) - 1):
                continue
            lo = min(p_floor, before_p) if before_p is not None else p_floor
            hi = min(p_cap, p_max)
            if before_p is not None:
                hi = max(hi, before_p)
            if not (lo <= pv[j] <= hi):
                return False
        return True

    def candidates(v):
        pv = pairs(v)
        for j in range(len(v) - 1):                                   # insert into pair j
            for lc in np.linspace(v[j], v[j + 1], n_cand + 2)[1:-1]:
                t = v[:j + 1] + [float(lc)] + v[j + 1:]
                yield ('insert', float(lc)), t, j + 1, (j, j + 1), None
        for k in range(1, len(v) - 1):                                # move interface k
            for lc in np.linspace(v[k - 1], v[k + 1], n_cand + 2)[1:-1]:
                if abs(lc - v[k]) < 1e-9:
                    continue
                t = v[:k] + [float(lc)] + v[k + 1:]
                yield ('move', v[k], float(lc)), t, k, (k - 1, k), min(pv[k - 1], pv[k])
        for k in range(1, len(v) - 1):                                # remove interface k
            if len(v) <= 4 or not allow_remove:
                break
            t = v[:k] + v[k + 1:]
            yield ('remove', v[k]), t, max(k - 1, 1), (k - 1,), pv[k - 1] * pv[k]

    def table(v):
        rows = {int(e): win(v, e) for e in range(2, len(v))}
        t, cost = var_terms(v)
        return dict(interfaces=list(v), p=pairs(v), ensembles=rows, objective=objective(v),
                    var_terms=t, cost=cost, var_x_cost=None if t is None else float(sum(t) * cost))

    guard = bool(cfg.get('refine_support_guard', False))
    data_win = [(lv[e - 2], lv[e]) for e in range(2, len(lv))]        # the windows the runs sampled

    def supported(v):
        """Every window of v lies inside a window the runs sampled: a wider one is scored on staple paths cut at the
        ends of the stored paths, too short (loop_z_dp, 2026-11-25: widened windows 0.59x their own run's length,
        up to 5x short on the plateau; narrowed ones unbiased, 1.08x)."""
        return all(any(a <= v[e - 2] + 1e-12 and v[e] <= b + 1e-12 for a, b in data_win) for e in range(2, len(v)))

    min_neff_w = float(cfg.get('refine_min_neff_widened', 50))

    def data_ok(v):
        """Every window wider than the runs sampled rests on at least `refine_min_neff_widened` effective paths
        (loop_z_dp, 2026-11-25: widened windows predicted 0.2-0.6x their logged regions had n_eff 27-37 (one 96),
        one with n_eff 68 came out 0.86x; unchecked, the refinement widened the costliest plateau window on n_eff 5
        and scored it shorter than the narrower window it contains)."""
        for e in range(2, len(v)):
            w = win(v, e)
            if w is not None and w.get('widened') and w.get('n_eff', 0) < min_neff_w:
                return False
        return True

    before = table(lv)
    J = before['objective']
    if log:
        common.say(f'refine: {len(own)} own paths of {len(run_dirs)} run(s); objective {J:.3f}', log=log)
    done = []
    for _ in range(max_steps):
        best = None
        for what, t, k, js, pb in candidates(lv):
            if not p_ok(t, js, pb) or (guard and not supported(t)):
                continue
            Jt = objective(t)
            if not np.isfinite(Jt) or Jt > J - min_gain or (best is not None and Jt >= best[0]):
                continue
            if not data_ok(t):
                continue
            if not _local_check(own, steps, t, k, gate, mode)[0]:
                continue
            best = (Jt, t, what)
        if best is None:
            break
        if log:
            common.say(f'refine: {best[2]}; objective {J:.3f} -> {best[0]:.3f}', log=log)
        done.append(dict(change=best[2], objective=best[0]))
        lv, J = best[1], best[0]
    probe_tables = []
    for pr in probes:          # trial sets to compare: interfaces added to the start set, or ('set', full set)
        if isinstance(pr, tuple) and pr[0] == 'set':
            probe_tables.append(dict(table(sorted(float(x) for x in pr[1])), added=None, full=True))
            continue
        t = sorted(set(before['interfaces']) | {float(x) for x in pr})
        probe_tables.append(dict(table(t), added=[float(x) for x in pr]))
    return dict(interfaces=lv, check=check(own, lv, cfg, mode), check_before=check(own, before['interfaces'], cfg, mode),
                steps=done, before=before, after=table(lv), probes=probe_tables,
                acceptance=acc_obs, levels=lm.table())


def even_regions(model, paths, placed, cfg, mode, log=None, max_moves=12, n_cand=20, min_gain=None, rpaths=None):
    """Even out the shooting-region lengths of a placed set (`region_frames` on `rpaths`, the last run's own paths;
    default `paths`; mean frames per staple path, turn-aware). While an ensemble's region exceeds long_ratio x the
    median over the ensembles: rank every candidate of its two pairs by the longest region of the windows the split
    creates or changes, and split at the best one that passes the gate if it shortens the region by at least
    split_gain. While one is below 1 / long_ratio of it: remove its middle interface if the merged pair keeps
    p >= merge_p_min and the gate passes. Too few frames for the sampler at all is the gate's region-frames check."""
    R = float(cfg.get('long_ratio', 2.0))
    if R <= 0:
        return placed
    min_gain = float(cfg.get('split_gain', 0.3)) if min_gain is None else min_gain
    p_max = float(cfg.get('p_max', 0.9))
    p_floor = float(cfg.get('merge_p_min', float(cfg.get('target_p', 0.3)) / 3))   # merged pair must keep p >= this
    # [interfaces] split_rule: "gain" (default) = a split must shorten the long ensemble's region by split_gain;
    # "uniform" = a split is taken if it lowers the spread of ln(region frames) over all ensembles (variance, so a
    # split that leaves two long windows instead of one is refused), however small the gain, and splits repeat
    # (up to even_max_moves) while an ensemble stays above long_ratio x the median
    rule = str(cfg.get('split_rule', 'gain'))
    max_moves = int(cfg.get('even_max_moves', max_moves))
    margin = float(cfg.get('place_margin', 1.25))
    gate = dict(cfg, eps=float(cfg.get('eps', 0.01)) / margin, c=float(cfg.get('c', 1.0)) * margin,
                n_a=float(cfg.get('n_a', 3)) * margin, n_sh=float(cfg.get('n_sh', 3)) * margin, max_empty=float(cfg.get('max_empty', cfg.get('eps', 0.01))) / margin,
               gap_if_unmeasured=_place_gap_waived(cfg))
    gate.update(_place_limits(cfg, margin))
    if cfg.get('method', 'plan') == 'dp':
        gate['c'] = gate['c_low']                    # a dp set's narrowest gap (c_min), not the full c
    steps = _steps(paths)
    rp, stat = (paths if rpaths is None else rpaths), cfg.get('region_stat', 'mean')   # region lengths: own paths
    lv = [float(v) for v in placed['interfaces']]
    h_a, h_b = state_levels(model, steps, lv[0], lv[-1])            # end pairs of a merge, as in place_dp
    h_a_known, h_b_known = h_a > 0, h_b < 1
    lgt = lambda q: np.log(q / (1 - q))
    cl = lambda q: min(max(float(q), 1e-9), 1 - 1e-9)
    moves, tried = [], set()
    def lspread(f):
        f = np.asarray(f, float)
        f = f[np.isfinite(f) & (f > 0)]                            # windows without staple paths: left out
        return float(np.var(np.log(f))) if len(f) >= 2 else np.inf

    for _ in range(max_moves):
        rf = region_frames(rp, lv, stat)
        med = {e: v[0] for e, v in rf.items() if np.isfinite(v[0])}
        allf = [rf[e][0] for e in range(2, len(lv))]
        U0 = lspread(allf)
        if len(med) < 2:
            break
        typical = float(np.median(list(med.values())))
        hs = np.r_[0.0, np.clip(model.h_of_lambda(np.asarray(lv[1:-1])), 1e-9, 1 - 1e-9), 1.0]
        long_ = sorted([e for e in med if med[e] > R * typical and ('split', lv[e - 1]) not in tried],
                       key=lambda e: -med[e])
        short = sorted([e for e in med if med[e] < typical / R and ('merge', lv[e - 1]) not in tried],
                       key=lambda e: med[e])
        done = False
        for e in long_[:1]:
            # a window whose attempt failed is not tried again (`tried`); one that was split stays eligible, since its
            # middle interface can still have a long window afterwards (loop_z_dp_w pass 4: windows of 4730 and 2451
            # frames stayed unsplit because the memo was written before the attempt, whatever its outcome)
            k = e - 1                                              # middle interface of ensemble e
            # every candidate of both pairs of the ensemble, ranked by the longest shooting region of the windows the
            # split creates or changes (own paths, turn-aware: window_frames); the best one that passes the gate is
            # taken if it shortens the ensemble's region by split_gain. (Before 2026-11-24 only the first candidate
            # passing the gate, nearest the pair's logit midpoint, was judged, and the pair was given up if it did
            # not gain enough.)
            cands = []
            for j in (k - 1, k):
                ha, hb = max(hs[j], 1e-7), min(hs[j + 1], 1 - 1e-7)
                cand = 1 / (1 + np.exp(-np.linspace(lgt(ha), lgt(hb), n_cand + 2)[1:-1]))
                lcs = [float(v) for v in model.scale(cand)]
                if j == 0 or j + 1 == len(lv) - 1:                  # a pair touching a state: its logit midpoints sit
                    lcs = [float(v) for v in np.linspace(lv[j], lv[j + 1], n_cand + 2)[1:-1]]   # next to it: lambda
                for lc in lcs:
                    if not lv[j] < lc < lv[j + 1]:
                        continue
                    _mg = float(cfg.get('split_min_gap', 0.0))      # [interfaces] split_min_gap (default 0 = off): lambda
                    if _mg and (lc - lv[j] < _mg or lv[j + 1] - lc < _mg):   # gap a region split keeps to both neighbours
                        continue
                    trial = lv[:j + 1] + [lc] + lv[j + 1:]
                    ht = np.r_[0.0, np.clip(model.h_of_lambda(np.asarray(trial[1:-1])), 1e-9, 1 - 1e-9), 1.0]
                    if any(0 < i_ and i_ + 1 < len(trial) - 1 and 1.0 / q_ratio(ht[i_], ht[i_ + 1]) > p_max
                           for i_ in (j, j + 1)):
                        continue                                    # a split must not make a pair crossed almost surely
                    aff = [e2 for e2 in (j + 1, j + 2, j + 3) if 2 <= e2 <= len(trial) - 1]
                    reg = [window_frames(rp, trial[e2 - 2], trial[e2 - 1], trial[e2], stat, near=_near(trial, e2))[0]
                           for e2 in aff]
                    new_long = max([r_ for r_ in reg if np.isfinite(r_)] or [np.inf])
                    if rule == 'uniform':
                        # trial windows j+1..j+3 replace the original j+1, j+2; the others keep their lengths
                        tf = allf[:max(j - 1, 0)] + reg + allf[j + 1:]
                        U = lspread(tf) if len(tf) == len(trial) - 2 else np.inf
                        cands.append((U, lc, j, trial, new_long))
                    else:
                        cands.append((new_long, lc, j, trial, new_long))
            cands.sort(key=lambda c_: c_[0])
            refused = []                                        # candidates that gained but failed the gate, and why
            for key, lc, j, trial, new_long in cands:
                if rule == 'uniform':
                    if not key < U0:
                        break                                       # ranked: no later candidate is more uniform
                elif new_long > (1 - min_gain) * med[e]:
                    break                                           # ranked: no later candidate gains enough
                good, why = _local_check(paths, steps, trial, j + 1, gate, mode)
                if good:
                    full = check(paths, trial, gate, mode)
                    good = full['ok']
                    why = '' if good else ', '.join(f'{f_[0]} {f_[1]} {f_[2]:.3g}' for f_ in full['fails'][:2])
                if good:
                    x = float(np.clip(model.h_of_lambda(np.array([lc]))[0], 0, 1))
                    moves.append(dict(kind='split', lam=lc, q=x, ensemble=e, frames=med[e], after=new_long,
                                      typical=typical, spread=(U0, key) if rule == 'uniform' else None))
                    lv, done = trial, True
                    break
                refused.append(f'{lc:.4f}: {why}')
            if not done and cands:
                moves.append(dict(kind='skip', lam=cands[0][1], ensemble=e, frames=med[e], after=cands[0][4],
                                  spread=(U0, cands[0][0]) if rule == 'uniform' else None,
                                  refused=refused[:3], n_refused=len(refused)))
                done = None
            if not done:
                tried.add(('split', lv[e - 1]))
        if not done and cfg.get('even_merge', True):
            for e in short[:1]:
                tried.add(('merge', lv[e - 1]))
                k = e - 1
                if not 1 <= k <= len(lv) - 2:
                    continue
                # the merged pair's p; a pair that touches a state from its effective level (place_dp's end pairs).
                # Before 2026-11-30 an end pair counted as p = 1, so the top interface could always be merged into B:
                # loop_z_dp_v pass 8 merged 0.70 and then 0.63, leaving one pair 0.48 -> B that no path crossed.
                first, last = k - 1 == 0, k + 1 == len(lv) - 1
                p_m = _pair_p(cl(h_a if first else hs[k - 1]), cl(h_b if last else hs[k + 1]), first, last,
                              h_a_known, h_b_known)
                trial = lv[:k] + lv[k + 1:]
                if p_m >= p_floor and check(paths, trial, gate, mode)['ok']:
                    moves.append(dict(kind='merge', lam=lv[k], ensemble=e, frames=med[e], typical=typical))
                    lv, done = trial, True
        if done is False:
            break
    rf = region_frames(rp, lv, stat)
    if log:
        desc = []
        for m_ in moves:
            d_ = f'{m_["kind"]} {m_["lam"]:.4f}'
            if m_['kind'] in ('split', 'skip'):
                d_ += f' (ens {m_["ensemble"]}: {m_["frames"]:.0f} -> {m_["after"]:.0f} frames'
                if m_.get('spread'):
                    d_ += f', var ln frames {m_["spread"][0]:.2f} -> {m_["spread"][1]:.2f}'
                d_ += ')'
                if m_['kind'] == 'skip':
                    d_ += (f' [gate refused {m_["n_refused"]} improving candidate(s): ' + '; '.join(m_['refused']) + ']'
                           if m_.get('n_refused') else ' [no candidate improves]')
            desc.append(d_)
        common.say(f'placement (shooting regions, rule {rule}): {desc}; {stat} '
                   f'frames per window {[int(v[0]) if np.isfinite(v[0]) else None for v in rf.values()]}', log=log)
    out = dict(placed, interfaces=lv, check=check(paths, lv, cfg, mode),
               region_frames={int(e): v[0] for e, v in rf.items()})
    out['refilled'] = list(placed.get('refilled', [])) + [m_ for m_ in moves if m_['kind'] == 'split']
    out['removed'] = list(placed.get('removed', [])) + [(m_['lam'], 'short shooting region') for m_ in moves
                                                        if m_['kind'] == 'merge']
    return out


def long_moves(run_dir, model, state_cv=0, min_len=2000):
    """[(lam, s, 1.0)] of the long MD segments a run's workers wrote (worker*/msg-*.txt: step, then the order
    [lambda, cv_0, ...] per frame), including moves still running or killed: the paths a run never accepts because
    they never end, which the stored paths therefore miss. lambda is re-evaluated with `model` on the CVs."""
    import glob
    out = []
    if not run_dir:
        return out
    for f in sorted(glob.glob(os.path.join(run_dir, 'worker*', 'msg-*.txt'))):
        rows = []
        try:
            with open(f) as fh:
                for line in fh:
                    p = line.split()
                    if p and p[0].isdigit():
                        rows.append(p[1:])
        except FileNotFoundError:                           # removed by a running sampler
            continue
        if len(rows) < min_len:
            continue
        try:
            op = np.array(rows, float)
        except ValueError:                                  # a line cut by a kill
            op = np.array(rows[:-1], float)
        lam = np.asarray(model(op[:, 1:]), float)
        out.append((lam, op[:, 1 + state_cv], 1.0))
    return out


def _exit_series(series):
    """One array of the lambda series with NaN separators (a separator ends a window as a censored exit)."""
    parts = []
    for lam, s, w in series:
        parts += [np.asarray(lam, float), [np.nan]]
    return np.concatenate(parts) if parts else np.array([np.nan])


def window_exit(lam_all, L, R, q=0.9, max_starts=20000, km=False):
    """Frames from a frame strictly inside (L, R) until lambda leaves it (first exit forward in time; the backward
    half of a two-way shot has the same statistics): the q quantile, the median, the number of starts and the
    censored fraction (exits at the end of a series: lower bounds). (nan, nan, 0, 0) without frames inside.
    km: the q quantile by Kaplan-Meier (km_quantile), the series ends counted as censored (an exit not seen), not as
    exits; without it the quantile of the cut times is a lower bound (staple paths end at their own narrow windows:
    plain q90 3-20x low in wide trap windows, 2026-12-16). `lam_all` may be an `ExitData` (weighted starts, pooled over
    runs): then its own statistics (its own km setting)."""
    if isinstance(lam_all, ExitData):
        return lam_all.window_exit(L, R, q, max_starts)
    inside = (lam_all > L) & (lam_all < R)                  # NaN -> False: a separator ends the window
    starts = np.flatnonzero(inside)
    if not len(starts):
        return np.nan, np.nan, 0, 0.0
    if len(starts) > max_starts:
        starts = starts[np.linspace(0, len(starts) - 1, max_starts).astype(int)]
    out_idx = np.flatnonzero(~inside)
    k = np.searchsorted(out_idx, starts)
    t = out_idx[np.minimum(k, len(out_idx) - 1)] - starts
    cens = np.isnan(lam_all[out_idx[np.minimum(k, len(out_idx) - 1)]])
    if km:
        o = np.argsort(t, kind='stable')
        qv = km_quantile(t[o].astype(float), cens[o], np.ones(len(t)), q)
    else:
        qv = float(np.quantile(t, q))
    return qv, float(np.median(t)), len(starts), float(cens.mean())


def _frames_inside(lam_all, L, R):
    if isinstance(lam_all, ExitData):
        return lam_all.inside(L, R)
    return lam_all[(lam_all > L) & (lam_all < R)]


def km_quantile(t, c, w, p):
    """The p quantile of an exit time from right-censored observations (Kaplan-Meier, weights w): t ascending, c True
    where the exit was not seen (the series ended first, so the time is only a lower bound). The first time at which
    the survival drops to 1 - p or below; the longest observed time when it never does (a lower bound)."""
    t, c, w = np.asarray(t, float), np.asarray(c, bool), np.asarray(w, float)
    if not len(t):
        return float('nan')
    ut, first = np.unique(t, return_index=True)
    cw = np.cumsum(w)
    cd = np.cumsum(w * ~c)
    last = np.r_[first[1:], len(t)] - 1
    before = lambda a, i: np.where(i > 0, a[np.maximum(i - 1, 0)], 0.0)
    d = cd[last] - before(cd, first)
    risk = cw[-1] - before(cw, first)
    with np.errstate(invalid='ignore', divide='ignore'):
        S = np.cumprod(1.0 - np.where(risk > 0, d / risk, 0.0))
    hit = np.flatnonzero(S <= 1.0 - p + 1e-12)
    return float(ut[hit[0]]) if len(hit) else float(t[-1])


class ExitData:
    """Exit-time data of the duration rule, pooled over runs and weighted by the sampler's ensemble weights.

    `lams`: the lambda series (under the new model) of the stored paths of every data run, then the long unfinished
    moves (`n_stored` = number of stored ones). `groups`: per data run dict(a, b, W, mids): its series a..b-1, the
    path_f / path_w table W (paths x ensembles) and `mids[f]`, the middle interface of staple ensemble f
    mapped to the new lambda (None for ensembles without one). The weight of a series in window (L, R): per run, the
    paths' weights in the ensembles whose middle lies inside (L, R) (else the one nearest the window's centre), each
    ensemble normalised to 1, runs pooled with equal weight; a long move counts as one average path.
    `start`: 'path' (a start frame uniform over its path's frames inside: a shooting point is drawn per path) or
    'frame' (uniform over all frames inside, weighted by the series weight). `stat`: 'q' (the q quantile,
    default) or 'mean' (weighted mean exit time) is the first value window_exit returns."""

    def __init__(self, lams, n_stored=None, groups=(), start='path', stat='q', weighted=True, gate_extra=(), km=False):
        self.lams = [np.asarray(x, float) for x in lams]
        self.n = len(self.lams)
        self.n_stored = self.n if n_stored is None else int(n_stored)
        parts, sid = [], []
        for i, x in enumerate(self.lams):
            parts += [x, [np.nan]]
            sid += [np.full(len(x), i, np.int32), [-1]]
        self.lam = np.concatenate(parts) if parts else np.array([np.nan])
        self.sid = np.concatenate(sid).astype(np.int32) if sid else np.array([-1], np.int32)
        self.groups, self.start, self.stat, self.weighted = list(groups), start, stat, weighted
        self.gate_extra = list(gate_extra)
        self._wcache = {}
        self.km = bool(km)      # exit-time quantiles by Kaplan-Meier (exits cut by a series end are censored)
        self.wj = None          # per series: joint WHAM path weight (pass 0 combo, passage_weights = "wham"); None = off

    def __len__(self):
        return self.n

    def series_w(self, L, R):
        key = (round(L, 9), round(R, 9))
        if key in self._wcache:
            return self._wcache[key]
        w = np.zeros(self.n)
        if self.wj is not None and getattr(self, 'wj_dur', False):      # joint path weights (durations: off, see dp2.window_times) (WHAM of the combined iterations): one weight per series
            w[:len(self.wj)] = self.wj[:self.n]
            nz = w[:self.n_stored][w[:self.n_stored] > 0]
            w[self.n_stored:] = nz.mean() if len(nz) else 0.0
            self._wcache[key] = w
            return w
        if self.weighted and self.groups:
            for g in self.groups:
                mids = np.array([np.nan if m is None else m for m in g['mids']], float)
                ok = np.isfinite(mids)
                sel = [f for f in np.flatnonzero(ok) if L < mids[f] < R]
                if not sel and ok.any():
                    cen = 0.5 * (L + R)
                    sel = [int(np.flatnonzero(ok)[np.argmin(np.abs(mids[ok] - cen))])]
                for f in sel:
                    col = g['W'][:, f]
                    if col.sum() > 0:
                        w[g['a']:g['b']] += col / col.sum() / len(self.groups)
            nz = w[w > 0]
            w[self.n_stored:] = nz.mean() if len(nz) else 0.0
        if not w.any():
            w[:] = 1.0
        self._wcache[key] = w
        return w

    def inside(self, L, R):
        """lambda of the frames inside (L, R)."""
        return self.lam[(self.lam > L) & (self.lam < R)]

    def window_stats(self, L, R, q=0.9, max_starts=20000):
        ins = (self.lam > L) & (self.lam < R)
        starts = np.flatnonzero(ins)
        if not len(starts):
            return None
        out_idx = np.flatnonzero(~ins)
        k = np.minimum(np.searchsorted(out_idx, starts), len(out_idx) - 1)
        t = (out_idx[k] - starts).astype(float)
        cens = np.isnan(self.lam[out_idx[k]])
        sidx = self.sid[starts]
        w = self.series_w(L, R)[sidx]
        if self.start == 'path':
            w = w / np.bincount(sidx, minlength=self.n)[sidx]
        if len(starts) > max_starts:
            sel = np.linspace(0, len(starts) - 1, max_starts).astype(int)
            t, cens, w = t[sel], cens[sel], w[sel]
        o = np.argsort(t, kind='stable')
        t, cens, w = t[o], cens[o], w[o]
        cw = np.cumsum(w)
        tot = cw[-1]

        def quant(p):
            if self.km:
                return km_quantile(t, cens, w, p)
            return float(t[min(int(np.searchsorted(cw, p * tot)), len(t) - 1)])
        return dict(q=quant(q), med=quant(0.5), mean=float((w * t).sum() / tot), n=len(starts),
                    cens=float((w * cens).sum() / tot), q95=quant(0.95), q99=quant(0.99), max=float(t[-1]))

    def window_exit(self, L, R, q=0.9, max_starts=20000):
        s = self.window_stats(L, R, q, max_starts)
        if s is None:
            return np.nan, np.nan, 0, 0.0
        return (s['mean'] if self.stat == 'mean' else s['q']), s['med'], s['n'], s['cens']


def history_sources(pool, cfg):
    """[(Pool, pass index, run directory or None)] of every earlier staple pass: the loop's own pool and the pools of
    the archived loop directories in [interfaces] duration_history_dirs (their run directories are looked up under the
    archive when the recorded path no longer exists)."""
    out = []
    pools = [pool] + [type(pool)(d) for d in cfg.get('duration_history_dirs', []) or []]
    for P in pools:
        for k in P.passes():
            m = P.meta(k)
            if m.get('kind') == 'infinit' or m.get('mode') != 'staple':
                continue
            wd = m.get('workdir')
            if wd and P is not pool:
                # an archived run: its own copy first (the recorded path may now hold a new run of the same name:
                # loop_oah_g5/pass_1/run after the 2026-12-11 restart)
                alt = os.path.join(os.path.dirname(P.dir), *wd.rstrip(os.sep).split(os.sep)[-2:])
                wd = alt if os.path.isdir(alt) else None
            elif wd and not os.path.isdir(wd):
                wd = None
            out.append((P, k, wd))
    return out


def rpe_hop_weights(workdir, burn_in=0.1, log=None):
    """{pnr: [(s, e, F), ...]}: the staple RPE (inftools.istar.rpe, A side + B side) of a run: every hop of every stored
    path, frames [s, e) of the path, with its weight F per A -> B event (B side: per B -> A event; the sum of the two is
    the equilibrium path measure, inftools equilibrium_profile). The weights are trajectory weights, independent of the
    order parameter, so the hops replay under any later lambda. The hops are cached in the run directory
    (rpe_hops_<side>.npz; the RPE solve itself is cheap). {} if the run has no B-reaching cycle yet (no weights)."""
    import contextlib, io
    from inftools.istar import rpe as R
    from inftools.istar.reading import calculate_infretis_weights
    from loop.backends.infretis_backend import order_h5
    data, toml = os.path.join(workdir, 'infretis_data.txt'), os.path.join(workdir, 'infretis.toml')
    if not (os.path.isfile(data) and os.path.isfile(toml)):
        return {}
    out = {}
    with contextlib.redirect_stdout(io.StringIO()):
        n_rows = sum(1 for ln in open(data) if ln.strip() and not ln.startswith('#'))
        wr = calculate_infretis_weights(data, toml, nskip=int(burn_in * n_rows))
        for side in ('A', 'B'):
            try:
                hops = R.extract_hops(wr, load_dir=os.path.join(workdir, 'load'), h5_file=order_h5(workdir),
                                      cache_file=os.path.join(workdir, f'rpe_hops_{side}.npz'), side=side)
                h = R.solve_rpe(wr, hops).hops
            except Exception as e:                       # noqa: BLE001  a run without a usable RPE: no weights
                common.say(f'rpe: {workdir} side {side}: no weights ({type(e).__name__}: {e})', log=log)
                return {}
            F = np.asarray(h['F'], float)
            ok = np.flatnonzero(np.isfinite(F) & (F > 0) & (h['a'] >= 0))
            for i in ok:
                out.setdefault(int(h['pnr'][i]), []).append((int(h['s'][i]), int(h['e'][i]), float(F[i])))
    return out


def pass0_combo(pool, cfg=None):
    """Pass 0's joint path weights: ([(Pool, pass, pass_0 dir)] of the infinit iterations, combo) with combo =
    dict(W={pnr: weights over the combined ensembles}, lv=combined interfaces) from infretis' combination of all the
    iterations (paths it dropped weigh 0): [interfaces] pass0_combo = the combined table (<name>.txt, interfaces in
    <name>.toml; relative to the repository or absolute; OAH-G5: runs/g5_tis/loop/pass0/combo_all.txt), else the last
    combo_<n>.txt / .toml of the pass_0 directory (Z). None when there is none."""
    import glob, re, tomllib
    src = [(pool, k, pool.meta(k).get('workdir')) for k in pool.passes() if pool.meta(k).get('kind') == 'infinit']
    if not src or not src[-1][2]:
        return None
    n_last = int((cfg or {}).get('pass0_combo_iters', 0) or 0)    # only the last n iterations' paths (0 = all)
    if n_last > 0:
        src = src[-n_last:]
    f = (cfg or {}).get('pass0_combo')
    if f:
        f = f if os.path.isabs(f) else os.path.join(common.REPO, f)
        file = f if os.path.isfile(f) else None
    else:
        files = sorted(glob.glob(os.path.join(src[-1][2], 'combo_*.txt')),
                       key=lambda x: int(re.findall(r'combo_(\d+)', x)[0]) if re.findall(r'combo_(\d+)', x) else -1)
        file = files[-1] if files else None
    if file is None or not os.path.isfile(file.replace('.txt', '.toml')):
        return None
    with open(file.replace('.txt', '.toml'), 'rb') as fh:
        lv = [float(v) for v in tomllib.load(fh)['simulation']['interfaces']]
    W = {}
    with open(file) as fh:
        for line in fh:
            c = line.split()
            if line.startswith('#') or len(c) < 4:
                continue
            n = (len(c) - 3) // 2
            W[int(c[0])] = np.array([0.0 if x.startswith('-') else float(x) for x in c[3:3 + n]])
    combo = dict(W=W, lv=lv, file=file)
    if (cfg or {}).get('passage_weights') == 'wham' or (cfg or {}).get('pass0_wham'):
        combo['WJ'] = wham_path_weights(file)
    return src, combo


def wham_path_weights(file):
    """{path number: joint weight} of the combined table `file` (<name>.txt + <name>.toml): infretis' WHAM over all
    the iterations' ensembles (inft get_path_weights, what infinit runs on its combo files), the weights of the paths in
    the natural ensemble of excursions from A (they sum to 1; the crossing probability is their max_op distribution).
    Paths the table dropped are absent."""
    import tempfile
    from inftools.tistools.path_weights import get_path_weights
    with tempfile.TemporaryDirectory() as td:
        get_path_weights(toml=file.replace('.txt', '.toml'), data=file, nskip=0, outP=os.path.join(td, 'p.txt'),
                         out=os.path.join(td, 'w.txt'), overw=True)
        out = {}
        for line in open(os.path.join(td, 'w.txt')):
            c = line.split()
            if line.startswith('#') or len(c) < 3:
                continue
            out[int(c[0])] = float(c[2])
    return out


def build_exit_data(sources, model, cfg, extra=(), extra_long_dirs=(), state_cv=0, combo=None, **kw):
    """ExitData from `sources` ([(Pool, pass, run dir)], `history_sources`): the stored paths of those passes replayed
    under `model` (their CVs are stored, so any earlier lambda works), the long moves of their run directories and of
    `extra_long_dirs`, and `extra` [(lam, s, w)] more stored paths (a run the pool does not hold)."""
    lams, groups, long_dirs = [], [], list(extra_long_dirs)
    pn_series = []
    rpe = cfg.get('passage_weights') == 'rpe'
    seen_pnr = set()
    for P, k, wd in sources:
        m = P.meta(k)
        with np.load(P.path(k), allow_pickle=False) as z:
            n, cv, W = z['raw_n'], z['raw_cv'].astype(float), np.asarray(z['raw_W'], float)
            pnr = np.asarray(z['raw_pnr'], np.int64) if 'raw_pnr' in z.files else None
        if combo is not None and m.get('kind') == 'infinit' and pnr is not None:
            # a path that stayed active across infinit iterations is stored once per iteration: keep its first copy
            keep = np.array([int(pn) not in seen_pnr for pn in pnr])
            seen_pnr.update(int(pn) for pn in pnr)
            if not keep.all():
                off0 = np.r_[0, np.cumsum(n)]
                idx = np.flatnonzero(keep)
                cv = np.concatenate([cv[off0[i]:off0[i + 1]] for i in idx]) if len(idx) else cv[:0]
                n, pnr, W = n[idx], pnr[idx], W[idx]
        if wd:
            long_dirs.append(wd)
        hw = rpe_hop_weights(wd, float(cfg.get('levels_burn_in', 0.1))) if (rpe and wd and pnr is not None) else {}
        if not len(n) or W.ndim != 2:
            continue
        lam_new = np.asarray(model(cv[:, 1:]), float)
        lam_old = cv[:, 0]
        lv = [float(v) for v in m['interfaces']]
        if combo is not None and m.get('kind') == 'infinit' and pnr is not None:   # pass 0: the combo file's weights
            lv = list(combo['lv'])
            W = np.zeros((len(n), len(lv)))
            for i, pn in enumerate(pnr):
                r = combo['W'].get(int(pn))
                if r is not None:
                    W[i, :min(len(r), W.shape[1])] = r[:W.shape[1]]
        mids = [None] * W.shape[1]
        for f in range(2, min(len(lv), W.shape[1])):         # staple ensemble f: middle interface lv[f - 1]
            d = np.abs(lam_old - lv[f - 1])
            near = np.argpartition(d, min(60, len(d) - 1))[:60]
            mids[f] = float(np.median(lam_new[near]))
            if combo is not None and m.get('kind') == 'infinit' and not (W[:, f] > 0).any():
                mids[f] = None       # an ensemble this iteration did not have (its interfaces are a subset of the combined set)
        a = len(lams)
        off = np.r_[0, np.cumsum(n)]
        # t_free: the first frame at which the path has crossed (been on both sides of) the middle interface of every
        # ensemble it holds weight in, in the lambda and interfaces it was sampled with (column 1 = [0+], middle
        # lambda_A; column f >= 2 = staple ensemble f, middle lv[f - 1]). Its selection is on those crossings, so
        # only later crossings have an unconditioned future (dp2.free_frames)
        omid = [None, lv[0]] + [lv[f - 1] if f - 1 < len(lv) else None for f in range(2, W.shape[1])]
        t_free = np.zeros(len(n), np.int64)
        for i in range(len(n)):
            if not (W[i].max() > 0 and n[i] >= 2):
                W[i] = 0.0
            lams.append(lam_new[off[i]:off[i + 1]])
            pn_series.append(int(pnr[i]) if pnr is not None else -1)
            x = lam_old[off[i]:off[i + 1]]
            for f in range(1, W.shape[1]):
                if W[i, f] > 0 and omid[f] is not None and len(x):
                    below = x < omid[f]
                    other = np.flatnonzero(~below) if below[0] else np.flatnonzero(below)
                    t_free[i] = max(t_free[i], int(other[0]) if len(other) else len(x))
        g = dict(a=a, b=len(lams), W=W, mids=mids, t_free=t_free)
        if hw:
            g['rpe'] = [hw.get(int(pnr[i]), []) for i in range(len(n))]
        groups.append(g)
    for lam, s_, w_ in extra:
        lams.append(np.asarray(lam, float))
        pn_series.append(-1)
    n_stored = len(lams)
    gate_extra = []
    seen = set()
    for d in long_dirs:
        if d in seen:
            continue
        seen.add(d)
        for lam, s_, w_ in long_moves(d, model, state_cv=state_cv, min_len=int(cfg.get('duration_min_len', 2000))):
            lams.append(lam)
            gate_extra.append((lam, s_, 1.0))
    ed = ExitData(lams, n_stored=n_stored, groups=groups, gate_extra=gate_extra, **kw)
    if combo is not None and combo.get('WJ') is not None:
        ed.wj = np.array([combo['WJ'].get(pn, 0.0) for pn in pn_series] + [0.0] * (len(lams) - len(pn_series)), float)
    if rpe:
        _attach_rpe(ed)
    return ed


def _attach_rpe(ed):
    """ed.rpe_w (per frame of ed.lam: the summed RPE weight of the hops that hold it, 0 elsewhere) and ed.rpe_run (per
    frame: the index of its run among the groups with weights, -1 elsewhere), from the groups' 'rpe' hop lists."""
    w = np.zeros(len(ed.lam))
    run = np.full(len(ed.lam), -1, np.int32)
    starts = np.r_[0, np.cumsum([len(x) + 1 for x in ed.lams])[:-1]]
    gi = 0
    for g in ed.groups:
        if not g.get('rpe'):
            continue
        for j, hops in enumerate(g['rpe']):
            i = g['a'] + j
            s0, n_i = starts[i], len(ed.lams[i])
            for s, e, F in hops:
                s, e = max(0, s), min(e, n_i)
                if e > s:
                    w[s0 + s:s0 + e] += F
                    run[s0 + s:s0 + e] = gi
        gi += 1
    ed.rpe_w, ed.rpe_run, ed.rpe_runs = w, run, gi


def duration_splits(model, paths, placed, cfg, mode, log=None, dpaths=None, max_moves=None, n_cand=30):
    """Split windows whose moves take too long ([interfaces] duration_budget, frames; 0 = off). A window
    (lambda_{i-1}, lambda_{i+1}) is too long when the duration_q (default 0.9) quantile of `window_exit` on `dpaths`
    (the last run's own paths plus its long unfinished moves, `long_moves`) exceeds the budget. The committor is flat in
    a metastable basin, so the dp (p from q ratios) places nothing there and a move started inside waits for the
    basin's escape (OAH-G5 2026-12-10: lambda confined to 1.941-1.945 for 20000-70000 frames); interfaces inside the
    band are crossed within a few frames, so the escape becomes a chain of short staple paths (offline replay on the
    stuck moves: 0.0005-0.001 spacing gives 90% exits <= 40-325 frames).

    The worst window first: candidates at quantiles of the frames' lambda inside each of its two pairs (lambda is very
    non-uniform there), the one with the shortest summed exit time of the windows it replaces is taken if that sum drops
    by duration_gain (default 0.1) and the candidate passes the dp gate (gap >= c_low x delta, the local per-frame step, which is small
    inside a basin) with the empty-region limit relaxed to duration_max_empty (default max_empty): a narrow window costs
    NSG rejections only where lambda jumps it in one frame, which the gap rule keeps rare. The q-ratio checks (p_max)
    do not apply: q is flat there by definition."""
    budget = float(cfg.get('duration_budget', 0) or 0)
    if budget <= 0 or not dpaths:
        return placed
    qd = float(cfg.get('duration_q', 0.9))
    gain = float(cfg.get('duration_gain', 0.1))            # summed exit time of the replaced windows must drop by this
    max_moves = int(cfg.get('duration_max_moves', 40)) if max_moves is None else max_moves
    margin = float(cfg.get('place_margin', 1.25))
    max_empty = float(cfg.get('duration_max_empty', cfg.get('max_empty', cfg.get('eps', 0.01))))
    gate = dict(cfg, eps=float(cfg.get('eps', 0.01)) / margin, c=float(cfg.get('c', 1.0)) * margin,
                n_a=float(cfg.get('n_a', 3)) * margin, max_empty=max_empty,
                # no minimum-frames test (n_sh 0): only the empty fraction is capped (duration_max_empty). A short
                # region only costs some rejected moves. With n_sh 1 the q05 test refused every window with >= 5%
                # empty excursions whatever max_empty was (OAH-G5 pass 2, 2026-12-10: the split at 1.180 was refused
                # at p_empty 0.10; at n_sh 3.75 every split of the lambda ~1.76 basin was refused)
                n_sh=0.0, gap_if_unmeasured=_place_gap_waived(cfg))
    gate.update(_place_limits(cfg, margin))
    if cfg.get('method', 'plan') == 'dp':
        gate['c'] = gate['c_low']
    # duration_gap_waive_min_cross: the gap rule (a stand-in for skips: c x the q95 crossing step) yields to the
    # skip rate itself where that is measured on at least this many crossings and <= duration_gap_waive_skip (default
    # the gate's skip_eps). OAH-G5 pass 3 (2026-12-11): a lambda plateau 6e-4 wide with steep walls (q95 crossing
    # step 2e-3 - 3e-2, so the rule asked for 5e-4 - 6e-3 gaps) took two interfaces 4.5e-4 apart, skip rates <= 10%
    # on 23000-28000 crossings each, q90 exit 26000 -> 164 frames; the rule refused them
    wmin = cfg.get('duration_gap_waive_min_cross')
    if wmin:
        gate['gap_waive_min_cross'] = int(wmin)
        gate['gap_waive_skip'] = float(cfg.get('duration_gap_waive_skip', gate.get('skip_eps', 0.01)))
    if isinstance(dpaths, ExitData):
        lam_all = dpaths
        allp = list(paths) + dpaths.gate_extra
    else:
        allp = list(paths) + list(dpaths)                 # the gate measures steps and regions on both
        lam_all = _exit_series(dpaths)
    steps = _steps(allp)
    lv = [float(v) for v in placed['interfaces']]

    def windows(lv_):
        return {e: window_exit(lam_all, L, R, qd) for e, L, M, R in ensembles_of(lv_, mode) if e >= 2}

    before = windows(lv)
    sweep = bool(cfg.get('duration_sweep', True))
    n_grid = int(cfg.get('duration_sweep_grid', 80))
    moves, tried = [], set()
    for _ in range(2 * max_moves):
        w = windows(lv)
        long_ = sorted([e for e, v in w.items() if np.isfinite(v[0]) and v[0] > budget and lv[e - 1] not in tried],
                       key=lambda e: -w[e][0])
        if not long_:
            break
        e = long_[0]
        k = e - 1                                           # middle interface of ensemble e
        cands = []
        for j in (k - 1, k):
            if j < 0 or j + 1 > len(lv) - 1:
                continue
            inside = _frames_inside(lam_all, lv[j], lv[j + 1])
            if len(inside) < 50:
                continue
            for lc in np.unique(np.quantile(inside, np.linspace(0.02, 0.98, n_cand))):
                lc = float(lc)
                if not lv[j] < lc < lv[j + 1]:
                    continue
                trial = lv[:j + 1] + [lc] + lv[j + 1:]
                # the split replaces the windows centred on lv[j] and lv[j + 1] (ensembles j + 1, j + 2) by three
                # (j + 1 .. j + 3). Judged on their summed exit time, not on the longest one: inside a basin one split
                # leaves the window centred on the new interface spanning the band (as long as before), and only the
                # next splits shorten it; the max never drops, the sum does (verify_1 replay 2026-12-10)
                old = [w[e2][0] for e2 in (j + 1, j + 2) if 2 <= e2 <= len(lv) - 1 and np.isfinite(w[e2][0])]
                new = [window_exit(lam_all, trial[e2 - 2], trial[e2], qd)[0]
                       for e2 in (j + 1, j + 2, j + 3) if 2 <= e2 <= len(trial) - 1]
                new = [v for v in new if np.isfinite(v)]
                if not old or not new:
                    continue
                cands.append((sum(new) / sum(old), lc, j, trial, sum(old), max(new), sum(new)))
        cands.sort(key=lambda c_: c_[0])                    # relative drop: the two pairs replace different windows
        done, refused = False, []
        for ratio, lc, j, trial, cost0, worst, cost in cands:
            if ratio > 1 - gain:
                break                                       # ranked: no later candidate gains enough
            good, why = _local_check(allp, steps, trial, j + 1, gate, mode)
            if good:
                moves.append(dict(kind='split', lam=lc, ensemble=e, frames=w[e][0], after=worst,
                                  cost=(cost0, cost)))
                lv, done = trial, True
                break
            refused.append(f'{lc:.5f}: {why}')
        if not done and sweep and 1 <= k <= len(lv) - 2:
            new_lv, added = _duration_sweep(lam_all, lv, k, budget, qd, allp, steps, gate, mode, n_grid=n_grid,
                                            w_int=float(cfg.get('duration_interface_cost', 0.1)),
                                            keep_middle=bool(cfg.get('duration_sweep_keep_middle', True)),
                                            uniform=float(cfg.get('duration_sweep_uniform', 0.0)))
            if added:
                old = sum(w[e2][0] for e2 in (e - 1, e, e + 1) if e2 in w and np.isfinite(w[e2][0]))
                w2 = windows(new_lv)
                ks = [i_ for i_, v in enumerate(new_lv) if lv[k - 1] <= v <= lv[k + 1]]   # window edges and the sweep
                cen = [i_ for i_ in range(ks[0], ks[-1] + 1) if i_ + 1 in w2 and np.isfinite(w2[i_ + 1][0])]
                new = [w2[i_ + 1][0] for i_ in cen]
                # accepted when the longest window drops by duration_gain, or, when part of the range cannot be
                # brought under the budget (a trap narrower than the gap rule allows), when no window gets longer than
                # before and the frames over budget drop: the interfaces that do shorten windows are kept and the rest
                # is reported as unsplittable (the re-check then flags it: only a better lambda fixes it)
                exc_old = sum(max(0.0, w[e2][0] - budget) for e2 in (e - 1, e, e + 1)
                              if e2 in w and np.isfinite(w[e2][0]))
                exc_new = sum(max(0.0, v - budget) for v in new)
                accept = bool(new) and (max(new) < w[e][0] * (1 - gain)
                                        or (max(new) <= w[e][0] and exc_new < exc_old))
                if accept:
                    unsplit = []
                    for i_ in cen:
                        if w2[i_ + 1][0] > budget:
                            st_ = crossing_stats(steps, new_lv[i_])
                            unsplit.append((new_lv[i_], w2[i_ + 1][0], float(gate.get('c', 1.0)) * st_['delta']))
                    moves.append(dict(kind='sweep', lam=added[0], ensemble=e, frames=w[e][0], after=max(new),
                                      added=added, cost=(old, sum(new)), unsplit=unsplit))
                    lv, done = new_lv, True
                    for v in added:                         # one move per interface (duration_max_moves)
                        moves.append(dict(kind='swept', lam=v))
        if not done:
            tried.add(lv[k])
            moves.append(dict(kind='skip', lam=cands[0][1] if cands else np.nan, ensemble=e, frames=w[e][0],
                              after=cands[0][5] if cands else np.nan, refused=refused[:3], n_refused=len(refused)))
        if sum(m_['kind'] in ('split', 'swept') for m_ in moves) >= max_moves:
            break
    after = windows(lv)
    if log:
        f_ = float(cfg.get('frame_ps') or 1.0)                # move durations in ps when frame_ps is known
        desc = []
        for m_ in moves:
            if m_['kind'] == 'swept':
                continue
            if m_['kind'] == 'sweep':
                desc.append(f'sweep {[round(v, 5) for v in m_["added"]]} (ens {m_["ensemble"]}: q{int(100 * qd)} '
                            f'{m_["frames"] * f_:.0f} -> max {m_["after"] * f_:.0f})'
                            + (' [unsplittable: ' + '; '.join(f'window at {c_:.4f} q{int(100 * qd)} {t_ * f_:.0f}, '
                                                              f'min gap {g_:.4f}' for c_, t_, g_ in m_['unsplit']) + ']'
                               if m_.get('unsplit') else ''))
                continue
            d_ = (f'{m_["kind"]} {m_["lam"]:.5f} (ens {m_["ensemble"]}: q{int(100 * qd)} {m_["frames"] * f_:.0f} -> '
                  f'{m_["after"] * f_:.0f})')
            if m_['kind'] == 'skip':
                d_ += (f' [gate refused {m_["n_refused"]}: ' + '; '.join(m_['refused']) + ']') if m_.get('n_refused') \
                    else ' [no candidate gains]'
            desc.append(d_)
        fps = cfg.get('frame_ps')
        if fps:                                             # report in simulated time
            budget_txt = f'{budget * fps:.0f} ps = {budget:.0f} frames'
            before = {e_: (v[0] * fps,) + tuple(v[1:]) for e_, v in before.items()}
            after_ps = {e_: (v[0] * fps,) + tuple(v[1:]) for e_, v in after.items()}
        else:
            budget_txt, after_ps = f'{budget:.0f} frames', after
        common.say(f'placement (move durations{" (ps)" if fps else ""}, budget {budget_txt} at q{int(100 * qd)}, {len(dpaths)} series): '
                   f'{desc}; q{int(100 * qd)} exit frames per window before '
                   f'{[None if not np.isfinite(v[0]) else int(v[0]) for v in before.values()]}, after '
                   f'{[None if not np.isfinite(v[0]) else int(v[0]) for v in after_ps.values()]}', log=log)
    fcfg = dict(cfg, max_empty=max_empty)
    if wmin:
        fcfg.update(gap_waive_min_cross=gate['gap_waive_min_cross'], gap_waive_skip=gate['gap_waive_skip'])
    # with the measured-skip waiver the check reads the data the waiver was granted on (stored paths + long moves: a trap
    # shows up mostly in the long moves; OAH-G5 pass 2 replay, 2026-12-11: on the stored paths alone the final check
    # failed the gap of the split at 1.87845 and the repair removed it, leaving a 1600 ps window)
    out = dict(placed, interfaces=lv, check=check(allp if wmin else paths, lv, fcfg, mode),
               exit_frames={int(e): v[0] for e, v in after.items()})
    out['refilled'] = list(placed.get('refilled', [])) + [m_ for m_ in moves if m_['kind'] in ('split', 'swept')]
    return out


def _duration_sweep(lam_all, lv, k, budget, qd, allp, steps, gate, mode, n_grid=80, max_redo=10, w_int=0.1,
                    keep_middle=True, uniform=0.0):
    """Fallback of duration_splits when no single split of window k (lv[k-1], lv[k+1]) gains. A metastable band (or
    a trap: lambda stuck at one value) that lies inside one pair stays inside the window a single new interface
    creates (that window is the pair), so the greedy test never passes; it takes >= 2 interfaces placed together
    (OAH-G5 pass 1, 2026-12-10: lambda held at 1.882 +- 0.001 for up to 23000 frames inside the pair (1.816, 2.0);
    every single split >= 18000 frames, and every window containing 1.882 wider than ~0.002 stays long).
    Fills (lv[k-1], lv[k+1]) anew: a dp over grid points (quantiles of the frames' lambda inside, dense where lambda
    lingers; lv[k] is kept) for the fewest interfaces such that every window (lambda_{i-1}, lambda_{i+1}) centred on
    lv[k-1] .. lv[k+1] exits within the budget: the dp minimises the frames over budget summed over those windows
    plus w_int x budget per added interface (an interface must save that many frames), so where the budget cannot
    be met (a trap narrower than the gap rule allows) it still keeps the interfaces that shorten windows; counting
    the windows over budget instead kept none there (adding interfaces only adds windows). Added interfaces the gate (_local_check) refuses leave the grid and the dp is redone.
    Returns (new lv, the interfaces added)."""
    L, R = lv[k - 1], lv[k + 1]
    inside = _frames_inside(lam_all, L, R)
    if len(inside) < 50:
        return lv, []
    # keep_middle = False: lv[k] may move or go (OAH-G5 pass 3, 2026-12-11: lv[k] at the centre of a lambda plateau 6e-4
    # wide forced both neighbours >= 3e-4 away, i.e. onto the plateau's steep walls where the gap rule needs 1e-3-6e-3,
    # so the only windows the dp could form around it spanned the plateau: q90 11700-12800 frames). uniform: the
    # fraction of grid points spaced evenly over (L, R) instead of at frame quantiles (a plateau holding 70% of the
    # frames took 57 of 80 quantile points at 1.7e-5 spacing, none between 1.874 and 1.880)
    fixed = {L, lv[k], R} if keep_middle else {L, R}
    n_u = int(round(n_grid * float(uniform)))
    qs = np.quantile(inside, np.linspace(0.01, 0.99, max(n_grid - n_u, 2)))
    us = np.linspace(L, R, n_u + 2)[1:-1] if n_u else []
    grid = sorted({float(g) for g in list(qs) + list(us) if L < g < R} | {lv[k]})
    head = [lv[k - 2]] if k >= 2 else []                    # left neighbour of L (the window centred on L)
    tail = [lv[k + 2]] if k + 2 <= len(lv) - 1 and k + 1 < len(lv) - 1 else []   # right neighbour of R
    banned = set()
    for _ in range(max_redo):
        nodes = head + [L] + [g for g in grid if g not in banned] + [R] + tail
        n = len(nodes)
        i_l, i_r = len(head), n - 1 - len(tail)
        cache = {}

        def over(a, c):                                     # frames over budget of the window (nodes[a], nodes[c])
            if (a, c) not in cache:
                q9 = window_exit(lam_all, nodes[a], nodes[c], qd)[0]
                cache[(a, c)] = max(0.0, q9 - budget) if np.isfinite(q9) else 0.0
            return cache[(a, c)]

        mand = [i_ for i_ in range(i_l, i_r + 1) if nodes[i_] in fixed]
        # the gate's gap rule inside the dp: neighbours >= c x delta (q95 |d lambda| of the crossings) of each node
        # (the per-point redo alone did not converge: the dp kept taking the 2e-4-spaced quantiles inside a trap)
        cg = float(gate.get('c', 1.0))
        dmin = []
        for v in nodes:
            st_ = crossing_stats(steps, v)
            dmin.append(cg * st_['delta'] if np.isfinite(st_['delta']) else 0.0)
        skip_ok = _skip_table(steps, nodes, gate) if gate.get('gap_waive_min_cross') else None
        best = {}                                           # (a, b) -> (cost, predecessor state)
        start = (i_l - 1, i_l) if head else (None, i_l)
        best[start] = (0.0, None)
        frontier = [start]
        done_states = []
        while frontier:                                     # states advance strictly in b: process by b
            frontier.sort(key=lambda t: t[1])
            st_ = frontier.pop(0)
            cost0, _ = best[st_]
            a, b = st_
            if b == i_r:
                done_states.append(st_)
                continue
            nxt_m = min(m for m in mand if m > b)
            for c in range(b + 1, nxt_m + 1):
                if nodes[c] - nodes[b] < max(dmin[b], dmin[c]) and not (nodes[b] in fixed and nodes[c] in fixed) \
                        and not (skip_ok is not None and skip_ok(b, c)):
                    continue
                cost = cost0 + (0.0 if a is None else over(a, c)) + (0.0 if nodes[c] in fixed else w_int * budget)
                key = (b, c)
                if key not in best or cost < best[key][0]:
                    if key not in best:
                        frontier.append(key)
                    best[key] = (cost, st_)
        if not done_states:
            return lv, []

        def final(st_):
            a, b = st_
            return best[st_][0] + (over(a, n - 1) if tail and a is not None else 0.0)
        end = min(done_states, key=final)
        seq, st_ = [], end
        while st_ is not None:
            seq.append(st_[1])
            st_ = best[st_][1]
        seq = sorted(set(seq))
        filled = [nodes[i_] for i_ in seq if i_l <= i_ <= i_r]
        new_lv = list(lv[:k - 1]) + filled + list(lv[k + 2:])
        added = [v for v in filled if v not in fixed]
        refused = [v for v in added if not _local_check(allp, steps, new_lv, new_lv.index(v), gate, mode)[0]]
        if not refused:
            return new_lv, added
        banned |= set(refused)
    return lv, []


def _skip_table(steps, nodes, gate):
    """ok(b, c) for node indices b < c: the up-crossings of nodes[b] that jump past nodes[c] and the down-crossings of
    nodes[c] that jump below nodes[b] are each measured on >= gate['gap_waive_min_cross'] crossings and their
    (weighted) fraction is <= gate['gap_waive_skip'] (crossing_stats' skip_up / skip_dn for that pair)."""
    a, b_, sb, w = steps
    nmin, smax = int(gate['gap_waive_min_cross']), float(gate['gap_waive_skip'])
    up_end, up_cw, dn_end, dn_cw = [], [], [], []
    for v in nodes:
        up = (a < v) & (b_ >= v)
        dn = (a >= v) & (b_ < v)
        o = np.argsort(b_[up]); up_end.append(b_[up][o]); up_cw.append(np.r_[0.0, np.cumsum(w[up][o])])
        o = np.argsort(b_[dn]); dn_end.append(b_[dn][o]); dn_cw.append(np.r_[0.0, np.cumsum(w[dn][o])])

    def ok(bi, ci):
        lo, hi = nodes[bi], nodes[ci]
        if len(up_end[bi]) < nmin or len(dn_end[ci]) < nmin:
            return False
        tu = up_cw[bi][-1]
        s_up = (tu - up_cw[bi][np.searchsorted(up_end[bi], hi, side='left')]) / tu      # ends >= hi
        td = dn_cw[ci][-1]
        s_dn = dn_cw[ci][np.searchsorted(dn_end[ci], lo, side='left')] / td               # ends < lo
        return s_up <= smax and s_dn <= smax
    return ok


def worst_ratio(model, paths, interfaces, steps=None):
    """The largest crossing-probability ratio (`q_ratio` of the model's h) between neighbouring interfaces of a set,
    the end pairs from the effective state levels (`state_levels`) as refill measures them, or, where the stored
    paths do not cross a state boundary, the forward ratio (B end: 1 / h of the last interface). Returns (ratio,
    pair)."""
    steps = _steps(paths) if steps is None else steps
    lv = [float(v) for v in interfaces]
    h = np.clip(model.h_of_lambda(np.asarray(lv)), 1e-9, 1 - 1e-9)
    h_a, h_b = state_levels(model, steps, lv[0], lv[-1])
    r = [q_ratio(h[i], h[i + 1]) for i in range(1, len(lv) - 2)]       # inner pairs
    # end pairs: from the effective state levels where the paths cross the state boundary; without such crossings
    # (state_levels falls back to 0 / 1, e.g. pass-0 paths never come back below lambda_B) the forward measure
    # instead: from the last interface B is reached with probability h, from A the first is crossed with ~1 - h
    if len(lv) > 2:
        ra = q_ratio(h_a, h[1]) if h_a > 0 else 1.0 / max(1.0 - h[1], 1e-9)
        rb = q_ratio(h[-2], h_b) if h_b < 1 else 1.0 / max(h[-2], 1e-9)
        r = [ra] + r + [rb]
    else:
        r = [1.0 / 1e-9]
    i = int(np.argmax(r))
    return float(r[i]), (lv[i], lv[i + 1])


def refill(model, paths, placed, gate, mode, R=10.0, n_cand=40, steps=None, max_add=10):
    """Re-insert interfaces where thinning left a pair of neighbours more than R apart in crossing probability
    (`q_ratio` of h = model.h_of_lambda; for the pairs touching a state the effective state level of
    `state_levels`, since h(lambda_A) = 0 would make every first pair look infinitely wide). For the worst such pair, `n_cand` candidates equally spaced in
    logit h between the two are tried, best split first (the smallest larger sub-ratio); the first that passes
    the given limits (`_local_check`, then the full `check` including the turns)
    is kept. Repeats until no pair over R can be split or `max_add` interfaces were added. `place` passes its
    margined limits, so a refilled interface has the same hysteresis protection as a kept one.

    Why: placement drops every planned level whose window holds too few frames, and with the margin it can empty
    a whole stretch (Z: one ensemble spanning q = 0.007 -> 0.645 after the ridge levels were removed). Where the
    dynamics cross the committor too fast for any interface (the ridge, ~10 MD steps for q 0.01 -> 0.2) no
    candidate passes and the pair stays as it is; the number of frames between two committor levels does not
    depend on how lambda labels them, so this is a sampler-resolution limit, not a lambda defect. Refilled
    interfaces meet the gate exactly, without hysteresis margin: the loop's re-check on the next pass's own
    paths (or freeze's verification rounds) decides whether they survive."""
    steps = _steps(paths) if steps is None else steps
    lv = [float(v) for v in placed]
    added, tried = [], set()
    h_a, h_b = state_levels(model, steps, lv[0], lv[-1])
    lg = lambda p: np.log(p / (1 - p))
    while len(added) < max_add:
        h = np.clip(model.h_of_lambda(np.asarray(lv)), 1e-9, 1 - 1e-9)
        h[0], h[-1] = h_a, h_b                                # effective levels of the states (see above)
        ratios = [(q_ratio(h[i], h[i + 1]), i) for i in range(len(lv) - 1) if (lv[i], lv[i + 1]) not in tried]
        ratios = [(r, i) for r, i in ratios if r > R]
        if not ratios:
            break
        r0, i = max(ratios)
        ha, hb = h[i], h[i + 1]
        hc = 1 / (1 + np.exp(-np.linspace(lg(ha), lg(hb), n_cand + 2)[1:-1]))
        cand = sorted(((max(q_ratio(ha, x), q_ratio(x, hb)), float(x)) for x in hc))
        lam_c = model.scale(np.array([x for _, x in cand]))
        ok = False
        for (sub, x), lc in zip(cand, lam_c):
            lc = float(lc)
            if not lv[i] < lc < lv[i + 1]:
                continue
            trial = lv[:i + 1] + [lc] + lv[i + 1:]
            good, _ = _local_check(paths, steps, trial, i + 1, gate, mode)
            if good and check(paths, trial, gate, mode)['ok']:
                added.append(dict(lam=lc, q=x, between=(lv[i], lv[i + 1]), ratio_before=r0, ratio_after=sub))
                lv, ok = trial, True
                break
        if not ok:
            tried.add((lv[i], lv[i + 1]))
    return lv, added


def health_table(res, pred_median=None):
    """Markdown table of the per-interface and per-ensemble checks."""
    lines = ['| k | lambda_k | up / down crossings | skip up | skip down | skip2 up | skip2 down | gap/delta | dist A | dist B | note |',
             '|---|---|---|---|---|---|---|---|---|---|---|']
    for r in res['rows']:
        lines.append(f'| {r["k"]} | {r["lam"]:.4f} | {r["n_up"]} / {r["n_dn"]} | {_f(r["skip_up"])} | {_f(r["skip_dn"])} | '
                     f'{_f(r.get("skip2_up", np.nan))} | {_f(r.get("skip2_dn", np.nan))} | '
                     f'{_f(r["gap_up"], 2)} | {_f(r.get("dist_a", np.nan), 1)} | {_f(r.get("dist_b", np.nan), 1)} | '
                     f'{"unverified" if r["unverified"] else ""} |')
    lines += ['', '| ensemble | window (L, M, R) | excursions | P(empty region) | 5% frames inside |',
              '|---|---|---|---|---|']
    for e in res['ensembles']:
        lines.append(f'| {e["e"]} | ({e["L"]:.4f}, {e["M"]:.4f}, {e["R"]:.4f}) | {e["n_excursions"]} | {_f(e["p_empty"])} | {_f(e["q05_frames"], 0)} |')
    lines.append(f'\nsingle-step turns: {_f(res["turns"]["single_step"])} of {res["turns"]["n_turns"]:.0f}; '
                 f'bandwidth (90% of paths span <= this many ensembles): {_f(res.get("bandwidth", np.nan), 0)}; '
                 f'failures: {res["fails"] if res["fails"] else "none"}'
                 + (f'; reported only: {res["notes"]}' if res.get('notes') else ''))
    return '\n'.join(lines)


def _f(x, nd=3):
    return '–' if x is None or not np.isfinite(x) else f'{x:.{nd}f}'


def empty_shooting_regions(raw, interfaces, mode):
    """Per ensemble column: accepted paths (W > 0 there) and how many of them have no shooting region, by the
    sampler's own definition (infretis StaplePath.get_sh_region via infretis_data.staple_core for staples; the path
    interior for RETIS). Must be 0 in a production hand-off."""
    import infretis_data
    settings = {'interfaces': list(map(float, interfaces)), 'lambda_minus_one': None}
    W = np.asarray(raw['W'])
    out = {}
    for e in range(1, len(interfaces)):
        n = empty = 0
        for i, op in enumerate(raw['ops']):
            if W[i, e] <= 0:
                continue
            n += 1
            if mode == 'staple':
                mid = None
                for key in ('LMR', 'LML', 'RML', 'RMR'):
                    if key in raw['ptype'][i]:
                        mid = key
                gen = (int(raw['gen_ens'][i]), mid) if (mid and raw['gen_ens'][i] > -2) else None
                core = infretis_data.staple_core(np.asarray(op), settings, e, gen)
                if core is None or core[1] < core[0]:
                    empty += 1
            elif len(op) < 3:
                empty += 1
        out[e] = dict(n=n, empty=empty, fraction=empty / n if n else np.nan)
    return out

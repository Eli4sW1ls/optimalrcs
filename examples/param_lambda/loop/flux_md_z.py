#!/usr/bin/env python3
"""Brute-force split of the flux out of A on the z_br chain (overdamped Euler-Maruyama, gamma 10, kT 0.05, m 1,
dt 0.002, the Z force with gravity; A: y <= 0.05): the direct reference for loop.flux_split.

    python -m loop.flux_md_z [--walkers 16384] [--steps 200000] [--burn-in 2000] [--cpu]

Every walker alternates between visits to A (frames with y <= 0.05) and excursions (frames with y > 0.05, until the
next frame in A; the rare walker reaching B, y >= 0.85, is put back at the start in A and its excursion dropped).
Only visits and excursions that start after the burn-in and finish within the run are counted, so
1 / (mean visit + mean excursion) mirrors 1 / (tau[0-] + tau[0+]) of the staple MSM; it is biased high when the
walkers are too short for the longest excursions, so the flux itself is counted as exits from A per frame
(flux_per_frame; walkers that reach B restart in A, a negligible share).
Also printed: the share of excursions reaching y >= 0.13 (lambda_1 of the seed placement) and the mean length of
the excursions that do / do not. Errors from 16 groups of walkers.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from loop import env  # noqa: E402

sys.path.insert(0, os.path.join(env.EXAMPLES, 'figures_by_potential', '_shared', 'exact_committors'))
import exact_tools as E  # noqa: E402

A, B, L1, DT, GAMMA, KT = 0.05, 0.85, 0.13, 0.002, 10.0, 0.05
START = (0.02, 0.15)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--walkers', type=int, default=16384)
    ap.add_argument('--steps', type=int, default=200_000)
    ap.add_argument('--burn-in', type=int, default=20000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--cpu', action='store_true')
    a = ap.parse_args()
    try:
        if a.cpu:
            raise ImportError
        import cupy as xp
        rs = xp.random.RandomState(a.seed)
    except ImportError:
        xp = np
        rs = np.random.RandomState(a.seed)
    W, G = a.walkers, 16
    mu, sig = DT / GAMMA, np.sqrt(2 * KT * DT / GAMMA)
    y, x = xp.full(W, START[0]), xp.full(W, START[1])
    in_a = y <= A
    run = xp.zeros(W, xp.int64)            # frames in the current visit / excursion
    ok = xp.zeros(W, bool)                 # the current visit / excursion started after the burn-in
    high = xp.zeros(W, bool)               # the current excursion reached y >= L1
    grp = xp.arange(W) % G
    s = {k: xp.zeros(G) for k in ('nv', 'tv', 'ne', 'te', 'nh', 'th', 'nx', 'fr')}
    t0 = time.time()
    for step in range(-a.burn_in, a.steps):
        fy, fx = E.zpot_force(y, x, xp)
        y = y + mu * fy + sig * rs.standard_normal(W)
        x = x + mu * fx + sig * rs.standard_normal(W)
        new_a = y <= A
        to_b = y >= B
        run += 1
        high |= y >= L1
        end_v = in_a & ~new_a             # a visit to A ends (this frame starts an excursion)
        end_e = ~in_a & new_a             # an excursion ends
        if step >= 0:
            s['nx'] += xp.bincount(grp, weights=end_v.astype(float), minlength=G)   # every exit counts
            s['fr'] += xp.bincount(grp, weights=xp.ones(W), minlength=G)
            r1 = (run - 1).astype(float)
            m = (end_v & ok).astype(float)
            s['nv'] += xp.bincount(grp, weights=m, minlength=G)
            s['tv'] += xp.bincount(grp, weights=m * r1, minlength=G)
            m = (end_e & ok).astype(float)
            s['ne'] += xp.bincount(grp, weights=m, minlength=G)
            s['te'] += xp.bincount(grp, weights=m * r1, minlength=G)
            mh = m * high
            s['nh'] += xp.bincount(grp, weights=mh, minlength=G)
            s['th'] += xp.bincount(grp, weights=mh * r1, minlength=G)
        start = end_v | end_e
        run = xp.where(start, 1, run)
        ok = xp.where(start, step >= 0, ok)
        high = xp.where(start, y >= L1, high)
        if bool(to_b.any()):               # back to A; the excursion is not counted
            y = xp.where(to_b, START[0], y)
            x = xp.where(to_b, START[1], x)
            new_a = xp.where(to_b, True, new_a)
            run = xp.where(to_b, 1, run)
            ok = xp.where(to_b, False, ok)
        in_a = new_a
    g = {k: np.asarray(v.get() if hasattr(v, 'get') else v, float) for k, v in s.items()}

    def est(f):
        vals = np.array([f({k: v[i] for k, v in g.items()}) for i in range(G)])
        tot = f({k: v.sum() for k, v in g.items()})
        return float(tot), float(vals.std(ddof=1) / np.sqrt(G))

    tv = est(lambda d: d['tv'] / d['nv'])
    te = est(lambda d: d['te'] / d['ne'])
    fl = est(lambda d: 1 / (d['tv'] / d['nv'] + d['te'] / d['ne']))
    fx = est(lambda d: d['nx'] / d['fr'])
    ph = est(lambda d: d['nh'] / d['ne'])
    th = est(lambda d: d['th'] / d['nh'])
    tl = est(lambda d: (d['te'] - d['th']) / (d['ne'] - d['nh']))
    out = dict(walkers=W, steps=a.steps, tau_0minus=tv, tau_0plus=te, flux_per_frame=fx, flux_from_completed_cycles=fl, p_reach_013=ph,
               exc_len_reach_013=th, exc_len_return=tl, n_visits=int(g['nv'].sum()), n_exc=int(g['ne'].sum()),
               seconds=round(time.time() - t0))
    print(json.dumps(out))


if __name__ == '__main__':
    main()

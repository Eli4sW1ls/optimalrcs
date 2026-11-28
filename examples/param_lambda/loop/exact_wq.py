"""Exact committor and rate of the Wolfe-Quapp chain (loop/wq.py; ase_systems.wq2_br / wq22_br): the 2D
Euler-Maruyama chain s' = s + mu F(s) + sigma z (mu = dt / (m gamma), sigma^2 = 2 kT mu), A and B the circles,
checked every step. The harmonic dimensions do not couple, so the same committor holds for the 22D system.

Committor (as exact_tools.solve_brownian_2d, for circular states): with the smoothed field w = G_sigma * Q,
    Q(s') = 1_B(s') + 1_inside(s') w(s' + mu F(s')),        q(s) = w(s + mu F(s)) (s outside A, B)
holds exactly; w is smooth, Q jumps only on the two circles. w is solved on a grid of spacing h: Q on the grid uses
the exact area fractions of A and B per cell (supersampled), the Gaussian convolution is separable (cupy
gaussian_filter, mode 'nearest'), w(s + mu F) is a cubic spline lookup; matrix-free GMRES for w = T w + c.

Rate: GPU MD of the 2D chain (walkers from A), k_AB = n(A -> B) / (time with A as the last state visited).
Check: shooting from points along both channels against the grid committor.

    python -m loop.exact_wq solve [--h 0.01]     -> figures_by_potential/2d_wolfe_quapp/exact/q_exact_h<h>.npz
    python -m loop.exact_wq md [--walkers 131072 --steps 2000000]  -> .../exact/rate_md.json
    python -m loop.exact_wq shoot [--shots 4000]  -> .../exact/shooting_check.json
"""
import argparse
import json
import os
import time

import numpy as np

from loop import env, wq

OUT = os.path.join(env.EXAMPLES, 'figures_by_potential', '2d_wolfe_quapp', 'exact')
DT, GAMMA, KT, M = 0.05, 2.5, wq.KT, 1.0
MU = DT / (M * GAMMA)
SIGMA = np.sqrt(2 * KT * MU)
BOX = ((-2.2, 2.2), (-2.4, 2.4))                 # (x0, x1); U - U_min > 25 kT at every edge


def area_fractions(x0s, x1s, h, sub=8):
    """Fractions of each grid cell (centred on the grid points) inside A and inside B."""
    o = (np.arange(sub) + 0.5) / sub - 0.5
    fa = np.zeros((len(x0s), len(x1s)))
    fb = np.zeros_like(fa)
    X0, X1 = np.meshgrid(x0s, x1s, indexing='ij')
    for a in o:
        for b in o:
            fa += wq.in_a(X0 + a * h, X1 + b * h)
            fb += wq.in_b(X0 + a * h, X1 + b * h)
    return fa / sub ** 2, fb / sub ** 2


def solve(h=0.01, tol=1e-11, maxiter=200, restart=100):
    import cupy as cp
    from cupyx.scipy import ndimage
    from cupyx.scipy.sparse.linalg import gmres, LinearOperator
    x0s = np.arange(BOX[0][0], BOX[0][1] + h / 2, h)
    x1s = np.arange(BOX[1][0], BOX[1][1] + h / 2, h)
    shape = (len(x0s), len(x1s))
    fa, fb = area_fractions(x0s, x1s, h)
    X0, X1 = cp.meshgrid(cp.asarray(x0s), cp.asarray(x1s), indexing='ij')
    F0, F1 = wq.force2(X0, X1, cp)
    coords = cp.stack([((X0 + MU * F0) - x0s[0]) / h, ((X1 + MU * F1) - x1s[0]) / h]).reshape(2, -1)
    inside = cp.asarray(1 - fa - fb)
    fbc = cp.asarray(fb)
    sg = SIGMA / h

    def conv(f):
        return ndimage.gaussian_filter(f, sg, mode='nearest', truncate=6.0)

    def lookup(w):
        cf = ndimage.spline_filter(w.reshape(shape), order=3, mode='nearest')
        return ndimage.map_coordinates(cf, coords, order=3, mode='nearest', prefilter=False).reshape(shape)

    def T(w):
        return conv(inside * lookup(w)).ravel()

    c = conv(fbc).ravel()
    A = LinearOperator((c.size, c.size), matvec=lambda w: w - T(w), dtype=cp.float64)
    w0 = cp.asarray(wq.state_cv(X0, X1, cp).clip(0, 1)).ravel()
    t = time.time()
    try:
        w, info = gmres(A, c, x0=w0, rtol=tol, restart=restart, maxiter=maxiter)
    except TypeError:                                 # older cupy
        w, info = gmres(A, c, x0=w0, tol=tol, restart=restart, maxiter=maxiter)
    res = float(cp.linalg.norm(w - T(w) - c) / cp.linalg.norm(c))
    print(f'grid {shape} (h {h}, sigma/h {sg:.1f}): gmres info {info}, residual {res:.2e}, {time.time() - t:.0f} s', flush=True)
    W = cp.asnumpy(w.reshape(shape))
    q = cp.asnumpy(lookup(w))
    q = np.where(fa > 0.5, 0.0, np.where(fb > 0.5, 1.0, q))
    V = wq.potential2(*np.meshgrid(x0s, x1s, indexing='ij'))
    return dict(x0=x0s, x1=x1s, w=W, q=np.clip(q, 0, 1), V=V, h=h, mu=MU, sigma=SIGMA, residual=res)


def eval_q(sol, x0, x1):
    """Exact committor at points (x0, x1): 0 in A, 1 in B, w(s + mu F(s)) elsewhere (numpy, CPU)."""
    from scipy import ndimage as nd
    x0, x1 = np.asarray(x0, float), np.asarray(x1, float)
    f0, f1 = wq.force2(x0, x1)
    xs0, xs1 = sol['x0'], sol['x1']
    h = float(sol['h'])
    cf = sol.get('_cf')
    if cf is None:
        cf = sol['_cf'] = nd.spline_filter(sol['w'], order=3, mode='nearest')
    i0 = (np.clip(x0 + float(sol['mu']) * f0, xs0[0], xs0[-1]) - xs0[0]) / h
    i1 = (np.clip(x1 + float(sol['mu']) * f1, xs1[0], xs1[-1]) - xs1[0]) / h
    q = nd.map_coordinates(cf, np.stack([i0, i1]), order=3, mode='nearest', prefilter=False)
    q = np.clip(q, 0, 1)
    q[wq.in_a(x0, x1)] = 0.0
    q[wq.in_b(x0, x1)] = 1.0
    return q


def md_rate(walkers=131072, steps=2_000_000, seed=0, report=100_000):
    """k_AB = n(A -> B) / (time with A as last state); all walkers start at the A centre."""
    import cupy as cp
    rng = cp.random.default_rng(seed)
    x0 = cp.full(walkers, wq.CA[0]); x1 = cp.full(walkers, wq.CA[1])
    last = cp.zeros(walkers, cp.int8)                 # 0: A, 1: B
    n_ab = cp.zeros((), cp.int64); n_ba = cp.zeros((), cp.int64); t_a = cp.zeros((), cp.int64); t_b = cp.zeros((), cp.int64)
    per_block = []
    t = time.time()
    for k in range(steps):
        f0, f1 = wq.force2(x0, x1, cp)
        x0 = x0 + MU * f0 + SIGMA * rng.standard_normal(walkers)
        x1 = x1 + MU * f1 + SIGMA * rng.standard_normal(walkers)
        a, b = wq.in_a(x0, x1, cp), wq.in_b(x0, x1, cp)
        ab = b & (last == 0); ba = a & (last == 1)
        n_ab += ab.sum(); n_ba += ba.sum()
        last = cp.where(ab, 1, cp.where(ba, 0, last)).astype(cp.int8)
        t_a += (last == 0).sum(); t_b += (last == 1).sum()
        if (k + 1) % report == 0:
            per_block.append((int(n_ab), int(t_a)))
            print(f'{k + 1} steps, {(time.time() - t) / 60:.1f} min: n_AB {int(n_ab)}, n_BA {int(n_ba)}, '
                  f'steps per A->B {int(t_a) / max(1, int(n_ab)):.4g}', flush=True)
    n, ta = int(n_ab), int(t_a)
    # standard error from the blocks (transitions per block ~ Poisson; blocks after the first, start-up excluded)
    blk = np.diff(np.array([(0, 0)] + per_block), axis=0)[1:]
    kb = blk[:, 0] / np.maximum(blk[:, 1], 1)
    k_step = n / ta
    se = float(kb.std(ddof=1) / np.sqrt(len(kb))) if len(kb) > 2 else k_step / np.sqrt(max(n, 1))
    return dict(k_ab=k_step / DT, k_ab_se=se / DT, steps_per_ab=1 / k_step, n_ab=n, n_ba=int(n_ba),
                t_last_a=ta, t_last_b=int(t_b), walkers=walkers, steps_per_walker=steps, dt=DT, gamma=GAMMA, kT=KT,
                note='2D Euler-Maruyama chain (loop/exact_wq.py md); k per time unit, last-visited-state convention')


def shoot(sol, points, shots=4000, seed=1, max_steps=200_000):
    import cupy as cp
    rng = cp.random.default_rng(seed)
    p = np.repeat(np.arange(len(points)), shots)
    x0 = cp.asarray(points[p, 0]); x1 = cp.asarray(points[p, 1])
    out = cp.full(p.size, -1.0)
    alive = cp.arange(p.size)
    for _ in range(max_steps):
        if alive.size == 0:
            break
        f0, f1 = wq.force2(x0[alive], x1[alive], cp)
        x0[alive] += MU * f0 + SIGMA * rng.standard_normal(alive.size)
        x1[alive] += MU * f1 + SIGMA * rng.standard_normal(alive.size)
        a, b = wq.in_a(x0[alive], x1[alive], cp), wq.in_b(x0[alive], x1[alive], cp)
        out[alive[b]] = 1.0; out[alive[a]] = 0.0
        alive = alive[~(a | b)]
    o = cp.asnumpy(out).reshape(len(points), shots)
    qs = o.mean(1)
    return qs, np.sqrt(qs * (1 - qs) / shots), eval_q(sol, points[:, 0], points[:, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=['solve', 'md', 'shoot'])
    ap.add_argument('--h', type=float, default=0.01)
    ap.add_argument('--walkers', type=int, default=131072)
    ap.add_argument('--steps', type=int, default=2_000_000)
    ap.add_argument('--shots', type=int, default=4000)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.what == 'solve':
        r = solve(a.h)
        f = os.path.join(OUT, f'q_exact_h{a.h:g}.npz')
        np.savez(f, **r)
        print('->', f)
    elif a.what == 'md':
        r = md_rate(a.walkers, a.steps)
        json.dump(r, open(os.path.join(OUT, 'rate_md.json'), 'w'), indent=1)
        print(json.dumps(r, indent=1))
    else:
        sol = dict(np.load(os.path.join(OUT, f'q_exact_h{a.h:g}.npz')))
        rng = np.random.default_rng(0)
        # points spread over the region between the states with q not too close to 0/1
        X0, X1 = np.meshgrid(sol['x0'], sol['x1'], indexing='ij')
        ok = (sol['q'] > 0.03) & (sol['q'] < 0.97) & (sol['V'] - sol['V'].min() < 15)
        idx = rng.choice(np.flatnonzero(ok), 40, replace=False)
        pts = np.c_[X0.ravel()[idx], X1.ravel()[idx]]
        qs, se, qg = shoot(sol, pts, a.shots)
        z = (qg - qs) / np.maximum(se, 1e-9)
        r = dict(points=pts.tolist(), q_shoot=qs.tolist(), se=se.tolist(), q_grid=qg.tolist(),
                 rms_z=float(np.sqrt(np.mean(z ** 2))), max_abs_diff=float(np.abs(qg - qs).max()))
        json.dump(r, open(os.path.join(OUT, f'shooting_check_h{a.h:g}.json'), 'w'), indent=1)
        for p, s1, e, g in zip(pts, qs, se, qg):
            print(f'({p[0]:+.2f}, {p[1]:+.2f}): shoot {s1:.4f} +- {e:.4f}, grid {g:.4f}')
        print(f'RMS z {r["rms_z"]:.2f}, max |diff| {r["max_abs_diff"]:.4f}')


if __name__ == '__main__':
    main()

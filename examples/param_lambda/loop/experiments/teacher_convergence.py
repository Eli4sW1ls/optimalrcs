#!/usr/bin/env python3
"""How many NPNEq iterations does the teacher need, and how does that scale with the number of inputs?

One continuous teacher fit (as teacher.fit, read-only on the loop) with the labels snapshotted every --every
iterations: RMS and logit RMSE against the exact committor, and the library's own stopping metrics. Each NPNEq
iteration updates along the basis of one input picked at random, so the budget should scale with the number of
inputs d; the runs vary d:

    d2  the pool CVs (Z: y, x)
    d4  + the configured teacher features (Z: u, v), the loop's default
    d8  + a history: the pool CVs lagged by each of --lags frames within the piece (clipped at the piece start)
    cfg the loop's own teacher inputs ([screen] cvs, or all pool CVs, + [teacher] features; WQ22: 22 positions)

Starts: cold (linear ramp in the state CV, as pass 1) and warm (the pool's labels from the last teacher, the last
model on unlabelled frames, as passes.teach).

    python -m loop.experiments.teacher_convergence <loop config> [--iters 24000] [--every 1000] [--lags 5 20]
           [--sets d2 d4 d8] [--starts cold warm] [--max-frames N --tag small]

--max-frames: a smaller frame cap (whole pieces dropped at random, as the teacher's own cap) to see how the
budget depends on the amount of data.
Output: <loop_dir>/experiments/teacher_convergence[_tag].json (written after every run) and .png.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HERE)

from lambda_runtime import Features, LambdaModel  # noqa: E402
from loop import controller, gpu, passes, pool as pool_mod, teacher  # noqa: E402


def _lg(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p) - np.log1p(-p)


def errors(q, qe, w):
    """(RMS, logit RMSE over 1e-4 < q_exact < 1 - 1e-4), path-weighted."""
    ok = np.isfinite(q) & np.isfinite(qe)
    rms = float(np.sqrt(np.average((q[ok] - qe[ok]) ** 2, weights=w[ok])))
    m = ok & (qe > 1e-4) & (qe < 1 - 1e-4)
    return rms, float(np.sqrt(np.average((_lg(q[m]) - _lg(qe[m])) ** 2, weights=w[m])))


def lagged(cv, piece, t, lag):
    """cv at t - lag within the same piece (the piece's first frame where t - lag falls before it)."""
    o = np.lexsort((t, piece))
    start = np.r_[True, piece[o][1:] != piece[o][:-1]]
    first = np.maximum.accumulate(np.where(start, np.arange(len(o)), 0))     # position of the piece's first frame
    src = np.maximum(np.arange(len(o)) - lag, first)
    out = np.empty_like(cv)
    out[o] = cv[o][src]
    return out


def inputs(view, cfg, idx, which, lags):
    """Standardized input columns (unit range, as teacher.fit) for frames idx, and their names."""
    cv = view.cv[idx]
    names = list(view.cv_names)
    if which == 'cfg':                 # the loop's own teacher inputs: [screen] cvs (or all) + [teacher] features
        specs = list(cfg.get('screen', {}).get('cvs') or names) + list(cfg['teacher'].get('features', []))
    else:
        specs = names + (list(cfg['teacher'].get('features', [])) if which in ('d4', 'd8') else [])
    X = Features(names, specs)(cv)
    cols = list(specs)
    if which == 'd8':
        for L in lags:
            X = np.column_stack([X, lagged(cv, view.piece[idx], view.t[idx], L)])
            cols += [f'{n}(t-{L})' for n in names]
    lo, hi = np.quantile(X, 0.001, axis=0), np.quantile(X, 0.999, axis=0)
    return (X - lo) / np.where(hi > lo, hi - lo, 1.0), cols


def run(view, cfg, seed_q, which, lags, iters, every, seed, max_frames=None):
    """One continuous fit; snapshots every `every` iterations. Mirrors teacher.fit (frame cap, weights, warm
    start, trap) with the inputs of `which`."""
    import cupy as cp
    orc = teacher._optimalrcs_cupy()
    tc = cfg['teacher']
    mask, wscale = teacher.select_frames(view, int(max_frames or tc.get('max_frames', 4_000_000)), seed)
    idx = np.flatnonzero(mask)
    w = view.w[idx].astype(float) * wscale[idx]
    w = w / w.mean()
    s, A, B = view.cv[idx, view.state_cv], view.A[idx], view.B[idx]
    lin = np.clip((s - view.lambda_a) / (view.lambda_b - view.lambda_a), 0, 1)
    r0 = lin if seed_q is None else np.where(np.isfinite(seed_q[idx]), seed_q[idx], lin)
    r0 = np.clip(r0, 0, 1)
    r0[A], r0[B] = 0, 1
    X, cols = inputs(view, cfg, idx, which, lags)
    inside = view.inside[idx]
    qe, wv = view.q_exact[idx][inside], view.w[idx][inside].astype(float)
    q = orc.CommittorNE(boundary0=A, boundary1=B, i_traj=view.piece[idx], t_traj=view.t[idx].astype(float),
                        path_weights=w, group_traj=view.path[idx], seed_r=r0)
    q.set_fixed_traj_length_trap(A | B, 2 ** 16)
    Xg = cp.asarray(X, dtype=q.prec)
    rng = np.random.default_rng(seed)
    snaps, n, t0 = [], [0], time.time()
    rms0, lr0 = errors(r0[inside], qe, wv)
    snaps.append(dict(iter=0, rms=rms0, logit_rmse=lr0, seconds=0.0))

    def comp_y():                      # called once per iteration: pick an input, snapshot every `every` calls
        if n[0] and n[0] % every == 0:
            r = cp.asnumpy(q.r_traj)[inside]
            rms, lr = errors(r, qe, wv)
            snaps.append(dict(iter=n[0], rms=rms, logit_rmse=lr, seconds=time.time() - t0))
            print(f'  {which} iter {n[0]}: RMS {rms:.4f}, logit RMSE {lr:.3f}', flush=True)
        n[0] += 1
        return Xg[:, int(rng.integers(Xg.shape[1]))]

    q.fit_transform(comp_y, gamma=float(tc.get('gamma', 0.1)), ny=int(tc.get('ny', 6)), max_iter=iters,
                    print_step=every, metrics_print=('iter', 'delta_r2', 'max_z_zq_stopped', 'max_sd_zq_stopped'),
                    save_min_metric='max_z_zq_stopped', lazy_basis=True)
    best = cp.asnumpy(q.r_traj)[inside]                # after fit_transform: the state of min max_z_zq_stopped
    hist = {k: [float(v) for v in vals] for k, vals in q.metrics_history.items()}
    del Xg, q
    cp.get_default_memory_pool().free_all_blocks()
    rb, lb = errors(best, qe, wv)
    return dict(inputs=cols, d=len(cols), n_frames=int(len(idx)), snapshots=snaps, library=hist,
                returned=dict(rms=rb, logit_rmse=lb), seconds=time.time() - t0)


def figure(res, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for key, r in res['runs'].items():
        it = np.array([s['iter'] for s in r['snapshots']])
        ls = '-' if key.endswith('warm') else '--'
        ax[0].plot(it, [s['rms'] for s in r['snapshots']], ls, label=f'{key} (d={r["d"]})')
        ax[1].plot(it / r['d'], [s['logit_rmse'] for s in r['snapshots']], ls, label=key)
        h = r['library']
        if h.get('iter') and h.get('max_z_zq_stopped'):
            ax[2].plot(np.array(h['iter']) / r['d'], h['max_z_zq_stopped'], ls, label=key)
    ax[0].set(xlabel='iterations', ylabel='RMS(q - q_exact)', title='committor error')
    ax[1].set(xlabel='iterations per input', ylabel='logit RMSE', title='logit error, scaled by inputs')
    ax[2].set(xlabel='iterations per input', ylabel='max z of stopped Z_q', title='library stopping metric')
    for a in ax:
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=8)
    fig.suptitle(f'teacher convergence on {res["loop"]} ({res["n_frames_view"]} frames in the view)')
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('config')
    ap.add_argument('--iters', type=int, default=24000)
    ap.add_argument('--every', type=int, default=1000)
    ap.add_argument('--lags', type=int, nargs='+', default=[5, 20])
    ap.add_argument('--sets', nargs='+', default=['d2', 'd4', 'd8'])
    ap.add_argument('--starts', nargs='+', default=['cold', 'warm'])
    ap.add_argument('--max-frames', type=int, default=None, help='frame cap of the fit (default [teacher] max_frames)')
    ap.add_argument('--tag', default='', help='output name suffix (e.g. for a smaller --max-frames)')
    a = ap.parse_args()
    cfg = controller.load_loop_config(a.config)
    with open(os.path.join(cfg['loop_dir'], 'state.json')) as f:
        st = json.load(f)
    pool = pool_mod.Pool(cfg['loop_dir'])
    view = passes._view(pool, cfg)
    assert view.has_exact, 'needs the exact committor'
    warm = view.q_np.astype(float).copy()
    new = ~np.isfinite(warm) & view.inside
    if new.any():
        warm[new] = LambdaModel(st['passes'][-1]['model']).q(view.cv[new])
    od = os.path.join(cfg['loop_dir'], 'experiments')
    os.makedirs(od, exist_ok=True)
    name = 'teacher_convergence' + (f'_{a.tag}' if a.tag else '')
    path = os.path.join(od, name + '.json')
    res = dict(loop=cfg['name'], n_frames_view=int(view.n), iters=a.iters, every=a.every, lags=a.lags,
               max_frames=a.max_frames, runs={})
    print(f'{cfg["name"]}: {view.n} frames', flush=True)
    for which in a.sets:
        for start in a.starts:
            key = f'{which}_{start}'
            print(f'== {key}', flush=True)
            with gpu.exclusive(what=f'teacher_convergence {cfg["name"]} {key}'):
                res['runs'][key] = run(view, cfg, warm if start == 'warm' else None, which, a.lags, a.iters,
                                       a.every, seed=int(cfg.get('seed', 0)) + 7, max_frames=a.max_frames)
            r = res['runs'][key]
            print(f'   returned (min stopped-Z_q state): RMS {r["returned"]["rms"]:.4f}, logit RMSE '
                  f'{r["returned"]["logit_rmse"]:.3f}; {r["seconds"]:.0f} s', flush=True)
            with open(path, 'w') as f:
                json.dump(res, f, indent=1)
            figure(res, os.path.join(od, name + '.png'))
    print(path)


if __name__ == '__main__':
    main()

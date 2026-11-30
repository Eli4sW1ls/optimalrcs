"""Learned order parameter of a Wolfe-Quapp loop against the exact committor of the EM chain, in (x0, x1).

    python analyze_loop.py loop_wq2 [loop_wq22 ...]      maps + per-pass metrics -> <loop>/analysis/
    python analyze_loop.py --channels                     channel split of A->B transitions from GPU MD

Metrics on the (x0, x1) grid (x2.. = 0, the harmonic minimum, for 22D models), never used by the loop:
  rms_dq      sqrt( sum pi q(1-q) (m - q)^2 / sum pi q(1-q) ),   pi = exp(-U/kT): transition-region weighted
  logit_rmse  sqrt( sum pi (logit m - logit q)^2 / sum pi ) over cells with 1e-4 < q < 1 - 1e-4
  iso_shift   per level q*: pi-weighted mean |q_exact| deviation on the model's q* isoline band
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PL = os.path.join(HERE, '..', '..', 'param_lambda')
sys.path.insert(0, os.path.abspath(PL))
from loop import env, wq, exact_wq          # noqa: E402
import lambda_runtime as lr                 # noqa: E402

OP_LOOP = os.path.abspath(os.path.join(HERE, '..', '_shared', 'param_lambda', 'op_loop'))
EXACT = os.path.join(HERE, 'exact', 'q_exact_h0.01.npz')
LEVELS = (0.01, 0.1, 0.5, 0.9, 0.99)


def grid(h=0.01):
    x0 = np.arange(-2.0, 2.0 + h / 2, h)
    x1 = np.arange(-2.2, 2.2 + h / 2, h)
    X0, X1 = np.meshgrid(x0, x1, indexing='ij')
    return x0, x1, X0, X1


def model_q(model, X0, X1):
    """Calibrated committor m of the model and lambda on the grid; A/B set to 0/1."""
    names = list(model.cv_names)
    cols = {'s': wq.state_cv(X0, X1), 'x0': X0, 'x1': X1}
    cv = np.stack([cols.get(n, np.zeros_like(X0)).ravel() for n in names], 1)
    m = model.q(cv).reshape(X0.shape)
    lam = model(cv).reshape(X0.shape)
    a, b = wq.in_a(X0, X1), wq.in_b(X0, X1)
    m[a], m[b] = 0.0, 1.0
    return m, lam, model.ood(cv).reshape(X0.shape)


def logit(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p) - np.log1p(-p)


def metrics(m, q, pi, inside):
    w = pi * q * (1 - q) * inside
    rms = float(np.sqrt((w * (m - q) ** 2).sum() / w.sum()))
    sel = inside & (q > 1e-4) & (q < 1 - 1e-4)
    lr_ = float(np.sqrt((pi[sel] * (logit(m[sel]) - logit(q[sel])) ** 2).sum() / pi[sel].sum()))
    iso = {}
    for lv in LEVELS:
        band = inside & (np.abs(logit(m) - logit(lv)) < 0.1)
        iso[lv] = float((pi[band] * q[band]).sum() / pi[band].sum()) if band.any() else np.nan
    return dict(rms_dq=rms, logit_rmse=lr_, q_on_model_iso=iso)


def analyze(name):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ldir = os.path.join(OP_LOOP, name)
    out = os.path.join(ldir, 'analysis')
    os.makedirs(out, exist_ok=True)
    x0, x1, X0, X1 = grid()
    sol = dict(np.load(EXACT))
    q = exact_wq.eval_q(sol, X0.ravel(), X1.ravel()).reshape(X0.shape)
    U = wq.potential2(X0, X1)
    pi = np.exp(-(U - U.min()) / wq.KT)
    inside = ~(wq.in_a(X0, X1) | wq.in_b(X0, X1))
    models = sorted([p for p in glob.glob(os.path.join(ldir, 'models', 'lambda_*.npz')) if os.path.basename(p)[7:-4].isdigit()],
                    key=lambda p: int(os.path.basename(p)[7:-4]))
    rows, maps = [], {}
    # pass 0 = seed order parameter s (state CV): best possible monotone calibration g(s) ~ pi-weighted mean of q per s-bin
    s = wq.state_cv(X0, X1)
    edges = np.quantile(s[inside], np.linspace(0, 1, 201))
    b = np.clip(np.digitize(s, edges) - 1, 0, 199)
    wgt = pi * inside
    g = np.bincount(b.ravel(), (wgt * q).ravel(), 200) / np.maximum(np.bincount(b.ravel(), wgt.ravel(), 200), 1e-300)
    g = np.maximum.accumulate(g)
    m0 = g[b]
    m0[wq.in_a(X0, X1)], m0[wq.in_b(X0, X1)] = 0.0, 1.0
    r0 = dict(pass_=0, cvs=['s'], **metrics(m0, q, pi, inside), ood_pi=0.0, note='seed lambda = s, best monotone calibration')
    rows.append(r0)
    maps[0] = (m0, s)
    print(f'{name} pass 0 (seed s): rms_dq {r0["rms_dq"]:.4f}, logit_rmse {r0["logit_rmse"]:.3f}')
    for p in models:
        k = int(os.path.basename(p)[7:-4])
        mdl = lr.LambdaModel(p)
        m, lam, ood = model_q(mdl, X0, X1)
        r = dict(pass_=k, cvs=list(mdl.cv_names), **metrics(m, q, pi, inside),
                 ood_pi=float((pi * ood * inside).sum() / (pi * inside).sum()))
        rows.append(r)
        maps[k] = (m, lam)
        print(f'{name} pass {k}: rms_dq {r["rms_dq"]:.4f}, logit_rmse {r["logit_rmse"]:.3f}, '
              f'q on model isolines {[round(v, 3) for v in r["q_on_model_iso"].values()]}, ood(pi) {r["ood_pi"]:.3f}')
    fz = os.path.join(ldir, 'freeze.json')
    freeze = json.load(open(fz)) if os.path.isfile(fz) else None
    json.dump(dict(loop=name, levels=LEVELS, passes=rows, freeze_interfaces=freeze and freeze['interfaces']),
              open(os.path.join(out, 'metrics.json'), 'w'), indent=1)

    # figure 1: final model
    kf = (int(os.path.basename(freeze['model'])[7:-4]) if freeze else max(maps))
    m, lam = maps[kf]
    far = (U - U.min()) > 18 * wq.KT
    ext = [x0[0], x0[-1], x1[0], x1[-1]]
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.6), constrained_layout=True)
    th = np.linspace(0, 2 * np.pi, 100)

    def deco(a):
        a.contour(X0, X1, U, levels=np.arange(-13, 4, 1.5), colors='0.6', linewidths=0.4)
        for c in (wq.CA, wq.CB):
            a.plot(c[0] + wq.R * np.cos(th), c[1] + wq.R * np.sin(th), 'k', lw=1)
        a.set_xlabel('x0'); a.set_ylabel('x1'); a.set_aspect('equal')

    for a, f, t in ((ax[0], q, 'exact q (EM chain)'), (ax[1], m, f'model q, pass {kf}')):
        im = a.imshow(np.ma.masked_where(far, f).T, origin='lower', extent=ext, cmap='coolwarm', vmin=0, vmax=1)
        a.contour(X0, X1, q, levels=LEVELS, colors='k', linewidths=0.8, linestyles='--')
        deco(a); a.set_title(t)
    fig.colorbar(im, ax=ax[:2], shrink=0.8)
    d = np.ma.masked_where(far | ~inside, logit(m) - logit(q))
    im = ax[2].imshow(d.T, origin='lower', extent=ext, cmap='PiYG', vmin=-3, vmax=3)
    ax[2].contour(X0, X1, q, levels=LEVELS, colors='k', linewidths=0.6, linestyles='--')
    deco(ax[2]); ax[2].set_title('logit m - logit q  (dashed: exact isolines)')
    fig.colorbar(im, ax=ax[2], shrink=0.8)
    ax[3].contour(X0, X1, q, levels=LEVELS, colors='k', linewidths=1.0, linestyles='--')
    if freeze:
        ax[3].contour(X0, X1, lam, levels=freeze['interfaces'][1:-1], colors='C3', linewidths=1.2)
        qi = [float(np.median(q[np.abs(lam - v) < 2e-3])) for v in freeze['interfaces'][1:-1]]
        ax[3].set_title('production interfaces (red) vs exact q isolines\nq on interfaces: '
                        + ', '.join(f'{v:.3g}' for v in qi), fontsize=9)
    deco(ax[3])
    fig.suptitle(f'{name}: final lambda (pass {kf}) against the exact committor; x2.. = 0')
    fig.savefig(os.path.join(out, 'final_maps.png'), dpi=130)
    plt.close(fig)

    # figure 2: q = 0.1/0.5/0.9 isolines per pass + metrics
    n = len(maps)
    fig, ax = plt.subplots(1, n + 1, figsize=(3.3 * (n + 1), 3.6), constrained_layout=True)
    for i, k in enumerate(sorted(maps)):
        a = ax[i]
        a.contour(X0, X1, q, levels=(0.1, 0.5, 0.9), colors='k', linewidths=0.8, linestyles='--')
        a.contour(X0, X1, maps[k][0], levels=(0.1, 0.5, 0.9), colors=['C0', 'C2', 'C3'], linewidths=1.1)
        deco(a); a.set_title(f'pass {k}'); a.set_xlim(-1.8, 1.8); a.set_ylim(-2, 2)
    ks = [r['pass_'] for r in rows]
    a = ax[-1]
    a.plot(ks, [r['rms_dq'] for r in rows], 'o-', label='rms dq (pi q(1-q))')
    a2 = a.twinx()
    a2.plot(ks, [r['logit_rmse'] for r in rows], 's-', color='C1', label='logit RMSE (pi)')
    a.set_xlabel('pass'); a.set_ylabel('rms dq'); a2.set_ylabel('logit RMSE', color='C1')
    a.legend(loc='upper right', fontsize=8)
    fig.suptitle(f'{name}: model isolines q = 0.1/0.5/0.9 (colour) vs exact (dashed)')
    fig.savefig(os.path.join(out, 'passes.png'), dpi=110)
    plt.close(fig)
    return rows


def channels(walkers=131072, steps=300_000, seed=5):
    """Fraction of A->B transitions whose last x1 = 0 crossing before reaching B has x0 < 0 (x1 first)."""
    import cupy as cp
    rng = cp.random.default_rng(seed)
    MU, SIG = exact_wq.MU, exact_wq.SIGMA
    x0 = cp.full(walkers, wq.CA[0]); x1 = cp.full(walkers, wq.CA[1])
    last = cp.zeros(walkers, cp.int8)
    xc = cp.zeros(walkers)
    n1 = cp.zeros((), cp.int64); n2 = cp.zeros((), cp.int64)
    for _ in range(steps):
        f0, f1 = wq.force2(x0, x1, cp)
        y0 = x0 + MU * f0 + SIG * rng.standard_normal(walkers)
        y1 = x1 + MU * f1 + SIG * rng.standard_normal(walkers)
        cr = (y1 * x1) <= 0
        xc = cp.where(cr, 0.5 * (x0 + y0), xc)
        x0, x1 = y0, y1
        a, b = wq.in_a(x0, x1, cp), wq.in_b(x0, x1, cp)
        ab = b & (last == 0)
        n1 += (ab & (xc < 0)).sum(); n2 += (ab & (xc >= 0)).sum()
        last = cp.where(ab, 1, cp.where(a & (last == 1), 0, last)).astype(cp.int8)
    n1, n2 = int(n1), int(n2)
    f = n1 / (n1 + n2)
    res = dict(n_x1_first=n1, n_x0_first=n2, frac_x1_first=f, se=float(np.sqrt(f * (1 - f) / (n1 + n2))),
               walkers=walkers, steps=steps, note='channel = sign of x0 at the last x1 = 0 crossing before B')
    json.dump(res, open(os.path.join(HERE, 'exact', 'channels_md.json'), 'w'), indent=1)
    print(res)


if __name__ == '__main__':
    if '--channels' in sys.argv:
        channels()
    for nm in [a for a in sys.argv[1:] if not a.startswith('--')]:
        analyze(nm)

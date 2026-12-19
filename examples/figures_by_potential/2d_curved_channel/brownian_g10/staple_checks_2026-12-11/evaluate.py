"""Score the rpe_toy fits against the exact committor with weights common to all fits.

RMS(fit - exact) over the transition frames (0.05 < q_exact < 0.95), weighted by the MC weights and by the RPE
equilibrium weights; RMS over (y, x) bins (bin means with MC weights, bins with 0.05 < exact < 0.95); and along
lambda the equilibrium-weighted (RPE A+B) mean q per bin, fit - exact. Plot: fit - exact along lambda per weighting.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = ('mc', 'rpe', 'rpe_lambda', 'pcross')
EY, EX = np.linspace(0.15, 0.85, 36), np.linspace(-0.4, 0.5, 24)
EL = np.linspace(0.15, 0.85, 36)


def binmean(v, w, idx, n):
    s = np.bincount(idx, w, n)
    return np.where(s > 0, np.bincount(idx, w * v, n) / np.maximum(s, 1e-300), np.nan), s


rows, prof = [], {}
for fn in sorted(glob.glob(f'{HERE}/results/*.npz')):
    z = np.load(fn)
    info = json.loads(str(z['info']))
    n_rows, seed = os.path.basename(fn)[:-4].split('_'); seed = int(seed)
    qe, lam, X, Wmc, Weq = z['qe'], z['lam'], z['X'], z['W_mc'], z['W_eq']
    free = ~(z['b0'] | z['b1'])
    tr = free & (qe > 0.05) & (qe < 0.95)
    iy = np.clip(np.digitize(X[:, 0], EY) - 1, 0, len(EY) - 2)
    ix = np.clip(np.digitize(X[:, 1], EX) - 1, 0, len(EX) - 2)
    i2 = np.where(free, iy * (len(EX) - 1) + ix, 0)
    n2 = (len(EY) - 1) * (len(EX) - 1)
    il = np.clip(np.digitize(lam, EL) - 1, 0, len(EL) - 2)
    e2, s2 = binmean(qe, Wmc * free, i2, n2)
    el, sl = binmean(qe, Weq * free, il, len(EL) - 1)
    t2 = (e2 > 0.05) & (e2 < 0.95) & (s2 > 0)
    for nm in NAMES:
        if f'r_{nm}' not in z:
            continue
        r = z[f'r_{nm}']
        d = r - qe
        f2, _ = binmean(r, Wmc * free, i2, n2)
        fl, _ = binmean(r, Weq * free, il, len(EL) - 1)
        tl = (el > 0.02) & (el < 0.98)
        rows.append(dict(n_rows=n_rows, seed=seed, weights=nm, frames=info['frames'], zqs=float(z[f'zqs_{nm}']),
                         rms_frames_mc=np.sqrt(np.sum(Wmc[tr] * d[tr] ** 2) / np.sum(Wmc[tr])),
                         rms_frames_eq=np.sqrt(np.sum(Weq[tr] * d[tr] ** 2) / max(np.sum(Weq[tr]), 1e-300)),
                         rms_bins_2d=np.sqrt(np.nanmean((f2 - e2)[t2] ** 2)),
                         rms_lambda_eq=np.sqrt(np.nanmean((fl - el)[tl] ** 2)),
                         max_lambda_eq=np.nanmax(np.abs(fl - el)[tl])))
        prof[(n_rows, seed, nm)] = fl - el

tab = pd.DataFrame(rows)
pd.set_option('display.width', 200)
print(tab.round(4).to_string(index=False))
print('\nmean over seeds')
print(tab.groupby(['n_rows', 'weights'])[['zqs', 'rms_frames_mc', 'rms_frames_eq', 'rms_bins_2d', 'rms_lambda_eq',
                                           'max_lambda_eq']].mean().round(4).to_string())

sizes = sorted({k[0] for k in prof})
fig, axes = plt.subplots(1, len(sizes), figsize=(6 * len(sizes), 4), squeeze=False)
mid = (EL[1:] + EL[:-1]) / 2
for ax, n in zip(axes[0], sizes):
    for c, nm in enumerate(NAMES):
        for k, (key, v) in enumerate(sorted((k, v) for k, v in prof.items() if k[0] == n and k[2] == nm)):
            ax.plot(mid, v, f'C{c}', alpha=0.8, label=nm if k == 0 else None)
    ax.axhline(0, color='k', lw=0.8)
    ax.set(xlabel='lambda', ylabel='equilibrium mean q per bin: fit - exact', title=f'{n} paths')
    ax.legend()
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(f'{HERE}/rpe_toy_lambda.png', dpi=110)
print(f'\nplot: {HERE}/rpe_toy_lambda.png')

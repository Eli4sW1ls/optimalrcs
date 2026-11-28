"""(x0, x1) plot of a production run: frozen interfaces (isolines of lambda), exact isocommittors and the reactive paths
coloured by channel (x1-first: x0 < 0 at the last x1 = 0 crossing before B; x0-first otherwise).
    python plot_paths.py <loop name> [max paths per channel]  ->  <loop>/analysis/paths_channels.png
"""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import analyze_loop as al
import lambda_runtime as lr
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

name = sys.argv[1]; nmax = int(sys.argv[2]) if len(sys.argv) > 2 else 60
ldir = os.path.join(al.OP_LOOP, name); d = os.path.join(ldir, 'production')
fz = json.load(open(os.path.join(ldir, 'freeze.json')))
x0, x1, X0, X1 = al.grid(0.01)
q = al.exact_wq.eval_q(dict(np.load(al.EXACT)), X0.ravel(), X1.ravel()).reshape(X0.shape)
model = lr.LambdaModel(fz['model']); _, lam, _ = al.model_q(model, X0, X1)
U = al.wq.potential2(X0, X1)

rows = []; n = None
for line in open(os.path.join(d, 'infretis_data.txt')):
    if line.startswith('#'):
        if 'xxx' in line: n = sum(1 for t in line.split() if t.isdigit() and len(t) == 3)
        continue
    t = line.split()
    f = np.array([0. if v == '----' else float(v) for v in t[5:5 + n]]); w = np.array([0. if v == '----' else float(v) for v in t[5 + n:5 + 2 * n]])
    rows.append((int(t[0]), t[4], float(np.sum(np.where(w > 0, f / np.where(w > 0, w, 1), 0)))))
paths = {'x1': [], 'x0': []}
for pn, pt, wt in rows:
    if wt <= 0 or {pt[0], pt[-1]} != {'0', str(n - 1)}: continue
    o = np.loadtxt(os.path.join(d, 'load', str(pn), 'order.txt')); a, b = o[:, 3], o[:, 4]
    if o[0, 2] >= 1: a, b = a[::-1], b[::-1]
    cr = np.flatnonzero(b[:-1] * b[1:] <= 0)
    if not len(cr): continue
    paths['x1' if 0.5 * (a[cr[-1]] + a[cr[-1] + 1]) < 0 else 'x0'].append((a, b, wt))
rng = np.random.default_rng(0)
fig, ax = plt.subplots(1, 3, figsize=(18, 6.2), constrained_layout=True)
th = np.linspace(0, 2 * np.pi, 100)
def deco(a):
    a.contour(X0, X1, U, levels=np.arange(-13, 4, 1.5), colors='0.85', linewidths=0.4)
    for c in (al.wq.CA, al.wq.CB): a.plot(c[0] + al.wq.R * np.cos(th), c[1] + al.wq.R * np.sin(th), 'k', lw=1.2)
    a.set_xlim(-2, 2); a.set_ylim(-2.2, 2.2); a.set_aspect('equal'); a.set_xlabel('x0'); a.set_ylabel('x1')
cols = {'x1': 'C0', 'x0': 'C3'}; lab = {'x1': 'x1 first (lower saddle)', 'x0': 'x0 first (upper saddle)'}
for k in ('x1', 'x0'):
    P = paths[k]; sel = rng.choice(len(P), min(nmax, len(P)), replace=False) if P else []
    for i in sel: ax[0].plot(P[i][0], P[i][1], color=cols[k], lw=0.6, alpha=0.5)
    ax[0].plot([], [], color=cols[k], label=f'{lab[k]}: {len(P)} paths')
ax[0].contour(X0, X1, lam, levels=fz['interfaces'][1:-1], colors='k', linewidths=0.9)
deco(ax[0]); ax[0].legend(loc='upper right', fontsize=8); ax[0].set_title(f'{len(fz["interfaces"]) - 2} frozen interfaces (black), both channels', fontsize=10)
for k, a in (('x1', ax[1]), ('x0', ax[2])):
    P = paths[k]
    for i in rng.choice(len(P), min(nmax, len(P)), replace=False): a.plot(P[i][0], P[i][1], color=cols[k], lw=0.7, alpha=0.55)
    a.contour(X0, X1, q, levels=(0.01, 0.1, 0.5, 0.9, 0.99), colors='k', linewidths=0.8, linestyles='--')
    deco(a); a.set_title(f'{lab[k]}; exact q = 0.01, 0.1, 0.5, 0.9, 0.99 (dashed)', fontsize=10)
fig.suptitle(f'{name} production: reactive paths by channel, weighted split 0.53 x1-first (MD 0.75)', fontsize=11)
out = os.path.join(ldir, 'analysis', 'paths_channels.png'); fig.savefig(out, dpi=120); print(out, {k: len(v) for k, v in paths.items()})

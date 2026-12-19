"""Ensemble [0+] of loop_cc: weighted distribution of the highest interface a forward piece reaches before its stop
(turn / A / B), MC weights vs uniform vs brute-force MD pieces cut the same way in the learned lambda."""
import sys, os, time
import numpy as np
os.environ['NO_REVERSED'] = '1'
exec(open('rpe_toy.py').read().split("def main():")[0])
sys.path.insert(0, f'{REPO}/examples/param_lambda')
from lambda_runtime import LambdaModel
import tomllib
cfg = tomllib.load(open(f'{RUN}/infretis.toml', 'rb'))
model = LambdaModel(cfg['orderparameter']['model'])
print('model CVs', model.cv_names, flush=True)
INTF = np.array(cfg['simulation']['interfaces'])

data_file, n_all = short_run(100000)
print('rows used', n_all)
res = {}
for wt in ('rejections', 'none'):
    os.environ['WEIGHTING'] = wt
    d = load(data_file)
    if wt == 'rejections':
        t0 = time.time()
        lam_m = np.asarray(model(d.X_all[:200000]))
        print(f'model lambda vs run lambda on 200k frames: max |diff| {np.abs(lam_m - d.lam[:200000]).max():.2e} '
              f'({time.time() - t0:.1f} s)', flush=True)
    m = (d.ens_traj == 1) & (d.path_weights > 0)
    pid = d.i_traj[m]
    u, inv = np.unique(pid, return_inverse=True)
    pmax = np.full(len(u), -np.inf); np.maximum.at(pmax, inv, d.lam[m])
    pw = np.zeros(len(u)); np.maximum.at(pw, inv, d.path_weights[m])
    k = np.searchsorted(INTF, pmax, side='right') - 1           # highest interface reached
    res[wt] = np.array([np.sum(pw[k >= j]) / pw.sum() for j in range(1, len(INTF))])
    rng_b = np.random.default_rng(0)
    boots = []
    for _ in range(500):
        pb = pw * rng_b.poisson(1.0, len(pw))
        boots.append([np.sum(pb[k >= j]) / max(pb.sum(), 1e-300) for j in range(1, len(INTF))])
    res[wt + '_se'] = np.std(boots, axis=0)
    print(f'{wt}: ESS of the piece weights {pw.sum() ** 2 / np.sum(pw ** 2):.0f} of {len(pw)} pieces', flush=True)
    print(wt, len(u), 'pieces', flush=True)

# MD pieces from A exits in lambda, stopped by the staple turn rule in lambda (md_staple.stop_index with these INTF)
src = open('md_staple.py').read()
exec(src.split("def main():")[0].replace("INTF = np.array(", "INTF_Y = np.array("))
Wsave = W
Y, X = simulate()
n_use = 256
hit = np.zeros(len(INTF) - 1); n_p = 0
t0 = time.time()
for w in range(n_use):
    lam = np.asarray(model(np.column_stack([Y[w], X[w]]).astype(float)))
    ex = np.flatnonzero((lam[1:] > INTF[0]) & (lam[:-1] <= INTF[0])) + 1
    for s in ex:
        seq = lam[s:s + 20000]
        e = stop_index(seq)
        if e is None:
            continue
        mx = seq[:e + 1].max()
        kk = np.searchsorted(INTF, mx, side='right') - 1
        hit[:max(kk, 0)] += 1
        n_p += 1
    if w % 64 == 63:
        print(f'{w + 1} walkers, {n_p} MD pieces, {time.time() - t0:.0f} s', flush=True)
md = hit / n_p
print('\nP(piece reaches interface j before its stop), ensemble [0+]:')
print(' j  lambda_j      MD              MC weights (+- bootstrap)     uniform')
for j in range(1, len(INTF)):
    r, se = res["rejections"][j-1], res["rejections_se"][j-1]
    print(f'{j:2d}  {INTF[j]:.3f}  {md[j-1]:.3e} +- {md[j-1] / np.sqrt(max(hit[j-1], 1)):.1e}   {r:.3e} +- {se:.1e} '
          f'({(r - md[j-1]) / max(se, 1e-300):+.1f} se)   {res["none"][j-1]:.3e}')

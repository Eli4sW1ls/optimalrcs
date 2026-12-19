import sys, numpy as np
sys.path.insert(0, '/mnt/0bf0c339-34bb-4500-a5fb-f3c2a863de29/DATA/OP_improvement/optimalrcs/examples/param_lambda')
from loop import env
from lambda_runtime import LambdaModel
from inftools.istar.reading import OrderSource
L = '/mnt/0bf0c339-34bb-4500-a5fb-f3c2a863de29/DATA/OP_improvement/optimalrcs/examples/figures_by_potential/_shared/param_lambda/op_loop/loop_well_lgv'; DT = 0.005
m = LambdaModel(f'{L}/models/lambda_7.npz')
rows = [l.split() for l in open(f'{L}/production/infretis_data.txt') if l.strip() and not l.startswith('#')]
pt = {int(r[0]): r[4] for r in rows}                     # ptype column
print('interfaces check, model lambda_7: lambda_a', m.lambda_a, 'lambda_b', m.lambda_b)
rng = np.random.default_rng(0)
pn = sorted(pt)[::8]
corr_all, bad, maxdiff, n_fr, byt = [], 0, 0.0, 0, {}
with OrderSource(h5_file=f'{L}/production/archive.h5') as src:
    for p in pn:
        o = src.get(p)
        if o is None or len(o) < 6: continue
        lam, x, v = o[:, 0], o[:, 1], o[:, 2]
        d = np.abs(m(np.c_[x, v]) - lam); maxdiff = max(maxdiff, float(d.max())); bad += int((d > 1e-4).sum()); n_fr += len(d)
        vd = (x[2:] - x[:-2]) / (2 * DT); c = np.corrcoef(v[1:-1], vd)[0, 1]
        corr_all.append(c); byt.setdefault(pt[p][-4:] if False else pt[p], []).append(c)
c = np.array(corr_all)
print('frames', n_fr, ' recorded lambda vs model(x, v): max |diff| %.2e, frames off by >1e-4: %d' % (maxdiff, bad))
print('paths', len(c), ' corr(v, finite-difference dx/dt): mean %.3f, min %.3f, fraction < 0.2: %.3f, fraction < 0: %.3f' % (np.nanmean(c), np.nanmin(c), np.mean(c < 0.2), np.mean(c < 0)))
for k, a in sorted(byt.items()):
    a = np.array(a); print('   ptype %-8s n %5d  mean corr %.3f  frac<0.2 %.3f' % (k, len(a), np.nanmean(a), np.mean(a < 0.2)))

import sys, numpy as np
sys.path.insert(0, '/mnt/0bf0c339-34bb-4500-a5fb-f3c2a863de29/DATA/OP_improvement/optimalrcs/examples/param_lambda')
from loop import env, ase_systems
from inftools.istar.reading import OrderSource
L = '/mnt/0bf0c339-34bb-4500-a5fb-f3c2a863de29/DATA/OP_improvement/optimalrcs/examples/figures_by_potential/_shared/param_lambda/op_loop/loop_well_lgv'
s = ase_systems.get('well_lgv'); q = ase_systems.exact_committor(s)
lg = lambda a: np.log(np.clip(a, 1e-9, 1 - 1e-9) / (1 - np.clip(a, 1e-9, 1 - 1e-9)))
pnr = sorted({int(l.split()[0]) for l in open(f'{L}/production/infretis_data.txt') if l.strip() and not l.startswith('#')})[::60]
d_lg, qs, dx, dv = [], [], [], []
with OrderSource(h5_file=f'{L}/production/archive.h5') as src:
    for p in pnr:
        o = src.get(p)
        if o is None: continue
        qq = q(o[:, 1:3]); z = lg(qq)
        d_lg.append(np.diff(z)); qs.append(qq[:-1]); dx.append(np.diff(o[:, 1])); dv.append(np.diff(o[:, 2]))
d, qq, dx, dv = map(np.concatenate, (d_lg, qs, dx, dv))
print(len(d), 'steps; |dx| median %.4f  |dv| median %.3f' % (np.median(abs(dx)), np.median(abs(dv))))
print('  q range      n      median |d logit q|   90th pct   frac |d logit q| > 1')
for lo, hi in ((0.001, 0.01), (0.01, 0.05), (0.05, 0.2), (0.2, 0.5), (0.5, 0.8), (0.8, 0.95), (0.95, 0.999)):
    m = (qq >= lo) & (qq < hi); a = abs(d[m])
    print(f'  {lo:5.3f}-{hi:5.3f}  {m.sum():7d}   {np.median(a):10.3f}      {np.percentile(a, 90):7.3f}     {np.mean(a > 1):.3f}')

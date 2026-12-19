import sys, numpy as np
sys.path.insert(0, '/mnt/0bf0c339-34bb-4500-a5fb-f3c2a863de29/DATA/OP_improvement/optimalrcs/examples/param_lambda')
from loop import env, ase_systems
from inftools.istar.reading import OrderSource
L = '/mnt/0bf0c339-34bb-4500-a5fb-f3c2a863de29/DATA/OP_improvement/optimalrcs/examples/figures_by_potential/_shared/param_lambda/op_loop/loop_well_lgv'
s = ase_systems.get('well_lgv'); q = ase_systems.exact_committor(s)
lg = lambda a: np.log(np.clip(a, 1e-9, 1 - 1e-9) / (1 - np.clip(a, 1e-9, 1 - 1e-9)))
levels = [0.01, 0.05, 0.2, 0.5, 0.8, 0.95]
pnr = sorted({int(l.split()[0]) for l in open(f'{L}/production/infretis_data.txt') if l.strip() and not l.startswith('#')})[::25]
up = [[] for _ in levels]; dn = [[] for _ in levels]
with OrderSource(h5_file=f'{L}/production/archive.h5') as src:
    for p in pnr:
        o = src.get(p)
        if o is None: continue
        qq = q(o[:, 1:3])
        for j, I in enumerate(levels):
            c = np.flatnonzero((qq[:-1] < I) & (qq[1:] >= I)) + 1; e = np.flatnonzero((qq[:-1] >= I) & (qq[1:] < I)) + 1
            up[j].append(qq[c]); dn[j].append(qq[e])
print('exact q as lambda, same stored paths: q at first frame past the level')
print('  level    n_up  <q>_up  sd logit_up |  n_dn  <q>_dn  sd logit_dn')
for j, I in enumerate(levels):
    u = np.concatenate(up[j]); w = np.concatenate(dn[j])
    print(f'  {I:5.2f}  {len(u):6d}  {u.mean():6.3f}  {np.std(lg(u)):8.3f}   | {len(w):6d}  {w.mean():6.3f}  {np.std(lg(w)):8.3f}')

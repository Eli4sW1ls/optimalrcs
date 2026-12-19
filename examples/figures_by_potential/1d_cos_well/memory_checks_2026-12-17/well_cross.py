import sys, time, numpy as np, tomllib
sys.path.insert(0, '/mnt/0bf0c339-34bb-4500-a5fb-f3c2a863de29/DATA/OP_improvement/optimalrcs/examples/param_lambda')
from loop import env, ase_systems
from inftools.istar.reading import OrderSource
L = '/mnt/0bf0c339-34bb-4500-a5fb-f3c2a863de29/DATA/OP_improvement/optimalrcs/examples/figures_by_potential/_shared/param_lambda/op_loop/loop_well_lgv'
s = ase_systems.get('well_lgv'); q = ase_systems.exact_committor(s)
lg = lambda a: np.log(np.clip(a, 1e-9, 1 - 1e-9) / (1 - np.clip(a, 1e-9, 1 - 1e-9)))
def run(d, h5, stride):
    t0 = time.time()
    intf = np.array(tomllib.load(open(f'{L}/{d}/infretis.toml', 'rb'))['simulation']['interfaces'])
    pnr = sorted({int(l.split()[0]) for l in open(f'{L}/{d}/infretis_data.txt') if l.strip() and not l.startswith('#')})[::stride]
    up = [[] for _ in intf]; dn = [[] for _ in intf]
    with OrderSource(h5_file=h5) as src:
        for p in pnr:
            o = src.get(p)
            if o is None: continue
            lam, x, v = o[:, 0], o[:, 1], o[:, 2]
            for j, I in enumerate(intf[1:-1], 1):
                c = np.flatnonzero((lam[:-1] < I) & (lam[1:] >= I)) + 1
                e = np.flatnonzero((lam[:-1] >= I) & (lam[1:] < I)) + 1
                up[j].append(np.c_[x[c], v[c]]); dn[j].append(np.c_[x[e], v[e]])
    print(d, len(pnr), 'paths read in %.0f s' % (time.time() - t0), 'interfaces', np.round(intf, 3).tolist(), flush=True)
    print('   j   lambda    n_up   <q>_up  sd logit q_up |  n_dn   <q>_dn  sd logit q_dn', flush=True)
    for j in range(1, len(intf) - 1):
        u = q(np.concatenate(up[j])); w = q(np.concatenate(dn[j]))
        print(f'  {j:2d}  {intf[j]:7.3f}  {len(u):6d}  {np.mean(u):7.4f}  {np.std(lg(u)):6.2f}      | {len(w):6d}  {np.mean(w):7.4f}  {np.std(lg(w)):6.2f}', flush=True)
run('production', f'{L}/production/archive.h5', 2)
run('production_seed', f'{L}/production_seed/paths.h5', 20)

"""Brute-force MD of the ASE Langevin well: milestones at the exact-q levels. Is the milestone chain memoryless?"""
import sys, time, numpy as np
sys.path.insert(0, '/mnt/0bf0c339-34bb-4500-a5fb-f3c2a863de29/DATA/OP_improvement/optimalrcs/examples/param_lambda'); sys.path.insert(0, '/mnt/0bf0c339-34bb-4500-a5fb-f3c2a863de29/DATA/OP_improvement/optimalrcs/examples/param_lambda/../figures_by_potential/_shared/exact_committors')
from loop import env
import exact_tools as E
z = np.load('/mnt/0bf0c339-34bb-4500-a5fb-f3c2a863de29/DATA/OP_improvement/optimalrcs/examples/figures_by_potential/_shared/param_lambda/op_loop/loop_well_lgv_exactq/exact_lambda_lgv.npz'); ys, vs, Q = z['y'], z['x'], z['q']
A, B, DT, GAMMA, KT = -0.35, 0.35, 0.005, 1.0, 1.0
dy, dv = ys[1] - ys[0], vs[1] - vs[0]
def qf(x, v):
    fy = np.clip((x - ys[0]) / dy, 0, len(ys) - 1.000001); fv = np.clip((v - vs[0]) / dv, 0, len(vs) - 1.000001)
    iy, iv = fy.astype(int), fv.astype(int); ty, tv = fy - iy, fv - iv
    q = (1 - ty) * (1 - tv) * Q[iy, iv] + (1 - ty) * tv * Q[iy, iv + 1] + ty * (1 - tv) * Q[iy + 1, iv] + ty * tv * Q[iy + 1, iv + 1]
    q = np.clip(q, 0, 1); q = np.where(x <= A, 0.0, q); return np.where(x >= B, 1.0, q)
import os
L = np.array([float(t) for t in os.environ.get('LEVELS', '0 0.003 0.0161 0.084 0.241 0.5157 0.6528 1').split()]); n = len(L)
W, STEPS, BURN = int(sys.argv[1]), int(sys.argv[2]), 20000
coef = E.vec_coefficients(DT, GAMMA, KT, 1.0); rs = np.random.RandomState(1)
x = np.full(W, -0.4); v = rs.standard_normal(W)
c = np.zeros(W, int); p = np.zeros(W, int)
T = np.zeros((n, n, n)); OV = np.zeros((n, 2, 3))                                   # T[prev, cur, next]
t0 = time.time()
for step in range(-BURN, STEPS):
    x, v = E.vec_step_xieta(x, v, rs.standard_normal(W), rs.standard_normal(W), E.coswell_force, coef, np)
    q = qf(x, v)
    up = q >= L[np.minimum(c + 1, n - 1)]; up &= c < n - 1
    dn = q <= L[np.maximum(c - 1, 0)]; dn &= c > 0
    # a walker in A/B region keeps its milestone 0 / n-1 when q is 0/1
    new = c.copy()
    new[up] = np.searchsorted(L, q[up], side='right') - 1
    new[dn & ~up] = np.searchsorted(L, q[dn & ~up], side='left')
    ch = new != c
    if step >= 0 and ch.any():
        lg = lambda a: np.log(np.clip(a, 1e-12, 1 - 1e-12) / (1 - np.clip(a, 1e-12, 1 - 1e-12)))
        d = lg(q[ch]) - lg(np.clip(L[new[ch]], 1e-12, 1 - 1e-12)); k = np.where(new[ch] > c[ch], 0, 1)
        np.add.at(OV, (new[ch], k, 0), d); np.add.at(OV, (new[ch], k, 1), d * d); np.add.at(OV, (new[ch], k, 2), 1)
    if step >= 0 and ch.any():
        np.add.at(T, (p[ch], c[ch], new[ch]), 1)
    p[ch], c[ch] = c[ch], new[ch]
    if step > 0 and step % 50000 == 0: print('step', step, 'transitions', int(T.sum()), '%.0f s' % (time.time() - t0), flush=True)
np.save('./milestone_T_'+os.environ.get('TAG','a')+'.npy', T)
print('milestone levels q', L.tolist())
th = lambda c: (L[c] - L[c - 1]) / (L[c + 1] - L[c - 1])
print(' cur | theory P(up) | from below: n  P(up) | from above: n  P(up) | overshoots (|jump|>1): frac')
for cc in range(1, n - 1):
    b = T[:cc, cc, :].sum(0); a = T[cc + 1:, cc, :].sum(0)                # arrived from a lower / higher milestone
    nb, na = b.sum(), a.sum(); pb = b[cc + 1:].sum() / max(nb, 1); pa = a[cc + 1:].sum() / max(na, 1)
    ov = (T[:, cc, :].sum(0)[[j for j in range(n) if abs(j - cc) > 1]].sum()) / max(T[:, cc, :].sum(), 1)
    print(f' {cc:3d} |    {th(cc):6.3f}    | {int(nb):9d}  {pb:6.3f}  | {int(na):9d}  {pa:6.3f}  |  {ov:5.3f}')

print('arrival overshoot in logit q relative to the level (mean +- sd), from below / from above:')
for cc in range(1, n - 1):
    r = []
    for k in (0, 1):
        m = OV[cc, k, 2]; mu = OV[cc, k, 0] / max(m, 1); sd = np.sqrt(max(OV[cc, k, 1] / max(m, 1) - mu * mu, 0)); r.append(f'{mu:+.3f} +- {sd:.3f}')
    print(f'  c={cc} level {L[cc]:.4f}: below {r[0]}   above {r[1]}')

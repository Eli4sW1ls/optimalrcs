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

T = np.zeros((n,n,n)); R=[]   # records: (c, dir_from(0 below,1 above), q_arrival_at_c, next)
qa = np.zeros(W); qp=np.zeros(W); DBG=[]              # q at arrival to current milestone
for step in range(-BURN, STEPS):
    x, v = E.vec_step_xieta(x, v, rs.standard_normal(W), rs.standard_normal(W), E.coswell_force, coef, np)
    q = qf(x, v)
    q_prev=qp.copy(); qp=q.copy()
    up = q >= L[np.minimum(c + 1, n - 1)]; up &= c < n - 1
    dn = q <= L[np.maximum(c - 1, 0)]; dn &= c > 0
    new = c.copy()
    new[up] = np.searchsorted(L, q[up], side='right') - 1
    new[dn & ~up] = np.searchsorted(L, q[dn & ~up], side='left')
    ch = new != c
    if step >= 0 and ch.any():
        idx = np.flatnonzero(ch)
        DBG.append(np.stack([c[idx],new[idx],q_prev[idx],q[idx]],1))
        R.append(np.stack([c[idx], (p[idx] > c[idx]).astype(float), qa[idx], new[idx], p[idx]], 1))
    p[ch], c[ch] = c[ch], new[ch]; qa[ch] = q[ch]
R = np.concatenate(R); np.save('./milestone_records_'+os.environ.get('TAG','a')+'.npy', R); print(len(R))

D=np.concatenate(DBG); np.save('dbg_sparse.npy',D)

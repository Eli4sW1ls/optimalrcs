import sys
import numpy as np
import cupy as cp
exec(open('zq_split.py').read().split("W = d.path_weights * real")[0])
W = d.path_weights * real
q15 = qe
free = ~b_all
for h in ('0.002', '0.004'):
    EXh = dict(np.load(f'{FIG}/2d_curved_channel/exact/q_exact_h{h}.npz'))
    qh = np.clip(exact_tools.eval_q_brownian_2d(lgv2d_tools.cc_force, EXh, d.X_all[:, 0], d.X_all[:, 1]), 0, 1)
    qh[d.X_all[:, 0] <= LAMBDA_A], qh[d.X_all[:, 0] >= LAMBDA_B] = 0, 1
    dd = (qh - q15)[free]
    print(f'h {h} vs 0.0015: RMS {np.sqrt(np.mean(dd**2)):.4f}, max {np.abs(dd).max():.4f}')
    qe = qh
    m1 = d.ens_traj == 1
    print(f'  Z_q exact(h {h}): all MC {zq(W):.2f}, ensemble 1 {zq(W * m1):.2f}', flush=True)

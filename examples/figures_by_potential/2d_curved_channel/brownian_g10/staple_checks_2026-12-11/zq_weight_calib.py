"""Calibration of the stopped Z_q under path weights: MD staple pieces (forward only), exact q, random per-piece
weights independent of the trajectories (truth unbiased by construction). If max|Z/se| grows with the weight spread,
the standard error of the criterion mishandles weights."""
import sys
import numpy as np
import cupy as cp
REPO = '/mnt/0bf0c339-34bb-4500-a5fb-f3c2a863de29/DATA/OP_improvement/optimalrcs'
sys.path.insert(0, f'{REPO}/optimalrcs-cupy/')
import optimalrcs, metrics_tis
z = np.load('md_staple_K800.npz')
fwd = ~z['mirrored']
y, it, tt, grp, qe = z['y'][fwd], z['i_traj'][fwd], z['t_traj'][fwd], z['group'][fwd], z['qe'][fwd]
b0, b1 = y <= 0.15, y >= 0.85
b_all = b0 | b1
pe = np.r_[np.flatnonzero(np.diff(it)), len(it) - 1]
stop_end = np.zeros(len(y), bool); stop_end[pe] = ~b_all[pe]
lens = np.diff(np.r_[0, pe + 1])
trap = max(2 ** 16, int(lens.max()) + 2 ** 15 + 1)
_, piece = np.unique(it, return_inverse=True)
n_p = piece.max() + 1
print(f'{n_p} forward MD pieces, {len(y)} frames')

def zq(w):
    q = optimalrcs.CommittorNE(boundary0=b0, boundary1=b1, i_traj=it, t_traj=tt, path_weights=w / w.mean(),
                               group_traj=grp)
    q.set_fixed_traj_length_trap(b_all, trap); q.set_stopped_traj_end(stop_end)
    q.r_traj = cp.asarray(qe, dtype=cp.float64)
    v = metrics_tis.max_z_zq_stopped(q); del q; cp.get_default_memory_pool().free_all_blocks(); return v

for sigma in (0.0, 0.5, 1.0, 1.5):
    vals = []
    for rep in range(4):
        pw = np.exp(np.random.default_rng(100 + rep).normal(0, sigma, n_p))
        w = pw[piece]
        vals.append(zq(w))
    pwq = np.exp(np.random.default_rng(100).normal(0, sigma, n_p))
    print(f'lognormal sigma {sigma}: weight spread (p95/p5) {np.percentile(pwq, 95) / np.percentile(pwq, 5):6.1f}, '
          f'ESS {pwq.sum() ** 2 / np.sum(pwq ** 2) / n_p:.2f} n; max|Z/se| over 4 draws: '
          + ' '.join(f'{v:.2f}' for v in vals), flush=True)

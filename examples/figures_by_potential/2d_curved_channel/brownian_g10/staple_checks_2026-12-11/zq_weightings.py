import sys, os
import numpy as np
import cupy as cp
exec(open('rpe_toy.py').read().split("def main():")[0])
import metrics_tis
n_rows = int(sys.argv[1])
data_file, _ = short_run(n_rows)
res = {}
for wt in ('rejections', 'staple', 'none'):
    os.environ['WEIGHTING'] = wt
    d = load(data_file)
    EX = dict(np.load(f'{FIG}/2d_curved_channel/exact/q_exact_h0.0015.npz'))
    qe = np.clip(exact_tools.eval_q_brownian_2d(lgv2d_tools.cc_force, EX, d.X_all[:, 0], d.X_all[:, 1]), 0, 1)
    qe[d.X_all[:, 0] <= LAMBDA_A], qe[d.X_all[:, 0] >= LAMBDA_B] = 0, 1
    real = d.path_weights > 0
    b_all = d.boundary0 | d.boundary1
    pe = np.r_[np.flatnonzero(np.diff(d.i_traj)), len(d.i_traj) - 1]
    stop_end = np.zeros(len(b_all), bool); stop_end[pe] = ~b_all[pe]
    trap = max(2 ** 16, int(np.bincount(d.i_traj - d.i_traj.min()).max()) + 2 ** 15 + 1)
    def zq(w):
        q = optimalrcs.CommittorNE(boundary0=d.boundary0, boundary1=d.boundary1, i_traj=d.i_traj, t_traj=d.t_traj,
                                   path_weights=w / w[w > 0].mean(), group_traj=d.group_traj)
        q.set_fixed_traj_length_trap(b_all, trap); q.set_stopped_traj_end(stop_end)
        q.r_traj = cp.asarray(qe, dtype=cp.float64)
        v = metrics_tis.max_z_zq_stopped(q); del q; cp.get_default_memory_pool().free_all_blocks(); return v
    W = d.path_weights * real
    res[wt] = [zq(W)] + [zq(W * (d.ens_traj == e)) for e in range(1, 12)]
    print(wt, ' '.join(f'{v:.2f}' for v in res[wt]), flush=True)
print('\nforward pieces, exact q, max |Z/se|: columns all, ensemble 1..11')
for wt, v in res.items():
    print(f'{wt:>10} ' + ' '.join(f'{x:5.2f}' for x in v))

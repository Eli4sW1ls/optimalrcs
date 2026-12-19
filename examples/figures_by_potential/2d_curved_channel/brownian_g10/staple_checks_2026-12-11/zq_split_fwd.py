"""Stopped Z_q of the exact committor (MC weights) on subsets of the pieces: forward / mirrored, per ensemble."""
import sys
import numpy as np
import cupy as cp
exec(open('rpe_toy.py').read().split("def main():")[0])
import metrics_tis

n_rows = int(sys.argv[1])
data_file, _ = short_run(n_rows)
d = load(data_file)
qe = np.load(f'results/{n_rows}fwd_11.npz')['qe']
real = d.path_weights > 0
b_all = d.boundary0 | d.boundary1
pe = np.r_[np.flatnonzero(np.diff(d.i_traj)), len(d.i_traj) - 1]
stop_end = np.zeros(len(b_all), bool); stop_end[pe] = ~b_all[pe]
longest = int(np.bincount(d.i_traj - d.i_traj.min()).max())
trap = max(2 ** 16, longest + 2 ** 15 + 1)

def zq(w):
    q = optimalrcs.CommittorNE(boundary0=d.boundary0, boundary1=d.boundary1, i_traj=d.i_traj, t_traj=d.t_traj,
                               path_weights=w / w[w > 0].mean(), group_traj=d.group_traj)
    q.set_fixed_traj_length_trap(b_all, trap)
    q.set_stopped_traj_end(stop_end)
    q.r_traj = cp.asarray(qe, dtype=cp.float64)
    st = metrics_tis._cached_max_zq_stopped(q)
    del q; cp.get_default_memory_pool().free_all_blocks()
    return st[0]

W = d.path_weights * real
ones = real.astype(float)
print(f'{n_rows} rows, exact q, stopped Z_q max |Z/se|', flush=True)
print(f'  all pieces, MC weights      {zq(W):.2f}')
print(f'  all pieces, 1 per piece     {zq(ones):.2f}')
print(f'  forward pieces only (MC)    {zq(W * ~d.mirrored_traj):.2f}')
print(f'  mirrored pieces only (MC)   {zq(W * d.mirrored_traj):.2f}', flush=True)
for e in np.unique(d.ens_traj):
    m = d.ens_traj == e
    print(f'  ensemble {e:2d} only (MC)      {zq(W * m):.2f}   ({int(np.unique(d.i_traj[m]).size)} pieces)', flush=True)
print('weight 1 per frame (uniform over the sampled paths):')
for e in np.unique(d.ens_traj):
    m = d.ens_traj == e
    print(f'  ensemble {e:2d} only (1)       {zq(ones * m):.2f}', flush=True)
pf = np.unique(d.path_weights[real & (d.ens_traj == 1)], return_counts=True)
print('ensemble 1 path weight values (value: frames):', dict(zip(np.round(pf[0], 3)[:12], pf[1][:12])))

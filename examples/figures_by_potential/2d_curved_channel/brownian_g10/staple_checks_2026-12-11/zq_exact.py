"""Stopped Z_q (max |Z/se|) of the exact committor and of every fit, under each weighting, on the same data."""
import sys
import numpy as np
import cupy as cp
exec(open('rpe_toy.py').read().split("def main():")[0])
import metrics_tis, zeq_tools

for n_rows in map(int, sys.argv[1:]):
    data_file, _ = short_run(n_rows)
    d = load(data_file)
    z = np.load(f'results/{n_rows}_11.npz')
    real = d.path_weights > 0
    W_mc = d.path_weights * real
    wA, wB, _, _ = rpe_weights(d, data_file)
    W_pc = zeq_tools.equilibrium_weights(d, RUN, 0.0, data_file=data_file, toml_file=f'{RUN}/infretis.toml') * real
    weights = {'mc': W_mc, 'rpe': wA + wB, 'pcross': W_pc}
    b_all = d.boundary0 | d.boundary1
    pe = np.r_[np.flatnonzero(np.diff(d.i_traj)), len(d.i_traj) - 1]
    stop_end = np.zeros(len(b_all), bool); stop_end[pe] = ~b_all[pe]
    longest = int(np.bincount(d.i_traj - d.i_traj.min()).max())
    trap = max(2 ** 16, longest + 2 ** 15 + 1)
    cands = {'exact': z['qe']} | {f'fit {k[2:]}': z[k] for k in z.files if k.startswith('r_')}
    print(f'\n{n_rows} rows: max |Z/se| of the stopped Z_q (rows: q evaluated; columns: weighting of the criterion)')
    print(f'{"":>16}' + ''.join(f'{w:>10}' for w in weights))
    for cname, r in cands.items():
        line = f'{cname:>16}'
        for wname, w in weights.items():
            q = optimalrcs.CommittorNE(boundary0=d.boundary0, boundary1=d.boundary1, i_traj=d.i_traj,
                                       t_traj=d.t_traj, path_weights=w / w[w > 0].mean(), group_traj=d.group_traj)
            q.set_fixed_traj_length_trap(b_all, trap)
            q.set_stopped_traj_end(stop_end)
            q.r_traj = cp.asarray(r, dtype=cp.float64)
            line += f'{metrics_tis.max_z_zq_stopped(q):10.2f}'
            del q; cp.get_default_memory_pool().free_all_blocks()
        print(line, flush=True)

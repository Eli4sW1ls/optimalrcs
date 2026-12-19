"""Do RPE path weights help the NPNEq committor fit? Toy check on the curved-channel 2D Brownian staple run (loop_cc).

A short run is emulated by taking N consecutive rows of infretis_data.txt after the burn-in. On that small run: the
loader (MC path weights, 'rejections'), the staple RPE (A and B side) and the per-frame RPE weights exactly as the
G5 notebook's rfit_weights cell; then CommittorNE fits with weights 'mc', 'rpe' (A+B equilibrium) and 'rpe_lambda'
(rpe rescaled per lambda bin to the MC total), same seeds and iterations, compared with the exact committor.

usage: python rpe_toy.py <n_rows> <seed> [<seed> ...]     -> results/<n_rows>_<seed>.npz + printed table
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import cupy as cp

REPO = '/mnt/0bf0c339-34bb-4500-a5fb-f3c2a863de29/DATA/OP_improvement/optimalrcs'
sys.path.insert(0, f'{REPO}/optimalrcs-cupy/')
sys.path.insert(0, f'{REPO}/examples/')
import optimalrcs
import tis_data
from inftools.istar.reading import calculate_infretis_weights, OrderSource
from inftools.istar.rpe import staple_rpe

FIG = f'{REPO}/examples/figures_by_potential'
sys.path.insert(0, f'{FIG}/_shared/exact_committors')
import exact_tools, lgv2d_tools

RUN = f'{FIG}/_shared/param_lambda/op_loop/loop_cc/production'
H5 = f'{RUN}/archive.h5'
LAMBDA_A, LAMBDA_B = 0.15, 0.85
BURN_IN = 0.3
HERE = os.path.dirname(os.path.abspath(__file__))
WARMUP_ITER, WARMUP_ENV, MAX_ITER, ENV, GAMMA, NY = 1000, 1, 6000, 0.01, 0.1, 6
RPE_BINS = 60


def short_run(n_rows):
    """infretis_data.txt with the header and rows [burn-in, burn-in + n_rows) of the run."""
    lines = open(f'{RUN}/infretis_data.txt').read().splitlines()
    head = [l for l in lines if l.startswith('#')]
    rows = [l for l in lines if l.strip() and not l.startswith('#')]
    s = int(BURN_IN * len(rows))
    sel = rows[s:s + n_rows]
    path = f'{HERE}/data/infretis_data_{n_rows}.txt'
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write('\n'.join(head + sel) + '\n')
    return path, len(sel)


def load(data_file):
    parser = argparse.ArgumentParser()
    tis_data.add_data_arguments(parser)
    args = parser.parse_args([RUN, '--burn-in-fraction', '0', '--weights', os.environ.get('WEIGHTING', 'rejections'), '--h5', H5,
                              '--lambda-a', str(LAMBDA_A), '--lambda-b', str(LAMBDA_B)]
                             + ([] if os.environ.get('NO_REVERSED') == '1' else ['--reversed'])
                             + ['--data-file', data_file, '--toml-file', f'{RUN}/infretis.toml'])
    d = tis_data.prepare_data(args)
    if d.X_all.shape[1] == 3:                         # lambda, y, x -> (y, x)
        d.X_all = d.X_all[:, 1:]
        d.X = d.X_all
    return d


def frame_weights(H, pnr_f, frame_k):
    """Sum of F over the hops [s, e) of each frame's path that contain its frame index (as in rfit_weights)."""
    use = np.asarray(H['F']) > 0
    hp, hs, he, hF = (np.asarray(H[k])[use] for k in ('pnr', 's', 'e', 'F'))
    hp, hs, he = hp.astype(np.int64), hs.astype(np.int64), he.astype(np.int64)
    paths = np.unique(np.r_[hp, pnr_f])
    length = np.zeros(len(paths), np.int64)
    np.maximum.at(length, np.searchsorted(paths, hp), he)
    np.maximum.at(length, np.searchsorted(paths, pnr_f), np.maximum(frame_k + 1, 0))
    offset = np.r_[0, np.cumsum(length + 1)]
    acc = np.zeros(offset[-1] + 1)
    ip = np.searchsorted(paths, hp)
    np.add.at(acc, offset[ip] + hs, hF)
    np.add.at(acc, offset[ip] + he, -hF)
    acc = np.cumsum(acc)
    ok = frame_k >= 0
    w = np.zeros(len(frame_k))
    w[ok] = acc[offset[np.searchsorted(paths, pnr_f[ok])] + frame_k[ok]]
    return np.maximum(w, 0)


def rpe_weights(d, data_file):
    wr = calculate_infretis_weights(data_file, f'{RUN}/infretis.toml', nskip=0)
    rA = staple_rpe(wr, h5_file=H5)
    rB = staple_rpe(wr, h5_file=H5, side='B')
    ps = np.r_[0, np.flatnonzero(np.diff(d.i_traj)) + 1]
    pl = np.diff(np.r_[ps, len(d.i_traj)])
    t_max = np.repeat(np.maximum.reduceat(d.t_traj, ps), pl)
    frame_k = np.where(d.mirrored_traj, t_max - d.t_traj, d.t_traj).astype(np.int64)
    pnr_f = d.group_traj.astype(np.int64)
    real = d.path_weights > 0
    key = pnr_f * (int(frame_k.max()) + 2) + (frame_k + 1)
    _, inv, nc = np.unique(np.where(real, key, -1), return_inverse=True, return_counts=True)
    copies = np.where(real, nc[inv.ravel()], 1)
    wA = frame_weights(rA.hops, pnr_f, frame_k) * real / copies
    wB = frame_weights(rB.hops, pnr_f, frame_k) * real / copies
    # frame index check
    rng = np.random.default_rng(0)
    match = []
    with OrderSource(h5_file=H5) as src:
        for p in rng.choice(len(ps), size=min(200, len(ps)), replace=False):
            sl = slice(ps[p], ps[p] + pl[p])
            o = src.get(int(pnr_f[sl][0]))
            k = frame_k[sl]
            ok = (k >= 0) & (k < len(o))
            match.append(np.mean(np.abs(o[k[ok], 0] - d.lam[sl][ok]) < 1e-6))
    return wA, wB, float(np.mean(match)), rA


def fit(d, w, seed, b_all, stop_end, trap):
    np.random.seed(seed)
    cp.random.seed(seed)
    X_cv = cp.asarray(d.X)
    comp_y = lambda: X_cv[:, np.random.randint(X_cv.shape[1])]
    q = optimalrcs.CommittorNE(boundary0=d.boundary0, boundary1=d.boundary1, i_traj=d.i_traj, t_traj=d.t_traj,
                               path_weights=w, group_traj=d.group_traj)
    q.set_fixed_traj_length_trap(b_all, trap)
    q.set_stopped_traj_end(stop_end)
    kw = dict(ny=NY, print_step=500, lazy_basis=True, save_min_metric='max_z_zq_stopped',
              metrics_print=('iter', 'max_z_zq_stopped'))
    optimalrcs.envelope_scale = WARMUP_ENV
    q.fit_transform(comp_y, gamma=GAMMA, max_iter=WARMUP_ITER, **kw)
    optimalrcs.envelope_scale = ENV
    q.fit_transform(comp_y, gamma=GAMMA, max_iter=MAX_ITER, **kw)
    r = cp.asnumpy(q.r_traj)
    zqs = float(q.metrics_history['max_z_zq_stopped'][-1])
    del q, X_cv
    cp.get_default_memory_pool().free_all_blocks()
    return r, zqs


def main():
    n_rows = int(sys.argv[1])
    seeds = [int(s) for s in sys.argv[2:]] or [11]
    data_file, n = short_run(n_rows)
    d = load(data_file)
    EX = dict(np.load(f'{FIG}/2d_curved_channel/exact/q_exact_h0.0015.npz'))
    qe = np.clip(exact_tools.eval_q_brownian_2d(lgv2d_tools.cc_force, EX, d.X_all[:, 0], d.X_all[:, 1]), 0, 1)
    qe[d.X_all[:, 0] <= LAMBDA_A], qe[d.X_all[:, 0] >= LAMBDA_B] = 0, 1
    wA, wB, match, rA = rpe_weights(d, data_file)
    real = d.path_weights > 0
    W_mc = d.path_weights * real
    W_eq = wA + wB
    edges = np.linspace(LAMBDA_A, LAMBDA_B, RPE_BINS + 1)
    bw = np.clip(np.searchsorted(edges, d.lam, side='right') - 1, 0, RPE_BINS - 1)
    mc_b = np.bincount(bw, W_mc, RPE_BINS)
    rp_b = np.bincount(bw, W_eq, RPE_BINS)
    sc = np.where(rp_b > 0, mc_b / np.maximum(rp_b, 1e-300), 0)
    W_rl = np.where(rp_b[bw] > 0, W_eq * sc[bw], W_mc)
    import zeq_tools
    W_pc = zeq_tools.equilibrium_weights(d, RUN, 0.0, data_file=data_file, toml_file=f'{RUN}/infretis.toml')
    weights = {'mc': W_mc, 'rpe': W_eq, 'rpe_lambda': W_rl, 'pcross': W_pc * real}
    keep = os.environ.get('RPE_TOY_WEIGHTS')          # e.g. 'pcross' or 'mc,pcross'; default: all
    if keep:
        weights = {k: v for k, v in weights.items() if k in keep.split(',')}
    weights = {k: v / v[v > 0].mean() for k, v in weights.items()}

    b_all = d.boundary0 | d.boundary1
    pe = np.r_[np.flatnonzero(np.diff(d.i_traj)), len(d.i_traj) - 1]
    stop_end = np.zeros(len(b_all), bool)
    stop_end[pe] = ~b_all[pe]
    longest = int(np.bincount(d.i_traj - d.i_traj.min()).max())
    trap = max(2 ** 16, longest + 2 ** 15 + 1)
    info = dict(n_rows=n, frames=len(d.lam), pieces=int(d.i_traj.max() + 1), paths=len(np.unique(d.group_traj)),
                frame_index_match=match, pcross=float(rA.pcross),
                rpe_weighted=float(np.mean(W_eq[real] > 0)),
                mc_weight_without_rpe=float(W_mc[real & (W_eq == 0)].sum() / W_mc.sum()))
    print(json.dumps(info), flush=True)
    os.makedirs(f'{HERE}/results', exist_ok=True)
    for seed in seeds:
        out = dict(qe=qe, lam=d.lam, X=d.X_all, W_mc=W_mc, W_eq=W_eq, wA=wA, b0=d.boundary0, b1=d.boundary1,
                   info=json.dumps(info))
        for name, w in weights.items():
            t0 = time.time()
            r, zqs = fit(d, w, seed, b_all, stop_end, trap)
            out[f'r_{name}'] = r
            out[f'zqs_{name}'] = zqs
            print(f'n_rows {n} seed {seed} {name}: zqs {zqs:.2f}, {time.time() - t0:.0f} s', flush=True)
        fn = f'{HERE}/results/{n_rows}{os.environ.get("TAG", "")}_{seed}.npz'
        if os.path.exists(fn):                       # add to an earlier run of the same data and seed
            old = dict(np.load(fn))
            old.update(out)
            out = old
        np.savez(fn, **out)


if __name__ == '__main__':
    main()

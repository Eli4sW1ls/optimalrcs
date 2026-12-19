"""Is the stopped Z_q of the exact committor ~1 on staple-like pieces cut from brute-force MD?

Curved channel, overdamped Euler-Maruyama exactly as the exact committor (mu = dt/gamma = 0.0005, kT = 0.05, A: y <=
0.15, B: y >= 0.85, every step stored). Pieces: from randomly chosen crossings of each interface (loop_cc's interface
values, applied to y), forward from the first frame past the crossing, stopped at the first completed staple turn
(the running extremum has passed >= 2 interfaces beyond the start, then the trajectory recrosses the second-to-last
of them) or in A/B or at MAXLEN; mirrored pieces backwards from the frame before the crossing, same rule. Every
piece start depends only on the past, so for the true committor the stopped Z_q must be consistent with 0.

usage: python md_staple.py [pieces_per_interface]
"""
import sys
import time
import numpy as np
import cupy as cp

REPO = '/mnt/0bf0c339-34bb-4500-a5fb-f3c2a863de29/DATA/OP_improvement/optimalrcs'
sys.path.insert(0, f'{REPO}/optimalrcs-cupy/')
FIG = f'{REPO}/examples/figures_by_potential'
sys.path.insert(0, f'{FIG}/_shared/exact_committors')
import optimalrcs
import metrics_tis
import exact_tools, lgv2d_tools

W, N_STEPS, BURN = 1024, 250_000, 20_000
MU, KT = 0.0005, 0.05
A, B = 0.15, 0.85
INTF = np.array([0.15, 0.3272018384584429, 0.46140873296272533, 0.563271063631219, 0.6510032776425928,
                 0.7220280499951718, 0.7753550715275799, 0.8135874251285239, 0.8332234415780052,
                 0.8416728389511936, 0.8463946251518616, 0.85])
K = int(sys.argv[1]) if len(sys.argv) > 1 else 300
MAXLEN = 20000
import os
REVERSE_WINDOWS = os.environ.get('REVERSE_WINDOWS') == '1'
rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 1)

step = cp.ElementwiseKernel(
    'float64 y, float64 x, float64 ny, float64 nx, float64 mu, float64 sig', 'float64 y2, float64 x2',
    '''
    double s = (y - 0.5) / 0.4;
    double c = -0.15 + 0.3 * (s + 1) / 2 + 0.2 * (1 - s * s);
    double dc = 0.15 - 0.4 * s;
    double n = x - c;
    double fy = -(4 * 0.2 * s * (s * s - 1) - 15.0 * n * dc) / 0.4;
    double fx = -15.0 * n;
    y2 = y + mu * fy + sig * ny;
    x2 = x + mu * fx + sig * nx;
    ''', 'em_step')


def simulate():
    sig = np.sqrt(2 * KT * MU)
    y = cp.full(W, 0.1)
    x = cp.full(W, -0.15 + 0.3 * ((0.1 - 0.5) / 0.4 + 1) / 2 + 0.2 * (1 - ((0.1 - 0.5) / 0.4) ** 2))
    g = cp.random.default_rng(int(np.random.randint(1 << 30)))
    Y = np.empty((W, N_STEPS), np.float32)
    Xx = np.empty((W, N_STEPS), np.float32)
    chunk = 10000
    bufy, bufx = cp.empty((chunk, W)), cp.empty((chunk, W))
    for t in range(BURN):
        nz = g.standard_normal((2, W))
        y, x = step(y, x, nz[0], nz[1], MU, sig)
    for c0 in range(0, N_STEPS, chunk):
        nz = g.standard_normal((chunk, 2, W))
        for k in range(chunk):
            y, x = step(y, x, nz[k, 0], nz[k, 1], MU, sig)
            bufy[k], bufx[k] = y, x
        Y[:, c0:c0 + chunk] = cp.asnumpy(bufy.T)
        Xx[:, c0:c0 + chunk] = cp.asnumpy(bufx.T)
    return Y, Xx


def stop_index(seq):
    """First index (>= 1) where the piece stops: A/B, or a completed turn in either direction; None if not within seq."""
    s0 = seq[0]
    ab = np.flatnonzero((seq[1:] <= A) | (seq[1:] >= B))
    cands = [ab[0] + 1] if len(ab) else []
    j_up = np.searchsorted(INTF, s0, side='left')           # first interface >= s0
    j_dn = np.searchsorted(INTF, s0, side='right') - 1      # last interface <= s0
    cmax = np.maximum.accumulate(seq)
    k = np.searchsorted(INTF, cmax, side='right') - 1       # highest interface <= running max
    ok = (k - 1 >= j_up) & (seq <= INTF[np.clip(k - 1, 0, len(INTF) - 1)])
    ok[0] = False
    i = np.flatnonzero(ok)
    if len(i):
        cands.append(i[0])
    cmin = np.minimum.accumulate(seq)
    k = np.searchsorted(INTF, cmin, side='left')             # lowest interface >= running min
    ok = (k + 1 <= j_dn) & (seq >= INTF[np.clip(k + 1, 0, len(INTF) - 1)])
    ok[0] = False
    i = np.flatnonzero(ok)
    if len(i):
        cands.append(i[0])
    return min(cands) if cands else None


def main():
    t0 = time.time()
    Y, X = simulate()
    print(f'MD: {W} walkers x {N_STEPS} steps in {time.time() - t0:.0f} s; '
          f'time in (A, B) {np.mean((Y > A) & (Y < B)):.3f}', flush=True)
    pieces = []                                              # (walker, start, stop, direction of time, group)
    grp = 0
    for i, M in enumerate(INTF[:-1]):
        side = Y > M
        w_idx, t_idx = np.nonzero(side[:, 1:] != side[:, :-1])   # crossing between t and t + 1
        inside = (Y[w_idx, t_idx] > A) | (Y[w_idx, t_idx + 1] > A)
        w_idx, t_idx = w_idx[inside], t_idx[inside]
        sel = rng.choice(len(w_idx), size=min(K, len(w_idx)), replace=False)
        for w, t in zip(w_idx[sel], t_idx[sel]):
            f_seq = Y[w, t + 1:t + 1 + MAXLEN].astype(float)       # forward from the first frame past M
            e = stop_index(f_seq)
            e = len(f_seq) - 1 if e is None else e
            pieces.append((w, t + 1, t + 1 + e, +1, grp))
            b_seq = Y[w, max(t - MAXLEN + 1, 0):t + 1][::-1].astype(float)  # backward from the frame before
            e = stop_index(b_seq)
            e = len(b_seq) - 1 if e is None else e
            pieces.append((w, t, t - e, -1, grp))
            grp += 1
    ys, xs, it, tt, gg, mir = [], [], [], [], [], []
    for p, (w, s, e, d, g) in enumerate(pieces):
        idx = np.arange(s, e + d, d)
        ys.append(Y[w, idx]); xs.append(X[w, idx])
        it.append(np.full(len(idx), p)); tt.append(np.arange(len(idx))); gg.append(np.full(len(idx), g))
        mir.append(np.full(len(idx), d < 0))
    y, x = np.concatenate(ys).astype(float), np.concatenate(xs).astype(float)
    i_traj, t_traj, group, mirrored = map(np.concatenate, (it, tt, gg, mir))
    b0, b1 = y <= A, y >= B
    EX = dict(np.load(f'{FIG}/2d_curved_channel/exact/q_exact_h0.0015.npz'))
    qe = np.clip(exact_tools.eval_q_brownian_2d(lgv2d_tools.cc_force, EX, y, x), 0, 1)
    qe[b0], qe[b1] = 0, 1
    b_all = b0 | b1
    pe = np.r_[np.flatnonzero(np.diff(i_traj)), len(i_traj) - 1]
    stop_end = np.zeros(len(y), bool)
    stop_end[pe] = ~b_all[pe]
    lens = np.diff(np.r_[0, pe + 1])
    print(f'{len(pieces)} pieces, {len(y)} frames; piece length median {np.median(lens):.0f}, max {lens.max()}; '
          f'{stop_end.sum()} stopped at a turn/maxlen, {len(pe) - stop_end.sum()} in A/B', flush=True)
    trap = max(2 ** 16, int(lens.max()) + 2 ** 15 + 1)

    def zq(w, r=qe):
        q = optimalrcs.CommittorNE(boundary0=b0, boundary1=b1, i_traj=i_traj, t_traj=t_traj,
                                   path_weights=w / w[w > 0].mean(), group_traj=group)
        q.set_fixed_traj_length_trap(b_all, trap)
        q.set_stopped_traj_end(stop_end)
        q.r_traj = cp.asarray(r, dtype=cp.float64)
        v = metrics_tis.max_z_zq_stopped(q)
        del q
        cp.get_default_memory_pool().free_all_blocks()
        return v

    one = np.ones(len(y))
    print('exact q, stopped Z_q max |Z/se| (weight 1 per frame):')
    print(f'  all pieces          {zq(one):.2f}')
    print(f'  forward pieces      {zq(one * ~mirrored):.2f}')
    print(f'  mirrored pieces     {zq(one * mirrored):.2f}')
    rq = np.clip(qe + 0.05 * np.sin(np.pi * qe), 0, 1)
    print(f'  control, q + 0.05 sin(pi q), all pieces: {zq(one, rq):.2f}  (should be clearly > 2)', flush=True)
    # null level: plain forward MD windows of the median piece length from random starts (fixed-length stop)
    L = int(np.median(lens)) * 2
    n_win = len(y) // L
    ws = rng.integers(0, W, n_win)
    ts = rng.integers(0, N_STEPS - L, n_win)
    idx = ts[:, None] + np.arange(L)[None, :]
    if REVERSE_WINDOWS:
        idx = idx[:, ::-1]                                 # time-reversed windows: tests the reversibility of the dynamics
    yw = Y[ws[:, None], idx].ravel().astype(float)
    xw = X[ws[:, None], idx].ravel().astype(float)
    iw = np.repeat(np.arange(n_win), L)
    tw = np.tile(np.arange(L), n_win)
    b0w, b1w = yw <= A, yw >= B
    qw = np.clip(exact_tools.eval_q_brownian_2d(lgv2d_tools.cc_force, EX, yw, xw), 0, 1)
    qw[b0w], qw[b1w] = 0, 1
    pew = np.r_[np.flatnonzero(np.diff(iw)), len(iw) - 1]
    sew = np.zeros(len(yw), bool)
    sew[pew] = ~(b0w | b1w)[pew]
    q = optimalrcs.CommittorNE(boundary0=b0w, boundary1=b1w, i_traj=iw, t_traj=tw, path_weights=np.ones(len(yw)),
                               group_traj=iw)
    q.set_fixed_traj_length_trap(b0w | b1w, max(2 ** 16, L + 2 ** 15 + 1))
    q.set_stopped_traj_end(sew)
    q.r_traj = cp.asarray(qw)
    print(f'  null: {n_win} plain MD windows{" (time-reversed)" if REVERSE_WINDOWS else ""} of {L} frames ({len(yw)} frames): {metrics_tis.max_z_zq_stopped(q):.2f}',
          flush=True)
    del q
    cp.get_default_memory_pool().free_all_blocks()
    np.savez_compressed(f'md_staple_K{K}.npz', y=y, x=x, i_traj=i_traj, t_traj=t_traj, group=group,
                        mirrored=mirrored, qe=qe)


if __name__ == '__main__':
    main()

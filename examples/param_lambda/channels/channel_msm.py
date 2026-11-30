"""Channel-resolved iSTAR MSM of a StapleTIS run: the crossing probability per reaction channel, from one run.

    python -m channels.channel_msm <run dir> --map <channel_map.npz> [--cv-cols 2 3]    (labels from find_channels)
    python -m channels.channel_msm <run dir> --labels wq_band                           (WQ reference labels)

Why. In a partial-path run the channel mix of the sampled paths is not the physical one: the paths of an ensemble do
not exchange channels (op_loop_channels.md §1), and the reactive A -> B paths are not what the rate is computed
from. The weighted share of reactive paths (2d_wolfe_quapp/channels_prod.py) gave 4% x0-first on the wq2
production against 25% in MD. The physical mix comes out of the MSM, if the MSM carries the channel itself.

Model. Every path gets one label: 0 (common) if its max lambda < lambda_s, else its channel c. The iSTAR states
"turned at lambda_i, heading right / left" are split by channel for i >= s: a transition out of (i, c) uses only
the label-c paths that start with a turn at i (tistools' q[i][k] ratios on the label-c cells); a transition from a
common turn i < s across lambda_s goes into channel c with q_c[i][s] = W(label c, reached s) / W(all, reached
s - 1). So the sampled channel mix enters only at the split, in the ensembles around lambda_s; above it each channel
has its own local crossing probabilities and the chain propagates the mix. P(B_c) = the probability to reach B
through channel c from [0->] before A; sum_c P(B_c) is the channel-resolved P_cross, the rate per channel is the
run's rate x P(B_c) / P_cross(lumped) (the flux is the same). With s = N-1 (no channel states) this is exactly
inftools' compute_plocs P_cross.

Labels. `--map`: a find_channels ChannelMap evaluated on the path's frames; the path takes the channel with the
largest summed vote share over its confident frames (all frames if none). `wq_band`: the sign of x0 where the path
crosses x1 = 0 nearest to its highest frame (the MD definition of 2d_wolfe_quapp/exact/channels_md.json), else the
side of the A-B line x0 + 0.767 x1 = 0 at the path's largest distance from it.

Errors: the run is cut into `--blocks` contiguous blocks of path-table rows; the error is the standard error of the
block estimates. Output: <run dir>/channel_msm.json.
"""
import argparse
import contextlib
import io
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PARAM_LAMBDA = os.path.dirname(HERE)
sys.path.insert(0, PARAM_LAMBDA)


def load(run_dir, burn_in=0.1):
    """(PathTable, pnr per row, {pnr: order array [lambda, cv_0, ...]}) of a staple run."""
    from loop import env
    env.put_on_path()
    from inftools.istar.reading import calculate_infretis_weights, OrderSource
    from inftools.istar.weights import PathTable
    from loop.backends import infretis_backend as be
    data_file, toml_file = os.path.join(run_dir, 'infretis_data.txt'), os.path.join(run_dir, 'infretis.toml')
    with contextlib.redirect_stdout(io.StringIO()):
        n_rows = sum(1 for line in open(data_file) if line.strip() and not line.startswith('#'))
        wr = calculate_infretis_weights(data_file, toml_file, nskip=int(burn_in * n_rows), verbose=False)
    table = PathTable(wr)
    pnr = np.asarray(wr['path_data']['pnr']).ravel().astype(int)
    orders = {}
    with OrderSource(load_dir=os.path.join(run_dir, 'load'), h5_file=be.order_h5(run_dir)) as src:
        for p in np.unique(pnr):
            o = src.get(int(p))
            if o is not None:
                orders[int(p)] = np.asarray(o, float)
    return table, pnr, orders


def lumped_pcross(table):
    from inftools.istar.msm import compute_plocs
    with contextlib.redirect_stdout(io.StringIO()):
        return float(compute_plocs(table)[-1])


# -- path labels ----------------------------------------------------------------------------------------------------
def path_channels_map(orders, cmap, cv_cols):
    """{pnr: channel} from a ChannelMap; cv_cols index the order array (0 = lambda)."""
    pn = sorted(orders)
    frames = np.concatenate([orders[p][:, cv_cols] for p in pn])
    off = np.r_[0, np.cumsum([len(orders[p]) for p in pn])]
    lab, _ = cmap(frames)
    P, _ = cmap.probs(frames) if cmap.thr is not None else (
        np.stack([(lab == c).astype(float) for c in range(1, cmap.n_ch + 1)], 1), None)
    out = {}
    for n, p in enumerate(pn):
        sl = slice(off[n], off[n + 1])
        conf = lab[sl] > 0
        v = P[sl][conf].sum(0) if conf.any() else P[sl].sum(0)
        out[p] = int(np.argmax(v)) + 1
    return out


def path_channels_wq_band(orders, k_line=0.767):
    """{pnr: 1 x1-first | 2 x0-first} by the WQ MD definition (order columns: lambda, s, x0, x1)."""
    out = {}
    for p, o in orders.items():
        x0, x1 = o[:, 2], o[:, 3]
        cr = np.flatnonzero(x1[:-1] * x1[1:] <= 0)
        if len(cr):
            j = cr[np.argmin(np.abs(cr - int(np.argmax(o[:, 0]))))]
            out[p] = 1 if 0.5 * (x0[j] + x0[j + 1]) < 0 else 2
        else:
            dd = x0 + k_line * x1
            out[p] = 1 if dd[int(np.argmax(np.abs(dd)))] < 0 else 2
    return out


def row_labels(pnr, orders, chan_of_path, lam_s):
    """Per path-table row: 0 if max lambda < lam_s (or no data), else the path's channel."""
    out = np.zeros(len(pnr), int)
    for r, p in enumerate(pnr):
        o = orders.get(int(p))
        if o is not None and o[:, 0].max() >= lam_s:
            out[r] = chan_of_path.get(int(p), 0)
    return out


# -- MSM ------------------------------------------------------------------------------------------------------------
def weight_mats(table, mask, N):
    """Weight matrices {ensemble: (N, N)} of the rows in mask (PathTable cells)."""
    wm = {e: np.zeros((N, N)) for e in range(N)}
    wm[0][0, 0] = table.weight_k[table.is_ens0 & mask, 0].sum()
    for e, rows, jm, km, w in table._cells(table.n_paths, N):
        m = mask[rows]
        np.add.at(wm[e], (jm[m], km[m]), w[m])
    return wm


def _fw(wm, i, k, N, wm_den=None):
    """tistools q[i][k] for i < k: sum_pe w[pe][i][k:] / sum_pe w_den[pe][i][k-1:], pe = i+1..k."""
    wm_den = wm if wm_den is None else wm_den
    num = den = 0.0
    for pe in range(i + 1, min(k, N - 1) + 1):
        num += wm[pe][i][k:].sum()
        den += wm_den[pe][i][k - 1:].sum()
    return num, den


def _bw(wm, i, k, N):
    """tistools q[i][k] for i > k."""
    num = den = 0.0
    for pe in range(k + 2, min(i + 1, N - 1) + 1):
        num += wm[pe][i][:k + 1].sum()
        den += wm[pe][i][:k + 2].sum()
    return num, den


def channel_msm(table, labels, s, n_ch, use=None):
    """P(B_c), c = 1..n_ch, from [0->] (a single lumped P(B) for s >= N-1); use: row mask. A ratio without
    label-c paths in its denominator falls back to the lumped one (counted in `fallbacks`)."""
    N = table.n_int
    use = np.ones(table.n_paths, bool) if use is None else use
    W_all = weight_mats(table, use, N)
    if s >= N - 1:
        chans, W = [0], {0: W_all}
    else:
        chans = list(range(1, n_ch + 1))
        W = {c: weight_mats(table, use & (labels == c), N) for c in chans}
    nfb = [0]

    def fw(c, i, k, den_all=False):
        num, den = _fw(W[c], i, k, N, W_all if den_all else None)
        if den <= 0:
            nfb[0] += 1
            num, den = _fw(W_all, i, k, N)
        return num / den if den > 0 else 0.0

    def fw_all(i, k):
        num, den = _fw(W_all, i, k, N)
        return num / den if den > 0 else 0.0

    def bw(c, i, k):
        num, den = _bw(W[c] if c else W_all, i, k, N)
        if den <= 0 and c:
            nfb[0] += 1
            num, den = _bw(W_all, i, k, N)
        return num / den if den > 0 else 0.0

    idx = {}

    def st(kind, i, c):
        key = (kind, i, c if i >= s else 0)
        return idx.setdefault(key, len(idx))

    A, OUT = st('A', 0, 0), st('R', 0, 0)
    Bs = {c: st('B', N - 1, c) for c in chans}
    T = {}

    def add(a, b, p):
        T[(a, b)] = T.get((a, b), 0.0) + p

    for i in range(0, N - 1):                                   # forward, from a turn at i
        if i >= s:
            for ci in chans:
                a, prod = st('R', i, ci), 1.0
                for k in range(i + 1, N):
                    prod *= fw(ci, i, k)
                    if k == N - 1:
                        add(a, Bs[ci], prod)
                    else:
                        add(a, st('L', k, ci), prod * (1 - fw(ci, i, k + 1)))
            continue
        a = OUT if i == 0 else st('R', i, 0)
        if i == 0:
            add(a, A, 1 - fw_all(0, 1))
        prod = 1.0
        for k in range(i + 1, s):                               # common part
            prod *= fw_all(i, k)
            q_next = fw_all(i, k + 1) if k + 1 < s else sum(fw(c, i, s, den_all=True) for c in chans)
            add(a, st('L', k, 0), prod * (1 - q_next))
        for c in chans:                                         # across lambda_s into channel c
            pc = prod * fw(c, i, s, den_all=True)
            for k in range(s, N):
                if k > s:
                    pc *= fw(c, i, k)
                if k == N - 1:
                    add(a, Bs[c], pc)
                else:
                    add(a, st('L', k, c), pc * (1 - fw(c, i, k + 1)))
    for i in range(1, N - 1):                                   # backward, from a turn at i
        for ci in (chans if i >= s else [0]):
            a, prod = st('L', i, ci), 1.0
            c_use = ci if i >= s else 0
            for k in range(i - 1, -1, -1):
                prod *= bw(c_use, i, k)
                if k == 0:
                    add(a, A, prod)
                else:
                    add(a, st('R', k, ci), prod * (1 - bw(c_use, i, k - 1)))
    n = len(idx)
    M = np.zeros((n, n))
    for (x, y), p in T.items():
        M[x, y] += p
    absorb = [A] + [Bs[c] for c in chans]
    trans = [x for x in range(n) if x not in absorb]
    X = np.linalg.solve(np.eye(len(trans)) - M[np.ix_(trans, trans)], M[np.ix_(trans, absorb)])
    row = X[trans.index(OUT)]
    return dict(PB=[float(v) for v in row[1:]], PA=float(row[0]),
                max_rowsum_dev=float(np.abs(M[trans].sum(1) - 1).max()), fallbacks=nfb[0])


def analyse(run_dir, chan_of_path, n_ch, splits=None, n_blocks=5, burn_in=0.1, loaded=None):
    table, pnr, orders = loaded or load(run_dir, burn_in)
    N, I = table.n_int, table.interfaces
    p_lumped = lumped_pcross(table)
    rate = None
    rj = os.path.join(run_dir, 'rates.json')
    if os.path.isfile(rj):
        rate = json.load(open(rj)).get('rate_per_time')
    blk = np.minimum((np.arange(table.n_paths) * n_blocks) // table.n_paths, n_blocks - 1)
    rows = []
    for s in (splits or range(1, N - 1)):
        lab = row_labels(pnr, orders, chan_of_path, I[s])
        r = channel_msm(table, lab, s, n_ch)
        pb = np.array(r['PB'])
        shares_b, ratio_b = [], []
        for b in range(n_blocks):
            m = blk == b
            rb = np.array(channel_msm(table, lab, s, n_ch, use=m)['PB'])
            shares_b.append((rb / rb.sum()).tolist())
            ratio_b.append(float(rb.sum()))
        shares_b = np.array(shares_b)
        row = dict(s=int(s), lambda_s=float(I[s]), PB=pb.tolist(), pcross=float(pb.sum()),
                   pcross_over_lumped=float(pb.sum() / p_lumped), share=(pb / pb.sum()).tolist(),
                   share_err=(shares_b.std(0, ddof=1) / np.sqrt(n_blocks)).tolist(), share_blocks=shares_b.tolist(),
                   max_rowsum_dev=r['max_rowsum_dev'], fallbacks=r['fallbacks'],
                   labelled_rows=[int((lab == c).sum()) for c in range(1, n_ch + 1)])
        if rate is not None:
            row['rate_per_time'] = [float(rate * v / p_lumped) for v in pb]
        rows.append(row)
    return dict(run=run_dir, n_rows=int(table.n_paths), interfaces=[float(v) for v in I], pcross_lumped=p_lumped,
                rate_per_time_lumped=rate, n_blocks=n_blocks, splits=rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('run')
    ap.add_argument('--labels', choices=['map', 'wq_band'], default='map')
    ap.add_argument('--map', help='channel_map.npz of find_channels (for --labels map)')
    ap.add_argument('--cv-cols', type=int, nargs='+', default=[2, 3],
                    help='order-array columns the map was built on (0 = lambda; WQ: 2 3 = x0 x1)')
    ap.add_argument('--splits', type=int, nargs='+', help='split interfaces s (default: all 1..N-2)')
    ap.add_argument('--blocks', type=int, default=5)
    ap.add_argument('--burn-in', type=float, default=0.1)
    ap.add_argument('--out', help='output json (default <run>/channel_msm[_<labels>].json)')
    a = ap.parse_args()
    loaded = load(a.run, a.burn_in)
    if a.labels == 'map':
        from channels.find_channels import ChannelMap
        cmap = ChannelMap.load(a.map)
        chan, n_ch = path_channels_map(loaded[2], cmap, a.cv_cols), cmap.n_ch
    else:
        chan, n_ch = path_channels_wq_band(loaded[2]), 2
    res = analyse(a.run, chan, n_ch, a.splits, a.blocks, a.burn_in, loaded)
    res['labels'] = a.labels if a.labels != 'map' else f'map {a.map}'
    out = a.out or os.path.join(a.run, f'channel_msm_{a.labels}.json')
    with open(out, 'w') as f:
        json.dump(res, f, indent=1)
    print(f"{a.run}: {res['n_rows']} rows, lumped P_cross {res['pcross_lumped']:.4e}, labels {res['labels']}")
    for r in res['splits']:
        sh = ', '.join(f'{v:.3f} +- {e:.3f}' for v, e in zip(r['share'], r['share_err']))
        print(f"  s={r['s']} (lambda {r['lambda_s']:.3f}): P_cross {r['pcross_over_lumped']:.3f} x lumped; "
              f"shares {sh}; fallbacks {r['fallbacks']}, rowsum dev {r['max_rowsum_dev']:.0e}")
    print(f'-> {out}')


if __name__ == '__main__':
    main()

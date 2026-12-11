"""Staple MSM with the turn states split by a CV label (memory test for the iSTAR / RPE MSM).

The RPE's MSM (inftools.istar.rpe) has one state per turn: "turned at interface i, heading left or right". A hop is
drawn from the class of its start state, whatever the configuration at the turn. If that configuration matters
beyond lambda (e.g. a wet or a dry cavity), the chain averages it away, and its committor and visit numbers are
biased.

Here every turn state s is split by a label l of the configuration at the turn: the hop's start turn has the label
of its first frame s, its end turn that of frame e (the next hop's first frame; e - 1 at the end of the path). No
new WHAM is needed: within a class the WHAM weights W(X) estimate the class-conditional hop distribution, so
conditioning on the start label is a renormalisation over the hops with that label:

    P((s, l) -> (s', l')) = sum W over hops with start state s, start label l, end state s', end label l'
                            / sum W over hops with start state s, start label l.

[0-] (in A) and B carry no label; [0-] -> ([0->], l) with the label distribution of the exits from A. A split state
without sampled hops takes the transitions of its unsplit state. With a single label the matrix is the RPE's own
(tested). Committor h(s, l), visits nu(s, l) per A -> B event and the RPE weights F(X) = nu(s, l) W(X) / sum W over
(s, l) follow as in inftools.istar.rpe.
"""
import numpy as np
from inftools.istar.rpe import absorbing_solve


def hop_labels(rpe, source, label_fn, edges=None):
    """Start and end labels of every hop (label_fn(order) -> int label per frame, order without the time column),
    and, with `edges`, the per-hop lambda histogram counts (n_hops, len(edges) - 1). Reads every path once."""
    H = rpe.hops
    n = len(H['a'])
    l_start = np.zeros(n, int)
    l_end = np.zeros(n, int)
    counts = None if edges is None else np.zeros((n, len(edges) - 1))
    by_pnr = {}
    for i in range(n):
        by_pnr.setdefault(int(H['pnr'][i]), []).append(i)
    for pnr, rows in by_pnr.items():
        order = source.get(pnr)
        if order is None:
            continue
        lab = np.asarray(label_fn(order), int)
        L = len(lab)
        for i in rows:
            s, e = int(H['s'][i]), int(H['e'][i])
            l_start[i] = lab[min(s, L - 1)]
            l_end[i] = lab[min(e, L - 1)]
            if counts is not None:
                counts[i] = np.histogram(order[s:e, 0], edges)[0]
    return l_start, l_end, counts


def split_msm(rpe, l_start, l_end, n_labels):
    """MSM on (state, label). Returns a dict with the transition matrix 'M', the state index 'idx' (s, l) -> row,
    committor 'h', visits 'nu', per-hop 'F' and 'h_hop' (committor of the hop's end), and 'pcross'."""
    H = rpe.hops
    NS = len(rpe.M)
    B = NS - 1
    st, es, W = H['state'], H['end_state'], H['W']
    lab_s = np.where((st <= 0), 0, l_start)                 # [0-] carries no label
    lab_e = np.where((es <= 0) | (es == B), 0, l_end)       # A and B carry no label
    # rows: [0-] = 0, (s, l) for 1 <= s < B, B last
    idx = {(0, 0): 0}
    for s in range(1, B):
        for l in range(n_labels):
            idx[(s, l)] = len(idx)
    idx[(B, 0)] = len(idx)
    n = len(idx)
    M = np.zeros((n, n))
    ok = (st >= 1) & (es >= 0) & (W > 0)
    # unsplit transitions with the end label resolved: used for split states without hops
    for s in range(1, B):
        m_s = ok & (st == s)
        tot_s = W[m_s].sum()
        for l in range(n_labels):
            m = m_s & (lab_s == l)
            src, tot = (m, W[m].sum()) if W[m].sum() > 0 else (m_s, tot_s)
            row = idx[(s, l)]
            if tot > 0:
                for i in np.flatnonzero(src):
                    M[row, idx[(es[i], lab_e[i] if 0 < es[i] < B else 0)]] += W[i] / tot
            else:                                            # state never sampled: the RPE's own fallback row
                for s2 in np.flatnonzero(rpe.M[s] > 0):
                    M[row, idx[(s2, 0)]] += rpe.M[s, s2]
    # [0-] -> [0->] with the label distribution of the exits from A
    m1 = ok & (st == 1)
    w1 = np.array([W[m1 & (lab_s == l)].sum() for l in range(n_labels)])
    for l in range(n_labels):
        M[0, idx[(1, l)]] = w1[l] / w1.sum() if w1.sum() > 0 else (1.0 if l == 0 else 0.0)
    M[-1, 0] = 1.0
    # committor and visits
    T = np.arange(1, n - 1)
    h = np.zeros(n)
    h[-1] = 1.0
    h[T] = absorbing_solve(M, T, M[T, -1])
    G = absorbing_solve(M, np.arange(n - 1), np.eye(n - 1))
    nu = np.append(G[0], 1.0)
    # per-hop weights and committors
    row_s = np.array([idx.get((int(s), int(l)), -1) if s >= 0 else -1 for s, l in zip(st, lab_s)])
    row_e = np.array([idx.get((int(s), int(l) if 0 < s < B else 0), -1) if s >= 0 else -1 for s, l in zip(es, lab_e)])
    sub = np.zeros(n)
    np.add.at(sub, row_s[row_s >= 0], W[row_s >= 0])
    F = np.zeros(len(st))
    good = row_s >= 0
    F[good] = nu[row_s[good]] * W[good] / np.maximum(sub[row_s[good]], 1e-300)
    z = H['a'] == -1
    F[z] = nu[0] * W[z] / max(W[z].sum(), 1e-300) / rpe.xi
    h_hop = np.where(row_e >= 0, h[np.maximum(row_e, 0)], 0.0)
    pcross = float(M[0, 1:-1] @ h[1:-1])
    return {'M': M, 'idx': idx, 'h': h, 'nu': nu, 'F': F, 'h_hop': h_hop, 'pcross': pcross, 'w_exit': w1}


def state_table(rpe, res, n_labels, label_names=None):
    """Committor per turn state and label: rows (interface, heading), columns per label h and the label's share of
    the hops starting there (W-weighted)."""
    H = rpe.hops
    N = rpe.N
    names = label_names or [str(l) for l in range(n_labels)]
    rows = []
    for s in range(1, len(rpe.M) - 1):
        if s == 1:
            intf, head = 0, 'right (exit A)'
        elif s <= N - 1:
            intf, head = s - 1, 'right'
        else:
            intf, head = s - N + 1, 'left'
        r = {'state': s, 'interface': intf, 'lambda': float(rpe.interfaces[intf]), 'heading': head,
             'h_unsplit': float(rpe.h_states[s])}
        for l in range(n_labels):
            r[f'h_{names[l]}'] = float(res['h'][res['idx'][(s, l)]])
        rows.append(r)
    return rows

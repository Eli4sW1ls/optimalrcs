"""Channel-resolved crossing probabilities of a production run.
    python channel_pcross.py <production dir>
Per ensemble e>=1 (interface I[e-1], next I[e]): weights w = path_f/path_w of that ensemble; channel label of a path =
sign(x0 + 0.767 x1) at its first crossing of I[e-1] (line A-B; <0: x1-first side, >0: x0-first side).
p_c(e) = W(reach I[e], label c) / W(label c).  Also: how often the label at the first crossing agrees with the final channel.
"""
import os, sys, json
import numpy as np
d = sys.argv[1]
I = json.load(open(os.path.join(d, 'rates.json')))['interfaces']
K = 0.767
rows = []
for line in open(os.path.join(d, 'infretis_data.txt')):
    if line.startswith('#'):
        if 'xxx' in line:
            n = sum(1 for t in line.split() if t.isdigit() and len(t) == 3)
        continue
    t = line.split(); vals = t[5:]
    f = np.array([0.0 if v == '----' else float(v) for v in vals[:n]])
    w = np.array([0.0 if v == '----' else float(v) for v in vals[n:2 * n]])
    wt = np.where(w > 0, f / np.where(w > 0, w, 1), 0)
    rows.append((int(t[0]), t[4], wt))
W = np.zeros((n, 2)); R = np.zeros((n, 2)); C = np.zeros((n, 2), int)
agree = np.zeros((n, 2)); tot_re = np.zeros((n, 2))
for pn, pt, wt in rows:
    if wt[1:].sum() <= 0:
        continue
    o = np.loadtxt(os.path.join(d, 'load', str(pn), 'order.txt'))
    lam, x0, x1 = o[:, 1], o[:, 3], o[:, 4]
    if lam[0] > lam[-1]:
        lam, x0, x1 = lam[::-1], x0[::-1], x1[::-1]
    reactive = lam.max() >= I[-1] - 1e-9 and lam[0] < I[1] and lam[-1] >= I[-2]
    cr = np.flatnonzero(x1[:-1] * x1[1:] <= 0)
    fin = None
    if reactive and len(cr):
        i = cr[-1]; fin = 0 if 0.5 * (x0[i] + x0[i + 1]) < 0 else 1
    for e in range(1, n):
        if wt[e] <= 0:
            continue
        j = np.flatnonzero(lam >= I[e - 1])
        if not len(j):
            continue
        j = j[0]
        a = max(j - 1, 0)
        c = 0 if 0.5 * (x0[a] + x0[j]) + K * 0.5 * (x1[a] + x1[j]) < 0 else 1
        W[e, c] += wt[e]; C[e, c] += 1
        if lam.max() >= I[e]:
            R[e, c] += wt[e]
        if fin is not None:
            tot_re[e, c] += wt[e]; agree[e, c] += wt[e] * (fin == c)
print('ens  interface   p(x1side)   p(x0side)   ratio   W-share(x1side)  n_paths   label-vs-final agree (x1side, x0side)')
res = []
cum = np.array([1.0, 1.0])
for e in range(1, n):
    p = R[e] / np.maximum(W[e], 1e-300)
    cum = cum * p
    ag = agree[e] / np.maximum(tot_re[e], 1e-300)
    print(f'{e:3d}  {I[e-1]:.4f}->{I[e]:.4f}  {p[0]:.4f}  {p[1]:.4f}  {p[0]/p[1] if p[1] else float("nan"):6.2f}   {W[e,0]/W[e].sum():.3f}   {C[e,0]:5d}/{C[e,1]:5d}   {ag[0]:.2f} {ag[1]:.2f}')
    res.append(dict(e=e, p=p.tolist(), W=W[e].tolist(), n=C[e].tolist(), agree=ag.tolist()))
share = W[1] / W[1].sum()
pred = share * cum
print('entry share at first interface (x1side, x0side):', share, ' cumulative p per channel:', cum)
print('predicted x1-first fraction of reactive flux:', pred[0] / pred.sum(), '   (MD 0.748)')
json.dump(dict(rows=res, entry_share=share.tolist(), cum=cum.tolist(), pred_x1_first=float(pred[0] / pred.sum())),
          open(os.path.join(d, 'channel_pcross.json'), 'w'), indent=1)

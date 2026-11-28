"""Channel split of the reactive (A <-> B) paths of a production run, weighted by sum_e path_f/path_w.
    python channels_prod.py <production dir>
Channel: sign of x0 at the last x1 = 0 crossing before B (paths that start in B are reversed); x1-first = x0 < 0.
"""
import os, sys, json
import numpy as np
d = sys.argv[1]
rows = []
n = None
for line in open(os.path.join(d, 'infretis_data.txt')):
    if line.startswith('#'):
        if 'xxx' in line:
            n = sum(1 for tok in line.split() if tok.isdigit() and len(tok) == 3)
        continue
    t = line.split()
    pn, pt = int(t[0]), t[4]
    vals = t[5:]
    f = np.array([0.0 if v == '----' else float(v) for v in vals[:n]])
    w = np.array([0.0 if v == '----' else float(v) for v in vals[n:2 * n]])
    rows.append((pn, pt, float(np.sum(np.where(w > 0, f / np.where(w > 0, w, 1), 0)))))
nb = max(int(pt[-1]) for _, pt, _ in rows if pt[-1].isdigit())
tot = {'x1_first': 0.0, 'x0_first': 0.0}; cnt = {'x1_first': 0, 'x0_first': 0}
for pn, pt, wt in rows:
    if wt <= 0 or {pt[0], pt[-1]} != {'0', str(nb)}:
        continue
    o = np.loadtxt(os.path.join(d, 'load', str(pn), 'order.txt'))
    s, x0, x1 = o[:, 2], o[:, 3], o[:, 4]
    if s[0] >= 1:                                  # starts in B: reverse
        x0, x1 = x0[::-1], x1[::-1]
    cr = np.flatnonzero(x1[:-1] * x1[1:] <= 0)
    if not len(cr):
        continue
    i = cr[-1]; xc = 0.5 * (x0[i] + x0[i + 1])
    k = 'x1_first' if xc < 0 else 'x0_first'
    tot[k] += wt; cnt[k] += 1
f = tot['x1_first'] / (tot['x1_first'] + tot['x0_first'])
res = dict(frac_x1_first_weighted=f, weights=tot, paths=cnt, md_reference=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'exact', 'channels_md.json')))['frac_x1_first'])
print(res)
json.dump(res, open(os.path.join(d, 'channels.json'), 'w'), indent=1)

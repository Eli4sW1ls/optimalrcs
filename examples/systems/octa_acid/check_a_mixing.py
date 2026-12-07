"""Does path sampling mix the water sub-states of the bound basin A?  (octa-acid OAH-G4, oa_orderp.py OP)

    python check_a_mixing.py [infinit_dir] [--lam-a 0.12] [--last N]

Water states of a frame (the cavity-water CVs written by oa_orderp.py into every order.txt):
    B0  dry cavity                n_deep <= 0.5 (any n_bowl)
    B1  one water under the guest n_deep  > 0.5 and n_bowl <= 1.5
    I   two-water intermediate    n_deep  > 0.5 and n_bowl  > 1.5
I needs a deep water: n_bowl > 1.5 alone also flags a seated, dry guest with ~1.6 interface waters beside it in the
upper bowl (n_gap ~1.6; OAH-G5 with lambda = d_ring: 275 frames inside A, ring at its site, n_deep < 0.07; also in the
bound MD).  In the G5 runs every frame with n_bowl > 1.5 and n_deep > 0.5 has the guest lifted (ring_z >= 0.48 nm,
99 %), none is inside A.
Per infretis_data*.txt (one per infinit iteration, in run order) it prints, for [0-], [0+] and the higher
ensembles: the number of paths, the start>end states, and for [0-] the fraction of frames inside A (lambda <
lambda_A) in B0/B1/I.  A is well sampled only if B1 (and I, if it dips into A) appear in [0-] as well; if they
show up only in the higher ensembles, the flux describes B0 alone.  The last N paths are listed at the end.
Reads load/<path>/order.txt; numpy only.
"""
import argparse
import glob
import os
import re
import sys
import tomllib
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
try:
    from oa_orderp import CV_NAMES
except ImportError:                                    # pragma: no cover
    CV_NAMES = None
# order.txt: column 0 = step, column 1 + i = order-parameter output i (0: lambda, then CV_NAMES[1:])
COL_LAM = 1
COL_ND = 1 + (CV_NAMES.index('n_deep') if CV_NAMES else 19)
COL_NB = 1 + (CV_NAMES.index('n_bowl') if CV_NAMES else 20)
STATES = ('B0', 'B1', 'I')


def states(a):
    nd, nb = a[:, COL_ND], a[:, COL_NB]
    return np.where(nd > 0.5, np.where(nb > 1.5, 'I', 'B1'), 'B0')


def lam_a_from_toml(d):
    for name in ('infretis.toml', 'infretis0.toml', 'restart.toml'):
        p = os.path.join(d, name)
        if os.path.exists(p):
            with open(p, 'rb') as f:
                return float(tomllib.load(f)['simulation']['interfaces'][0])
    raise SystemExit('no infretis.toml in ' + d)


def data_files(d):
    def key(f):
        m = re.search(r'infretis_data_(\d+)\.txt$', f)
        return int(m.group(1)) if m else 0             # infretis_data.txt (zero paths / first run) first
    return sorted(glob.glob(os.path.join(d, 'infretis_data*.txt')), key=key)


def read_data(f):
    """{path number: (length, max op, set of ensemble indices)} for the paths listed in one data file."""
    out = {}
    for line in open(f):
        if line.startswith('#'):
            continue
        p = line.split()
        if len(p) < 5:
            continue
        n = (len(p) - 3) // 2
        e = {i for i, x in enumerate(p[3:3 + n]) if x != '----'}
        if e:
            out.setdefault(int(p[0]), [int(p[1]), float(p[2]), set()])[2].update(e)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dir', nargs='?', default='.')
    ap.add_argument('--lam-a', type=float, default=None, help='default: first interface in infretis.toml')
    ap.add_argument('--last', type=int, default=20)
    a = ap.parse_args()
    lam_a = a.lam_a if a.lam_a is not None else lam_a_from_toml(a.dir)
    cache, allrows = {}, []
    print(f'lambda_A = {lam_a}   states: B0 n_deep<=0.5 | B1 n_deep>0.5 | I n_deep>0.5 & n_bowl>1.5   (start>end of each path)')
    hdr = f'{"data file":24s} {"group":6s} {"paths":>5s}  {"in-A frames B0/B1/I":>20s}  start>end'
    print(hdr)
    print('-' * len(hdr))
    for f in data_files(a.dir):
        groups = {'[0-]': [], '[0+]': [], '[1+]..': []}
        for pn, (ln, mx, ens) in sorted(read_data(f).items()):
            o = os.path.join(a.dir, 'load', str(pn), 'order.txt')
            if not os.path.exists(o):
                continue
            if pn not in cache:
                arr = np.atleast_2d(np.loadtxt(o))
                cache[pn] = (arr[:, COL_LAM], states(arr))
            lam, st = cache[pn]
            g = '[0-]' if min(ens) == 0 else '[0+]' if min(ens) == 1 else '[1+]..'
            row = (pn, min(ens), len(lam), lam.max(), st[0], st[-1], lam, st)
            groups[g].append(row)
            allrows.append(row)
        for g, rows in groups.items():
            if not rows:
                continue
            if g == '[0-]':
                st = np.concatenate([r[7][r[6] < lam_a] for r in rows])
                fr = '/'.join('%.2f' % np.mean(st == s) for s in STATES) if len(st) else '-'
            else:
                fr = ''
            c = Counter(f'{r[4]}>{r[5]}' for r in rows)
            print(f'{os.path.basename(f):24s} {g:6s} {len(rows):5d}  {fr:>20s}  ' +
                  ' '.join(f'{k}:{v}' for k, v in c.most_common()))
    seen = {}
    for r in allrows:
        seen[r[0]] = r
    rows = [seen[k] for k in sorted(seen)]
    other = [r for r in rows if r[4] != 'B0' or r[5] != 'B0']
    print(f'\npaths that start or end outside B0: {len(other)} of {len(rows)}; in [0-]: '
          f'{sum(1 for r in other if r[1] == 0)}')
    for r in other[-a.last:]:
        print('   path %6d  ens %2d  len %6d  lam_max %.3f  %s>%s' % r[:6])
    print(f'\nlast {a.last} paths (path ens len lam_max start>end):')
    for r in rows[-a.last:]:
        print('   path %6d  ens %2d  len %6d  lam_max %.3f  %s>%s' % r[:6])


if __name__ == '__main__':
    main()

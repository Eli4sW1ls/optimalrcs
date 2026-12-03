"""Starting structures for a rebinding test at lambda_B: the guest placed at d_site = D in random directions.

    python prepare_rebind.py <equil dir> <out dir> [--n 15] [--d 2.0] [--seed 1] [--frame nvt_start.gro]

From an equilibrated bound system (build_system.py + run_equil.sh, same box as the path sampling) the guest is
moved, as a rigid body with a random orientation, to a point at distance D from the bound site (host frame,
oa_orderp.py's d_site), in a random direction that keeps every guest heavy atom > 0.6 nm from the host heavy atoms.
Waters overlapping the guest are removed; gmx solvate refills the vacated volume (only there).  Each
r<k>/ gets conf.gro, topol.top (water count updated), posre_*.itp, index.ndx, conf_template.pdb, deeplda.npz.
run_rebind.sh relaxes them (guest and host restrained) and runs free NVT; the outcome (rebinding within the run
or not) tests whether lambda_B = D is far enough.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import oa_orderp as op  # noqa: E402
from build_system import read_gro, write_gro  # noqa: E402
from make_index import write_index  # noqa: E402


def random_rotation(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    a, b, c, d = q
    return np.array([[a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)],
                     [2 * (b * c + a * d), a * a - b * b + c * c - d * d, 2 * (c * d - a * b)],
                     [2 * (b * d - a * c), 2 * (c * d + a * b), a * a - b * b - c * c + d * d]])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('equil')
    ap.add_argument('out')
    ap.add_argument('--n', type=int, default=15)
    ap.add_argument('--d', type=float, default=2.0)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--frame', default='nvt_start.gro')
    ap.add_argument('--gmx', default='gmx')
    a = ap.parse_args()
    E, O = os.path.abspath(a.equil), os.path.abspath(a.out)
    rng = np.random.default_rng(a.seed)
    conf = os.path.join(E, a.frame)
    calc = op.OACalc(os.path.join(E, 'conf.gro'), os.path.join(E, 'conf_template.pdb'))
    g, nm = calc.g, calc.n_mol
    title, atoms, xyz, box = read_gro(conf)
    H = op.box_matrix(box)
    host, hc, lig = calc._frame(xyz, H)
    R, Pc, to_t, _ = calc._fit(host)
    v1 = np.array([op.V_XY[0], op.V_XY[1], op.V_Z[0]])
    to_lab = lambda y: (y + v1 - calc.t_c) @ R.T + Pc                       # host frame (origin v1) -> lab
    host_t = to_t(host[calc.host_heavy - nm]) - v1
    lig_t = to_t(lig) - v1
    heavy = calc.lig_heavy
    lc0 = lig_t[g['lig_c']].mean(0)
    site = np.array([0.0, 0.0, g['site_z']])
    n_wat0 = sum(1 for l in atoms if l[5:10].strip() == 'WAT') // 3
    recs0 = [(int(l[0:5]), l[5:10].strip(), l[10:15].strip(), xyz[i]) for i, l in enumerate(atoms)]
    os.makedirs(O, exist_ok=True)
    made, tries = [], 0
    while len(made) < a.n and tries < 20000:
        tries += 1
        u = rng.normal(size=3)
        u /= np.linalg.norm(u)
        Rr = random_rotation(rng)
        new_t = (lig_t - lc0) @ Rr.T + site + a.d * u
        dmin = np.linalg.norm(new_t[heavy][:, None] - host_t[None], axis=-1).min()
        if dmin < 0.6:
            continue
        new_lab = to_lab(new_t)
        # check d_site / host distance with the order parameter itself (minimum image, as in path sampling)
        pos = xyz.copy()
        pos[:nm] = new_lab
        cv = calc.compute(pos, box)
        names = calc.names
        if abs(cv[names.index('d_site')] - a.d) > 0.02 or cv[names.index('n_contact')] > 0.01:
            continue
        k = len(made) + 1
        W = os.path.join(O, f'r{k:02d}')
        os.makedirs(W, exist_ok=True)
        # drop waters with any atom within 0.30 nm of a guest atom (minimum image), keep everything else
        recs, i = [], 0
        while i < len(recs0):
            r = recs0[i]
            if i < nm:
                recs.append((r[0], r[1], r[2], new_lab[i]))
                i += 1
                continue
            if r[1] == 'WAT' and r[2] == 'O':
                w = np.array([recs0[i + j][3] for j in range(3)])
                dd = op.min_image((w[:, None] - new_lab[None]).reshape(-1, 3), H)
                if (np.linalg.norm(dd, axis=1) < 0.30).any():
                    i += 3
                    continue
                recs += recs0[i:i + 3]
                i += 3
                continue
            recs.append(r)
            i += 1
        write_gro(os.path.join(W, 'placed.gro'), f'guest at d_site {a.d}', recs, box)
        # refill the vacated cavity (and any gap) with water; solvate appends SOL at the end -> rename to WAT
        subprocess.run([a.gmx, 'solvate', '-cp', 'placed.gro', '-cs', 'spc216.gro', '-o', 'solv.gro'], cwd=W,
                       capture_output=True, check=True)
        t2, at2, x2, b2 = read_gro(os.path.join(W, 'solv.gro'))
        ren = {'OW': 'O', 'HW1': 'H1', 'HW2': 'H2'}
        # keep only the added waters inside the volume the guest left (O within 0.35 nm of an old guest atom);
        # solvate would otherwise also pack extra water into the gaps of the equilibrated solvent (~8 % too dense)
        old = lig                                                           # bound guest, lab frame
        keep = np.ones(len(at2), bool)
        for j, l in enumerate(at2):
            if l[5:10].strip() == 'SOL' and l[10:15].strip() == 'OW':
                dd = op.min_image(x2[j] - old, H)
                if np.linalg.norm(dd, axis=1).min() > 0.35:
                    keep[j:j + 3] = False
        at2 = [l for j, l in enumerate(at2) if keep[j]]
        x2 = x2[keep]
        out, last, rn = [], None, 0
        for j, l in enumerate(at2):
            rnum, rs, an = int(l[0:5]), l[5:10].strip(), l[10:15].strip()
            if rs == 'SOL':
                rs, an = 'WAT', ren[an]
            key = (rnum, rs)
            if key != last:
                rn += 1
                last = key
            out.append((rn, rs, an, x2[j]))
        write_gro(os.path.join(W, 'conf.gro'), f'rebind start {k}: guest at d_site {a.d} nm', out, b2)
        n_wat = sum(1 for r in out if r[1] == 'WAT') // 3
        n_na = sum(1 for r in out if r[1] == 'Na+')
        top = open(os.path.join(E, 'topol.top')).read()
        top = re.sub(r'^WAT\s+\d+\s*$', f'WAT                  {n_wat}', top, flags=re.M)
        top = re.sub(r'^Na\+\s+\d+\s*$', f'Na+                  {n_na}', top, flags=re.M)
        open(os.path.join(W, 'topol.top'), 'w').write(top)
        for f in ('posre_MOL.itp', 'posre_CLP.itp', 'conf_template.pdb', 'deeplda.npz'):
            if os.path.exists(os.path.join(E, f)):
                shutil.copy(os.path.join(E, f), W)
        write_index(os.path.join(W, 'conf.gro'), os.path.join(W, 'index.ndx'))
        for f in ('placed.gro', 'solv.gro'):
            os.remove(os.path.join(W, f))
        c2 = op.OACalc(os.path.join(W, 'conf.gro'), os.path.join(W, 'conf_template.pdb'))
        t3, at3, x3, b3 = read_gro(os.path.join(W, 'conf.gro'))
        v = c2.compute(x3, b3)
        nn = c2.names
        made.append(k)
        print(f'r{k:02d}: direction {np.round(u, 2)}  d_site {v[nn.index("d_site")]:.3f}  d_z {v[nn.index("d_z")]:.2f}'
              f'  n_contact {v[nn.index("n_contact")]:.2f}  n_bowl {v[nn.index("n_bowl")]:.2f}  waters {n_wat}')
    print(f'{len(made)} starts in {O} ({tries} trials)')


if __name__ == '__main__':
    main()

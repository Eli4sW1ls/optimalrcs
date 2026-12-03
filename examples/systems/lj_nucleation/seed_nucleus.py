"""Put a spherical fcc seed into an equilibrated liquid frame (N kept at 2916), for a state-B configuration and a
growth test.  The seed (default 350 atoms, above n_c* ~ 220) replaces the liquid inside its radius plus a gap; the
surplus of atoms (the solid is denser) is removed at random from the liquid far from the seed.

  python seed_nucleus.py runs/liquid/npt.gro runs/seed --n-seed 350 [--rho-s 25.4] [--seed 1]
  ./run_seed.sh runs/seed           # EM + 300 ps unbiased NPT at 67 K, x + v every 1 ps
"""
import argparse
import os
import shutil

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def read_gro(path):
    with open(path) as f:
        lines = f.readlines()
    n = int(lines[1])
    x = np.array([[float(ln[20:28]), float(ln[28:36]), float(ln[36:44])] for ln in lines[2:2 + n]])
    box = np.array([float(v) for v in lines[2 + n].split()[:3]])
    return x, box


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('liquid_gro')
    ap.add_argument('workdir')
    ap.add_argument('--n-seed', type=int, default=350)
    ap.add_argument('--rho-s', type=float, default=25.61, help='fcc number density at 67 K (nm^-3)')
    ap.add_argument('--gap', type=float, default=0.0, help='liquid-free shell around the seed (nm)')
    ap.add_argument('--seed', type=int, default=1)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    x, L = read_gro(a.liquid_gro)
    n = len(x)
    c = L / 2
    R = (3 * a.n_seed / (4 * np.pi * a.rho_s)) ** (1 / 3)
    lat = (4 / a.rho_s) ** (1 / 3)
    k = np.arange(-int(R / lat) - 2, int(R / lat) + 3)
    cells = np.array(np.meshgrid(k, k, k, indexing='ij')).reshape(3, -1).T
    basis = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    s = ((cells[:, None, :] + basis[None]).reshape(-1, 3)) * lat
    s = s[np.argsort((s ** 2).sum(1))][:a.n_seed]                 # the n_seed lattice sites closest to the centre
    rs = np.sqrt((s ** 2).sum(1)).max()
    d = x - c
    d -= L * np.rint(d / L)
    rl = np.sqrt((d ** 2).sum(1))
    keep = rl > rs + a.gap
    liq = x[keep]
    surplus = len(liq) + a.n_seed - n
    if surplus < 0:
        raise SystemExit(f'{-surplus} atoms missing: lower --gap')
    far = np.flatnonzero(rl[keep] > rs + 1.0)
    liq = np.delete(liq, rng.choice(far, surplus, replace=False), axis=0)
    xs = np.vstack([s + c, liq])
    os.makedirs(a.workdir, exist_ok=True)
    with open(os.path.join(a.workdir, 'conf.gro'), 'w') as f:
        f.write(f'LJ argon liquid + {a.n_seed}-atom fcc seed\n{n}\n')
        for i, p in enumerate(xs):
            f.write(f'{(i + 1) % 100000:5d}AR      AR{(i + 1) % 100000:5d}{p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}\n')
        f.write(f'{L[0]:10.5f}{L[1]:10.5f}{L[2]:10.5f}\n')
    shutil.copy(os.path.join(os.path.dirname(os.path.abspath(a.liquid_gro)), 'topol.top'), a.workdir)
    with open(os.path.join(a.workdir, 'lattice.txt'), 'w') as f:
        f.write('seed\n')
    print(f'{a.workdir}: seed {a.n_seed} atoms (R = {rs:.3f} nm), {surplus} liquid atoms removed far away, N = {n}')


if __name__ == '__main__':
    main()

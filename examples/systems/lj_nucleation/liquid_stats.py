"""CV pool along an unbiased trajectory (parallel over frame chunks) + state-A statistics for choosing lambda_A.

  python liquid_stats.py runs/liquid/prod.tpr runs/liquid/prod.xtc --stride 2 --jobs 4 --out runs/liquid/cvs_prod.txt
  python liquid_stats.py --load runs/liquid/cvs_prod.txt          # statistics only

Prints the n_c distribution (percentiles), the rate of upward crossings of candidate lambda_A values and the n_c
autocorrelation time, i.e. what is needed to place lambda_A and to choose the frame spacing (subcycles).
"""
import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lj_orderp  # noqa: E402


def _chunk(args):
    tpr, traj, start, stop, stride = args
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    import MDAnalysis as mda
    u = mda.Universe(tpr, traj)
    calc = lj_orderp.LJCalc()
    out = []
    for ts in u.trajectory[start:stop:stride]:
        v = ts.velocities / 10.0 if ts.has_velocities else None
        out.append([ts.time] + calc.compute(ts.positions / 10.0, ts.dimensions[:3] / 10.0, v))
    return out


def evaluate(tpr, traj, stride, jobs):
    import MDAnalysis as mda
    nfr = len(mda.Universe(tpr, traj).trajectory)
    edges = np.linspace(0, nfr, 4 * jobs + 1).astype(int)
    edges = edges - edges % stride
    tasks = [(tpr, traj, int(a), int(b), stride) for a, b in zip(edges[:-1], edges[1:]) if b > a]
    with Pool(jobs) as p:
        rows = [r for part in p.map(_chunk, tasks) for r in part]
    return np.array(rows)


def stats(X, names):
    t, nc = X[:, 0], X[:, 1 + names.index('n_c')]
    dt = np.median(np.diff(t))
    T = t[-1] - t[0] + dt
    print(f'{len(t)} frames, dt = {dt:g} ps, {T / 1000:.2f} ns')
    print('n_c percentiles 50/90/99/99.9/max:', np.percentile(nc, [50, 90, 99, 99.9]).round(1), nc.max())
    for lam in (20, 25, 30, 35, 40, 45, 50, 60):
        up = np.sum((nc[:-1] <= lam) & (nc[1:] > lam))
        print(f'  lambda_A = {lam:3d}: P(n_c > lam) = {np.mean(nc > lam):.4f}, upward crossings {up / T * 1000:8.1f} /ns')
    y = nc - nc.mean()
    ac = np.correlate(y, y, 'full')[len(y) - 1:][:int(200 / dt)] / (y.var() * np.arange(len(y), len(y) - int(200 / dt), -1))
    tau = dt * (0.5 + ac[1:np.argmax(ac < 0.05)].sum()) if (ac < 0.05).any() else float('nan')
    print(f'n_c integrated autocorrelation time ~ {tau:.1f} ps (1/e at {dt * np.argmax(ac < np.exp(-1)):.1f} ps)')
    for k in ('q6bar', 'sS', 'temp', 'volume', 'epot', 'n_in'):
        c = X[:, 1 + names.index(k)]
        print(f'  {k:8s} mean {c.mean():.5g}  sd {c.std():.3g}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('tpr', nargs='?')
    ap.add_argument('traj', nargs='?')
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--out')
    ap.add_argument('--load')
    a = ap.parse_args()
    names = lj_orderp.CV_NAMES
    if a.load:
        X = np.loadtxt(a.load)
    else:
        X = evaluate(a.tpr, a.traj, a.stride, a.jobs)
        if a.out:
            np.savetxt(a.out, X, fmt='%.6g', header=' '.join(['time'] + names))
    stats(X, names)


if __name__ == '__main__':
    main()

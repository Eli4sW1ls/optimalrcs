#!/usr/bin/env python3
"""The exact committor q(x, v) of the underdamped 1D well (system `well_lgv`, ASE Langevin chain) as an order
parameter grid for infretis_orderp.ExactLambda (a test of the sampler and the memory analysis without the error of a
learned lambda):

    python -m loop.exact_lambda_lgv build <out.npz> [--dx 0.001] [--vmax 5] [--nv 801] [--decades 8]

q is evaluated with ase_systems.exact_committor (loop/exact_well_lgv.py's q_exact_ASE.npz, one exact chain step) on a
regular (x, v) grid; the npz has the layout of exact_lambda.ExactLambdaModel with y = the position grid and x = the
velocity grid: lambda = x outside (lambda_A, lambda_B), inside lambda_A + (lambda_B - lambda_A) clip((log10 q + decades)
/ decades). Velocities beyond +-vmax are extrapolated linearly and clipped.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from loop import env, ase_systems  # noqa: E402,F401


def build(out, dx=0.001, vmax=5.0, nv=801, decades=8.0):
    s = ase_systems.get('well_lgv')
    q = ase_systems.exact_committor(s)
    a, b = float(s['lambda_a']), float(s['lambda_b'])
    xs = np.linspace(a, b, int(round((b - a) / dx)) + 1)
    vs = np.linspace(-vmax, vmax, nv)
    X, V = np.meshgrid(xs, vs, indexing='ij')
    qq = q(np.c_[X.ravel(), V.ravel()]).reshape(X.shape)
    np.savez(out, y=xs, x=vs, q=qq, lambda_a=a, lambda_b=b, decades=decades, h=dx, system='well_lgv')
    return out, qq


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build')
    b.add_argument('out')
    b.add_argument('--dx', type=float, default=0.001)
    b.add_argument('--vmax', type=float, default=5.0)
    b.add_argument('--nv', type=int, default=801)
    b.add_argument('--decades', type=float, default=8.0)
    a = ap.parse_args()
    out, qq = build(a.out, a.dx, a.vmax, a.nv, a.decades)
    print(out, qq.shape, 'q range', float(qq.min()), float(qq.max()))

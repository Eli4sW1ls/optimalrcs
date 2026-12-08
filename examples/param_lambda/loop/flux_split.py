#!/usr/bin/env python3
"""Split the staple flux of production runs into its two path-length terms: flux = 1 / (tau[0-] + tau[0+]).

    python -m loop.flux_split <run> [<run> ...] [--burn-in 0.1]

<run>: a production run directory, absolute or relative to the op_loop directory (e.g. loop_z_dp_w/production).
Needs infretis_data.txt, infretis.toml and load/ or archive.h5.

tau[0-] is the weighted mean length of the [0-] paths (inside A), which does not depend on lambda when the learned
lambda agrees with the state CV at the states. tau[0+] (the excursion out of A) is rebuilt by inftools' staple MSM
from the pieces in every ensemble, so a placement whose first interface sits close to lambda_A can bias it.
Also printed: P(lambda_1 | lambda_A) and the first interfaces. Times are in frames.
"""
import argparse
import contextlib
import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from loop import env, controller  # noqa: E402,F401
from loop.backends import infretis_backend as be  # noqa: E402


def split(run, burn_in):
    from inftools.istar.reading import calculate_infretis_weights, compute_path_taus
    from inftools.istar.weights import PathTable
    from inftools.istar.msm import compute_plocs, compute_rates
    data, toml = os.path.join(run, 'infretis_data.txt'), os.path.join(run, 'infretis.toml')
    with contextlib.redirect_stdout(io.StringIO()):
        n = sum(1 for line in open(data) if line.strip() and not line.startswith('#'))
        wr = calculate_infretis_weights(data, toml, nskip=int(burn_in * n))
        compute_path_taus(wr, load_dir=os.path.join(run, 'load'), h5_file=be.order_h5(run))
        table = PathTable(wr)
        plocs, (_, _, M) = compute_plocs(table, return_msm=True)
        r = compute_rates(M, table.tau_matrices(), plocs[-1], time_fac=1.0)
    return r, plocs, wr['interfaces'], n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--burn-in', type=float, default=0.1, help='fraction of the paths skipped (default 0.1)')
    a = ap.parse_args()
    root = os.path.dirname(controller.loop_dir({'name': 'x'}))
    for run in a.runs:
        d = run if os.path.isabs(run) or os.path.isdir(run) else os.path.join(root, run)
        r, plocs, intf, n = split(d, a.burn_in)
        print(f'{run}: {n} paths | tau[0-] {r["tau_0minus"]:.2f}  tau[0+] {r["tau_0plus"]:.2f} '
              f'(nb {r["tau_0plus_nb"]:.2f}) | flux/frame {r["Flux"]:.6g} | P(l1|lA) {plocs[1]:.4g} | '
              f'interfaces {", ".join(f"{v:.4g}" for v in intf[:3])}, ...', flush=True)


if __name__ == '__main__':
    main()

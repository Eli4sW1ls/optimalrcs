#!/usr/bin/env python3
"""A replica of a loop's frozen production run: the same lambda, interfaces and seed paths (production_seeds), a new
random seed, in a new directory next to it. Prepares it (not started) or, with --run, runs it and writes its rates.

    python -m loop.replicate_production <loop config> --name production_s2 --seed 2000 [--cycles 80000] [--run]
    python -m loop.resume_production <loop config> --dir production_s2        # start / resume / analyse later

Why: the rate of one production run carries a statistical error of tens of percent; whether a deviation from the
exact rate is a fluctuation or systematic needs an independent run of the same set (loop_wq2, 2026-11-30: 80 000
cycles gave 0.76 of the exact rate at +-10%).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from loop import controller, manifest, rates  # noqa: E402
from loop.backends import infretis_backend as be  # noqa: E402


def prepare(cfg, name, seed, cycles, src='production'):
    """Create <loop_dir>/<name> from the frozen set of `src` (freeze.json, <src>_seeds); returns its path."""
    ld = cfg['loop_dir']
    fz = manifest.read(os.path.join(ld, 'freeze.json'))
    out = os.path.join(ld, name)
    seeds = os.path.join(ld, f'{src}_seeds')
    dirs = [os.path.join(seeds, d) for d in sorted(os.listdir(seeds), key=int)]
    run = dict(cfg['run'], **cfg.get('production', {}).get('run', {}))
    be.write_run(out, cfg['system_spec'], run, fz['interfaces'], be.learned_order_table(cfg['system_spec'], fz['model']),
                 int(cycles), run.get('mode', 'staple'), dirs, tainted_inodes=be.read_taint(os.path.join(ld, src)),
                 shooting=run.get('shooting', 'sh'), seed=int(seed), note=f'replica of {src}')
    manifest.write(os.path.join(out, 'manifest.json'), model=fz['model'], interfaces=fz['interfaces'],
                   replica_of=src, seed=int(seed))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('config')
    ap.add_argument('--name', required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--cycles', type=int, help='default: [production] cycles')
    ap.add_argument('--src', default='production')
    ap.add_argument('--run', action='store_true')
    a = ap.parse_args()
    cfg = controller.load_loop_config(a.config)
    cycles = a.cycles or int(cfg.get('production', {}).get('cycles', 10000))
    out = os.path.join(cfg['loop_dir'], a.name)
    if not os.path.isdir(out):
        out = prepare(cfg, a.name, a.seed, cycles, a.src)
        print(f'prepared {out}: {cycles} cycles, seed {a.seed}', flush=True)
    if a.run:
        if not os.path.isfile(os.path.join(out, 'restart.toml')):
            be.run(out)
        elif be.cost(out)['cycles'] < cycles:
            be.resume(out, cycles)
        r = rates.staple_rate(out, burn_in=float(cfg.get('production', {}).get('burn_in', 0.1)))
        r['cost'] = be.cost(out)
        ref = rates.reference_rate(cfg['system_spec'])
        if ref is not None:
            r['exact'] = ref
        manifest.write(os.path.join(out, 'rates.json'), **r)
        print(f'P_cross {r["pcross_global"]:.4g}, rate {r["rate_per_time"]:.4g}'
              + (f' ({r["rate_per_time"] / ref["rate"]:.2f} of exact)' if ref else ''), flush=True)


if __name__ == '__main__':
    main()

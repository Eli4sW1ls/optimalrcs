#!/usr/bin/env python3
"""Recompute the iSTAR rates and error analyses of finished runs after the path-length fixes of 2026-11-30.

    python -m loop.recompute_rates [--root <op_loop dir>] [--clear-caches] [--rates] [--errors] [--only SUBSTR ...]
                                   [--dry-run]

The fixes (both change only the path lengths, so the flux, the MFPT and the rate; P_cross and the local crossing
probabilities are unchanged):
  1. tistools istar_pathlengths.get_tau_staple: tau of a [0-] path was L - 1 instead of L - 2 (the end-point
     override for end == 0 also fired for start == -1).
  2. inftools istar/weights.PathTable.tau_sums: the path-length average of a cell (start turn, end turn) pooled every
     ensemble; now only the ensembles in which the transition probabilities use that cell (hop_cell_mask).
Both make the flux larger. They matter when the [0+-] paths are short (Wolfe-Quapp: 4-5 frames, rate 0.76x -> 1.005x
exact); with paths of ~100 frames the change is about 1%.

--rates   every <run>/rates.json under --root: loop.rates.staple_rate again with the run's burn-in (from the stored
          n_paths and the row count; 0.1 if that fails), the other fields kept (cost, exact, ...). The values before
          the fix are stored once under 'before_tau_fix'.
--errors  every error_analysis*/ directory with a report.txt: inftools' error_analysis_staple again with the data file,
          toml, interval, skip and order-file source of its report, recompute_taus=True (the path_taus.npz cache
          is rewritten).
--clear-caches  delete every path_taus.npz under --root first (inftools keys the cache on the interfaces only, so a
          cache from before the fix keeps the wrong [0-] lengths).
Default: --rates --errors. Runs without order data (no load/ and no archive.h5) are skipped and listed.
A summary table (old and new flux and rate / exact) goes to stdout and <root>/recompute_rates_<date>.json.
"""
import argparse
import glob
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from loop import env  # noqa: E402

env.put_on_path()
import common  # noqa: E402
from loop import manifest, rates  # noqa: E402
from loop.backends import infretis_backend as be  # noqa: E402

KEEP_BEFORE = ('pcross_global', 'Flux', 'Flux_nb', 'MFPT_AB', 'MFPT_nb_AB', 'Rate', 'Rate_nb', 'rate_per_time',
               'rel_err_pcross', 'rel_err_rate', 'written')


def n_rows(run_dir):
    with open(os.path.join(run_dir, 'infretis_data.txt')) as f:
        return sum(1 for line in f if line.strip() and not line.startswith('#'))


def has_orders(run_dir):
    return os.path.isdir(os.path.join(run_dir, 'load')) or be.order_h5(run_dir) is not None


def rel_exact(r):
    ex = r.get('exact') or {}
    return r['rate_per_time'] / ex['rate'] if ex.get('rate') and r.get('rate_per_time') else None


def redo_rates(path):
    run = os.path.dirname(path)
    old = manifest.read(path)
    rows = n_rows(run)
    burn = 0.1
    if old.get('n_paths') and rows:
        burn = round((rows - old['n_paths']) / rows, 2)
        if not 0 <= burn < 0.9:
            burn = 0.1
    r = rates.staple_rate(run, burn_in=burn)
    new = dict(old)
    new.update(r)
    new['before_tau_fix'] = old.get('before_tau_fix') or {k: old[k] for k in KEEP_BEFORE if k in old}
    new['tau_fix'] = '2026-11-30: tistools get_tau_staple [0-] L-2; inftools PathTable.tau_sums hop_cell_mask'
    new.pop('written', None)
    manifest.write(path, **new)
    b = new['before_tau_fix']
    return dict(run=run, burn_in=burn, flux_old=b.get('Flux'), flux_new=r['Flux'],
                rate_old=b.get('rate_per_time'), rate_new=r['rate_per_time'],
                rel_exact_old=(b['rate_per_time'] / new['exact']['rate']) if new.get('exact') and b.get('rate_per_time') else None,
                rel_exact_new=rel_exact(new), rel_err_rate=r.get('rel_err_rate'))


def parse_report(path):
    txt = open(path).read()
    get = lambda key: (re.search(rf'^{key}\s*:\s*(.*)$', txt, re.M) or [None, None])[1]
    out = dict(simdir=get('Simulation'), data_file=get('Data file'), toml_file=get('TOML file'),
               interval=int(re.match(r'(\d+)', get('Interval')).group(1)), nskip=int(get('Skip from start')),
               orders=get('Order params'))
    tu = re.search(r'x [\d.]+ subcycles x ([\d.eE+-]+) =', get('Time per frame') or '')
    out['time_unit'] = float(tu.group(1)) if tu else 1.0
    return out


def redo_errors(ea_dir, root):
    from inftools.analysis.rec_error_staple import error_analysis_staple
    p = parse_report(os.path.join(ea_dir, 'report.txt'))
    run = os.path.dirname(ea_dir)
    # the report holds the paths of the machine it ran on: rebase them on this run directory
    data_file = os.path.join(run, os.path.basename(p['data_file'])) if p['data_file'] else None
    toml_file = os.path.join(run, os.path.basename(p['toml_file'])) if p['toml_file'] else None
    # the order files as the run holds them now (archive_runs may have pruned load/ since the report was written),
    # as loop.rates does: archive.h5 when it is complete, else load/
    h5 = be.order_h5(run)
    error_analysis_staple(run, data_file=data_file, toml_file=toml_file, nskip=p['nskip'], interval=p['interval'],
                          pathlengths=True, h5=h5, time_unit=p['time_unit'], recompute_taus=True, outdir=ea_dir,
                          output=os.path.join(ea_dir, 'report.txt'), quiet_progress=True)
    return dict(dir=ea_dir, nskip=p['nskip'], interval=p['interval'], orders='h5' if h5 else 'load')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--root', default=os.path.join(common.OUT_ROOT, 'op_loop'))
    ap.add_argument('--rates', action='store_true')
    ap.add_argument('--errors', action='store_true')
    ap.add_argument('--clear-caches', action='store_true')
    ap.add_argument('--only', nargs='+', help='only runs whose path contains one of these strings')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    if not (a.rates or a.errors or a.clear_caches):
        a.rates = a.errors = True
    root = os.path.abspath(a.root)
    pick = lambda p: '/load/' not in p and (not a.only or any(s in p for s in a.only))
    caches = sorted(p for p in glob.glob(os.path.join(root, '**', 'path_taus.npz'), recursive=True) if pick(p))
    rj = sorted(p for p in glob.glob(os.path.join(root, '**', 'rates.json'), recursive=True) if pick(p))
    eas = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(root, '**', 'error_analysis*', 'report.txt'),
                                                        recursive=True) if pick(p))
    print(f'{root}: {len(caches)} tau caches, {len(rj)} rates.json, {len(eas)} error analyses')
    if a.dry_run:
        for p in (caches if a.clear_caches else []) + (rj if a.rates else []) + (eas if a.errors else []):
            print('  ', os.path.relpath(p, root))
        return
    summary = dict(root=root, started=time.strftime('%Y-%m-%d %H:%M:%S'), rates=[], errors=[], skipped=[], failed=[])
    if a.clear_caches:
        for p in caches:
            os.remove(p)
        print(f'removed {len(caches)} path_taus.npz')
    if a.rates:
        for p in rj:
            run = os.path.dirname(p)
            rel = os.path.relpath(run, root)
            if not os.path.isfile(os.path.join(run, 'infretis_data.txt')) or not has_orders(run):
                summary['skipped'].append(rel)
                print(f'  skip (no data) {rel}')
                continue
            try:
                s = redo_rates(p)
            except Exception as exc:                     # noqa: BLE001  (report and go on)
                summary['failed'].append(dict(run=rel, error=repr(exc)))
                print(f'  FAILED {rel}: {exc!r}')
                continue
            s['run'] = rel
            summary['rates'].append(s)
            fmt = lambda v: f'{v:.3f}' if isinstance(v, float) else '  -  '
            print(f"  {rel:48s} flux {s['flux_old']:.4g} -> {s['flux_new']:.4g} ({s['flux_new'] / s['flux_old']:.3f}x)"
                  f"  rate/exact {fmt(s['rel_exact_old'])} -> {fmt(s['rel_exact_new'])}", flush=True)
    if a.errors:
        for ea in eas:
            run = os.path.dirname(ea)
            rel = os.path.relpath(ea, root)
            if not has_orders(run):
                summary['skipped'].append(rel)
                print(f'  skip (no data) {rel}')
                continue
            t0 = time.time()
            try:
                s = redo_errors(ea, root)
            except Exception as exc:                     # noqa: BLE001
                summary['failed'].append(dict(run=rel, error=repr(exc)))
                print(f'  FAILED {rel}: {exc!r}')
                continue
            s['dir'] = rel
            s['seconds'] = round(time.time() - t0, 1)
            summary['errors'].append(s)
            print(f"  errors {rel} ({s['seconds']} s)", flush=True)
    summary['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    out = os.path.join(root, f"recompute_rates_{time.strftime('%Y%m%d_%H%M%S')}.json")
    with open(out, 'w') as f:
        json.dump(summary, f, indent=1)
    print(f'-> {out}; skipped {len(summary["skipped"])}, failed {len(summary["failed"])}')


if __name__ == '__main__':
    main()

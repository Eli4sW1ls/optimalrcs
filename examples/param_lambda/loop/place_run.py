#!/usr/bin/env python3
"""Interface placement on a finished infretis run, outside the loop: the loop's dp placement (passes.dp_set) for
the run's own order parameter (a seed lambda), and optionally a ready staple run directory with those interfaces.

    python -m loop.place_run <run dir> [--out <new run dir>] [--cycles N] [--frame-factor F] [--bridge brownian]
                             [--config <loop config>] [--set key=value ...] [--burn-in 0.1]

Source runs:
  infinit   a directory infinit left (infretis_data_<k>.txt + infretis_<k>.toml per iteration,
            last_infretis_pcross.txt): levels from infinit's crossing-probability curve, paths of every iteration.
  staple    a finished staple run (infretis.toml, infretis_data.txt, load/ or archive.h5): levels from the iSTAR
            crossing probability at its interfaces (rates.staple_rate), and its measured local p bans windows that
            were sampled below the p-floor (as in the loop).
The level of lambda is q(lambda) = P_A(lambda_B) / P_A(lambda) (interfaces.CurveLevels), so the dp's forward p
between two interfaces is the measured crossing-probability ratio; the run must have reached B.

--frame-factor F: the new run saves frames F times denser (subcycles / F, or the timestep / F for ase and turtlemd
engines when F does not divide the subcycles; maxlength x F). Lambda then moves less per frame, so fewer crossing
steps skip an interface and the gap rule allows narrower windows. The placement sees the run's paths refined to that
spacing (interfaces.refine_frames: a Brownian bridge between the stored frames, or straight lines with
--bridge linear for dynamics that are ballistic at the frame scale). Each path costs F times more frames to store.

--out writes <out>/infretis.toml (the source's toml, or --template: same engine and order parameter, the new interfaces, staple mode
with infinite swap, relative input paths made absolute) and <out>/load/<i> with one valid seed path per ensemble cut
from the run's paths (loop.seed), lineage.json, placement.json. Start it with infretisrun -i infretis.toml in <out>.
[interfaces] settings: DEFAULTS below (the loop's dp protocol, configs/loop_wq2.toml), then --config's [interfaces],
then --set.
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from loop import env, interfaces as itf, seed as seed_mod  # noqa: E402,F401
from loop.backends import infretis_backend as be  # noqa: E402

DEFAULTS = dict(method='dp', levels='model', regions='split', target_p=0.3, min_target_p=0.2, c=0.75, c_min=0.15,
                gap_weight=1.0, place_margin=1.2, p_floor=0.05, eps=0.2, max_empty=0.2, skip_eps=0.25,
                skip2_eps=0.05, n_a=0.7, n_sh=1, max_len_ratio=4.0)


def _val(s):
    for f in (int, float):
        try:
            return f(s)
        except ValueError:
            pass
    return {'true': True, 'false': False}.get(s.lower(), s)


def read_run(run_dir, burn_in=0.1, max_paths=4000):
    """dict(kind, runs = [(dir, data file, toml file)] newest first, levels (CurveLevels), toml (template path),
    lambda_a, lambda_b) of a finished infinit or staple run."""
    it = {}
    for f in glob.glob(os.path.join(run_dir, 'infretis_data_*.txt')):
        k = int(re.search(r'_(\d+)\.txt$', f).group(1))
        t = os.path.join(run_dir, f'infretis_{k}.toml')
        cur = os.path.join(run_dir, 'infretis.toml')            # the last iteration has no infretis_<k>.toml of its own
        if not os.path.isfile(t) and os.path.isfile(cur) and \
                os.path.basename(be.read_toml(cur).get('output', {}).get('data_file', '')) == os.path.basename(f):
            t = cur
        if os.path.isfile(t):
            it[k] = (run_dir, f, t)
    curve = os.path.join(run_dir, 'last_infretis_pcross.txt')
    if it and os.path.isfile(curve):
        runs = [it[k] for k in sorted(it, reverse=True)]
        intf = be.read_toml(runs[0][2])['simulation']['interfaces']
        la, lb = float(intf[0]), float(intf[-1])
        grid, P = np.loadtxt(curve, ndmin=2).T
        if grid[0] > la:                                    # P_A(lambda_A) = 1
            grid, P = np.r_[la, grid], np.r_[1.0, P]
        return dict(kind='infinit', runs=runs, toml=os.path.join(run_dir, 'infretis.toml'),
                    levels=itf.CurveLevels(grid, P, la, lb), lambda_a=la, lambda_b=lb)
    toml = os.path.join(run_dir, 'infretis.toml')
    sim = be.read_toml(toml)['simulation']
    if sim.get('mode') != 'staple':
        sys.exit(f'{run_dir}: neither an infinit directory (infretis_data_<k>.txt, last_infretis_pcross.txt) nor a '
                 'staple run (simulation.mode = "staple")')
    from loop import rates
    r = rates.staple_rate(run_dir, burn_in=burn_in)
    la, lb = float(r['interfaces'][0]), float(r['interfaces'][-1])
    return dict(kind='staple', runs=[(run_dir, None, None)], toml=toml,
                levels=itf.CurveLevels(r['interfaces'], r['pcross'], la, lb), lambda_a=la, lambda_b=lb)


def _archive_if_complete(d, data_file):
    """<d>/archive.h5 when it holds the order of every path of `data_file` (a run whose load/ was pruned, e.g.
    cleanup_trr, keeps the order data there; backends.order_h5 only trusts an archive with a passed check report)."""
    h5 = os.path.join(d, 'archive.h5')
    if not os.path.isfile(h5):
        return None
    import h5py
    with open(data_file or os.path.join(d, 'infretis_data.txt')) as f:
        pnrs = {int(line.split()[0]) for line in f if line.strip() and not line.startswith('#')}
    with h5py.File(h5, 'r') as h:
        return h5 if all(str(p) in h for p in pnrs) else None


def run_paths(runs, max_paths=4000, total=5000):
    """[(lam, s, w)] for placement: the run's own order parameter as lambda and as the state CV. At most `total`
    paths (the loop's cap, interfaces.path_arrays), the newest runs first."""
    out = []
    orig = be.order_h5
    try:
        for d, data_file, toml_file in runs:
            h5 = orig(d) or _archive_if_complete(d, data_file)
            be.order_h5 = lambda w, h5=h5: h5
            raw = be.raw_paths(d, data_file=data_file, toml_file=toml_file, max_paths=max_paths)
            for op, W in zip(raw['ops'], raw['W']):
                lam = np.asarray(op, float)[:, 0]
                w = float(np.max(W)) if len(W) else 1.0
                if w > 0 and len(lam) > 1:
                    out.append((lam, lam, w))
            del raw
            print(f'  read {os.path.basename(data_file or d)}: {len(out)} paths, {sum(len(p[0]) for p in out)} frames',
                  flush=True)
            if len(out) >= total:
                break
    finally:
        be.order_h5 = orig
    return out


def frame_engine(eng, f):
    """The [engine] table with frames f times denser: subcycles / f, else the timestep / f (python engines)."""
    eng = dict(eng)
    sub = int(eng.get('subcycles', 1))
    if f <= 1:
        return eng
    if sub % f == 0:
        eng['subcycles'] = sub // f
    elif eng.get('class') in ('ase', 'turtlemd') and 'timestep' in eng:
        eng['timestep'] = float(eng['timestep']) / f
    else:
        sys.exit(f'--frame-factor {f}: subcycles {sub} not divisible and the {eng.get("class")} engine\'s timestep '
                 'is set in its own input; choose a divisor of the subcycles')
    return eng


def _absolute(cfg, run_dir):
    """Relative input paths of the template made absolute (the new run lives elsewhere)."""
    def fix(v):
        if isinstance(v, str) and v and not os.path.isabs(v) and os.path.exists(os.path.join(run_dir, v)):
            return os.path.abspath(os.path.join(run_dir, v))
        return v
    for sec, key in (('engine', 'input_path'), ('engine', 'exe_path'), ('orderparameter', 'module')):
        if key in cfg.get(sec, {}):
            cfg[sec][key] = fix(cfg[sec][key])
    if 'files' in cfg.get('runner', {}):
        cfg['runner']['files'] = [fix(v) for v in cfg['runner']['files']]
    return cfg


def staple_toml(template, run_dir, interfaces, cycles, frame_factor=1, seed=None):
    cfg = _absolute(be.read_toml(template), run_dir)
    for k in ('current', 'infinit'):
        cfg.pop(k, None)
    cfg.get('output', {}).pop('data_file', None)
    n = len(interfaces)
    sim = cfg['simulation']
    sim.update(interfaces=[float(v) for v in interfaces], steps=int(cycles), load_dir='load', mode='staple',
               shooting_moves=['sh'] * n, staple_infinite_swap=True)
    if seed is not None:
        sim['seed'] = int(seed)
    ts = sim.setdefault('tis_set', {})
    ts['staple'] = True
    if 'maxlength' in ts:
        ts['maxlength'] = int(ts['maxlength']) * int(frame_factor)
    cfg['engine'] = frame_engine(cfg['engine'], int(frame_factor))
    cfg['runner']['workers'] = max(1, min(int(cfg['runner'].get('workers', 1)), n - 1))
    return cfg


def place(run_dir, ic, frame_factor=1, bridge='brownian', burn_in=0.1, log=None, max_paths=5000, region_paths=400):
    from loop import passes
    src = read_run(run_dir, burn_in)
    paths = itf.refine_frames(run_paths(src['runs'], total=max_paths), frame_factor, kind=bridge)
    # a staple source's measured local p bans the windows it sampled below the p-floor (infinit: none measured)
    # shooting-region lengths on the newest paths only (the loop: the last run's own paths), the gate on all of them
    rpaths = itf.refine_frames(run_paths(src['runs'], total=region_paths), frame_factor, kind=bridge)
    placed = passes.dp_set(src['levels'], paths, ic, 'staple', run_dir if src['kind'] == 'staple' else None, rpaths, log)
    return src, paths, placed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run_dir')
    ap.add_argument('--out', help='write a staple run directory here (must not exist)')
    ap.add_argument('--cycles', type=int, help='steps of the new run (default: the source toml\'s)')
    ap.add_argument('--seed', type=int, help='random seed of the new run (default: the source\'s + 1)')
    ap.add_argument('--frame-factor', type=int, default=1, help='frames this many times denser in the new run')
    ap.add_argument('--bridge', choices=['brownian', 'linear'], default='brownian')
    ap.add_argument('--config', help='a loop config whose [interfaces] replaces the defaults')
    ap.add_argument('--set', action='append', default=[], help='[interfaces] key=value (repeatable)')
    ap.add_argument('--burn-in', type=float, default=0.1)
    ap.add_argument('--max-paths', type=int, default=5000, help='paths used by the placement, newest first')
    ap.add_argument('--region-paths', type=int, default=400, help='newest paths the shooting-region lengths are '
                    'measured on (the split step)')
    ap.add_argument('--seed-scan', type=int, default=1500, help='newest stored paths read as seed candidates '
                    '(memory: every column of every frame is held)')
    ap.add_argument('--template', help='infretis.toml to take engine, order parameter, runner and tis_set from '
                    '(default: the source run\'s), e.g. a staple run\'s with an extended order parameter; its relative '
                    'input paths are made absolute against its own directory')
    ap.add_argument('--seed-from', nargs='+', default=[], help='more run directories to cut seed paths from (same '
                    'order parameter, after the source run)')
    a = ap.parse_args()
    ic = dict(DEFAULTS)
    if a.config:
        from loop import controller
        ic.update(controller.load_loop_config(a.config)['interfaces'], method='dp', levels='model')
    for kv in a.set:
        k, v = kv.split('=', 1)
        ic[k] = _val(v)
    run_dir = os.path.abspath(a.run_dir)
    log = os.path.join(a.out, 'placement.log') if a.out else os.path.abspath('placement.log')
    if a.out:
        if os.path.exists(a.out):
            sys.exit(f'{a.out} exists')
        os.makedirs(a.out)
    src, paths, placed = place(run_dir, ic, a.frame_factor, a.bridge, a.burn_in, log, a.max_paths, a.region_paths)
    print(f'{src["kind"]} run, {len(paths)} paths, P_B {src["levels"].h_state_a:.3g}, '
          f'frame factor {a.frame_factor}' + (f' ({a.bridge} bridge)' if a.frame_factor > 1 else ''))
    if placed is None:
        sys.exit('no interface set with two or more interior interfaces passes the gate (see the log)')
    lv = placed['interfaces']
    ck = placed['check']
    m = src['levels']                                   # local p of the final set (the split step adds interfaces)
    h_a, h_b = itf.state_levels(m, itf._steps(paths), lv[0], lv[-1])
    h = np.r_[h_a, np.clip(m.h_of_lambda(np.asarray(lv[1:-1])), 1e-300, 1 - 1e-12), h_b]
    placed['p'] = [float(itf._pair_p(h[j], h[j + 1], j == 0, j + 2 == len(lv), h_a > 0, h_b < 1))
                   for j in range(len(lv) - 1)]
    placed['h'] = [float(x) for x in h]
    print(f'{len(lv)} interfaces (bandwidth {ck.get("bandwidth", float("nan")):.0f}, gate '
          f'{"ok" if ck["ok"] else ck["fails"][:3]}):')
    for j in range(len(lv) - 1):
        print(f'  {lv[j]:.5g} -> {lv[j + 1]:.5g}  p {placed["p"][j]:.3f}  q {h[j]:.3g} -> {h[j + 1]:.3g}')
    if ck.get('notes'):
        print('  notes (not failing):', ck['notes'][:6])
    rep = dict(source=run_dir, kind=src['kind'], interfaces=lv, p=placed['p'], h=placed['h'], bandwidth=ck.get('bandwidth'),
               notes=[list(map(str, n)) for n in ck.get('notes', [])],
               frame_factor=a.frame_factor, bridge=a.bridge, settings=ic)
    if not a.out:
        print(json.dumps(dict(interfaces=lv)))
        return
    tpath = os.path.abspath(a.template) if a.template else src['toml']
    tmpl = be.read_toml(tpath)
    cfg = staple_toml(tpath, os.path.dirname(tpath), lv, a.cycles or tmpl['simulation'].get('steps', 10000), a.frame_factor,
                      a.seed if a.seed is not None else int(tmpl['simulation'].get('seed', 0)) + 1)
    be.write_toml(cfg, os.path.join(a.out, 'infretis.toml'))
    srcp = seed_mod.run_stored_paths(list(dict.fromkeys([r[0] for r in src['runs']])) + [os.path.abspath(d) for d in a.seed_from],
                                     max_paths=a.seed_scan)
    try:
        dirs, tainted, seeds = seed_mod.build_seeds(None, None, lv, 'staple', os.path.join(a.out, 'load'), stored=srcp)
    except seed_mod.SeedError as e:
        with open(os.path.join(a.out, 'placement.json'), 'w') as f:
            json.dump(dict(rep, seeds=None, seed_error=str(e)), f, indent=1)
        sys.exit(f'infretis.toml and placement.json written, but no seeds: {e}\n({len(srcp)} source paths with '
                 'frames; a pruned run keeps only its active ones: add runs with --seed-from, or seed load/ yourself)')
    be.write_taint(a.out, tainted, f'seeds from {run_dir}')
    with open(os.path.join(a.out, 'placement.json'), 'w') as f:
        json.dump(dict(rep, seeds={str(k): v for k, v in seeds.items()}), f, indent=1,
                  default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    print(f'written {a.out}: infretis.toml, load/0..{len(lv) - 1}, placement.json; start: cd {a.out} && infretisrun -i infretis.toml')


if __name__ == '__main__':
    main()

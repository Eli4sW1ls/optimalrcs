#!/usr/bin/env python3
"""Basin checks after a per-basin infinit run, stored so that they also seed the StapleTIS run (aire/AIRE.md §4).

A basin check is unbiased MD continued from the END frame of a reactive infinit path, with that frame's own
velocities. Path + check are therefore one continuous MD trajectory: it crosses lambda_B of the run, relaxes into
whatever lies beyond (the next basin, or back), and fluctuates there. That is exactly the stretch that no infinit
path covers (paths stop at lambda_B; the next run's [0-] only reaches down from its lambda_A), so its frames give the
staple seeds of the interfaces between lambda_B(i) and lambda_A(i+1) and inside the basin.

    python basin_check.py list    <campaign> <run>      (reactive paths of <campaign>/<run>, labelled by their ends)
    python basin_check.py start   <campaign> <path dir> <check dir> [--row -1]
    python basin_check.py package <campaign> <check dir> [--no-prefix]
    python basin_check.py summary <check dir> [<check dir> ...]

list     every stored path of the run that reaches lambda_B, with its end frame's lambda and stage CVs, whether
         its trajectory files are still all present (only those can be started from), and a level label.
start    hard-links the source path's files into <check>/src/ (so infretis' delete_old cannot remove them),
         writes <check>/start.trr (the frame of traj.txt row --row, default the last = the path end, velocities
         multiplied by its vel flag so they point forward in time) and info.json (source, lambda, interfaces).
package  (after basin_check.sh has run the MD) evaluates the order parameter of the run's toml on every frame of
         seg1.trr (x+v every 0.2 ps, the infretis stride) and writes <check>/path/{order.txt, traj.txt, accepted/}
         in infretis' load format: the source path (all rows but its last, which is seg1 frame 0) followed by seg1.
         make_seeds.py --src <check>/path cuts staples from it like from any infinit path. Also writes cvs.txt
         (seg1 + seg2, every 1 ps) for the metastability verdict.
summary  per check: lambda percentiles, time below lambda_A / above lambda_B of the source run, the level at the
         end, and medians of the stage CVs over the last half: does it stay (a basin), fall back, or move on?

Needs numpy, MDAnalysis and the campaign's src_orderp.py (the infretis env on Aire).
"""
import argparse
import json
import os
import sys

import numpy as np

try:
    import tomllib
except ImportError:                                       # pragma: no cover
    import tomli as tomllib


def rows(fn):
    with open(fn) as f:
        return [ln.split() for ln in f if ln.strip() and not ln.startswith('#')]


def op_factory(campaign):
    """SrcDasatinibCV exactly as the infinit toml builds it (conf, ref, lam = global)."""
    sys.path.insert(0, campaign)
    import src_orderp
    g = os.path.join(campaign, 'gromacs_input')
    calc = src_orderp.SrcCalc(os.path.join(g, 'conf.gro'), os.path.join(g, 'ref.gro'))

    def f(pos_nm, dims):
        v = calc.compute(pos_nm, dims)
        return [src_orderp.global_lambda(v)] + list(v)
    return f, src_orderp.CV_NAMES


def dims_nm(ts):
    return np.r_[ts.dimensions[:3] / 10.0, ts.dimensions[3:]]


LEVELS = ((0.5, 'bound'), (1.5, 'level 1 (salt bridge)'), (2.5, 'level 2 (T338)'), (3.6, 'level 3 (one hinge)'),
          (4.5, 'level 4 (surface)'), (np.inf, 'unbound'))


def cmd_list(a):
    run = os.path.join(os.path.abspath(a.campaign), a.run)
    with open(os.path.join(run, 'infretis.toml'), 'rb') as f:
        intf = [float(x) for x in tomllib.load(f)['simulation']['interfaces']]
    lb = intf[-1]
    names = None
    sys.path.insert(0, os.path.abspath(a.campaign))
    import src_orderp
    names = ['lam'] + list(src_orderp.CV_NAMES)
    ix = {n: i for i, n in enumerate(names)}
    load = os.path.join(run, 'load')
    out = []
    for p in sorted((int(x) for x in os.listdir(load) if x.isdigit())):
        d = os.path.join(load, str(p))
        if not os.path.isfile(os.path.join(d, 'order.txt')):
            continue
        op = np.array([[float(x) for x in r[1:]] for r in rows(os.path.join(d, 'order.txt'))])
        if len(op) == 0 or op[:, 0].max() <= lb:
            continue
        files = {r[1] for r in rows(os.path.join(d, 'traj.txt'))} if os.path.isfile(os.path.join(d, 'traj.txt')) else {''}
        have = all(os.path.isfile(os.path.join(d, 'accepted', fn)) for fn in files)
        e = op[-1]
        lvl = next(n for x, n in LEVELS if e[0] < x)
        out.append((p, len(op), have, e, lvl))
    print(f'{run}: {len(out)} stored paths reach lambda_B = {lb}  (files: trajectory files all present)')
    print(f'{"path":>6} {"len":>6} {"files":>5} {"lam_end":>7} {"d_KE":>5} {"d_aC":>5} {"d_T338":>6} {"T338ins":>7} '
          f'{"d_E339":>6} {"M341max":>7} {"d_clear":>7}  level')
    for p, n, have, e, lvl in out:
        print(f'{p:>6} {n:>6} {"yes" if have else "no":>5} {e[0]:>7.2f} {e[ix["d_KE"]]:>5.2f} {e[ix["d_aC"]]:>5.2f} '
              f'{e[ix["d_T338"]]:>6.2f} {e[ix["w_T338_ins"]]:>7.2f} {e[ix["d_E339"]]:>6.2f} '
              f'{max(e[ix["d_M341_N"]], e[ix["d_M341_O"]]):>7.2f} {e[ix["d_clear"]]:>7.2f}  {lvl}')


def cmd_start(a):
    import MDAnalysis as mda
    camp, src, chk = map(os.path.abspath, (a.campaign, a.path, a.check))
    if os.path.exists(os.path.join(chk, 'info.json')):
        sys.exit(f'{chk} already set up')
    os.makedirs(os.path.join(chk, 'src', 'accepted'))
    tj = rows(os.path.join(src, 'traj.txt'))
    op = np.array([[float(x) for x in r] for r in rows(os.path.join(src, 'order.txt'))])
    if len(tj) != len(op):
        sys.exit(f'{src}: traj.txt {len(tj)} rows, order.txt {len(op)}')
    for fn in sorted({r[1] for r in tj}):
        os.link(os.path.join(src, 'accepted', fn), os.path.join(chk, 'src', 'accepted', fn))
    for fn in ('traj.txt', 'order.txt'):
        os.link(os.path.join(src, fn), os.path.join(chk, 'src', fn))
    k = a.row % len(tj)
    _, fn, idx, vel = tj[k]
    conf = os.path.join(camp, 'gromacs_input', 'conf.gro')
    if fn.endswith('.g96'):
        sys.exit(f'row {k} is a .g96 frame (a shooting point); pick a trr row with --row')
    u = mda.Universe(conf, os.path.join(src, 'accepted', fn))
    ts = u.trajectory[int(idx)]
    if not ts.has_velocities:
        sys.exit(f'{fn} frame {idx} has no velocities')
    ts.velocities *= int(vel)                             # -1: stored backward in time -> forward velocities
    with mda.Writer(os.path.join(chk, 'start.trr'), u.atoms.n_atoms) as w:
        w.write(u.atoms)
    toml = os.path.join(os.path.dirname(os.path.dirname(src)), 'infretis.toml')
    intf = []
    if os.path.isfile(toml):
        with open(toml, 'rb') as f:
            intf = [float(x) for x in tomllib.load(f)['simulation']['interfaces']]
    info = dict(source=src, row=k, n_rows=len(tj), lam=float(op[k, 1]), lam_max_path=float(op[:, 1].max()),
                interfaces=intf, vel_flag=int(vel))
    if intf and op[k, 1] <= intf[-1]:
        print(f'WARNING: start lambda {op[k, 1]:.3f} is not beyond lambda_B {intf[-1]}: this row is not the reactive '
              f'end (a reversed path ends in A: its B end is row 0, whose continuation runs backward in time)')
    json.dump(info, open(os.path.join(chk, 'info.json'), 'w'), indent=1)
    print(f'{chk}: start = row {k}/{len(tj)} of {src} (lambda {op[k, 1]:.3f}, vel flag {vel}); '
          f'source interfaces {intf[:1]}..{intf[-1:]}')


def cmd_package(a):
    import MDAnalysis as mda
    camp, chk = map(os.path.abspath, (a.campaign, a.check))
    info = json.load(open(os.path.join(chk, 'info.json')))
    f, names = op_factory(camp)
    conf = os.path.join(camp, 'gromacs_input', 'conf.gro')
    seg1 = os.path.join(chk, 'seg1.trr')
    u = mda.Universe(conf, seg1)
    op1 = np.array([f(u.atoms.positions / 10.0, dims_nm(ts)) for ts in u.trajectory])
    n1 = len(op1)
    if abs(op1[0, 0] - info['lam']) > 2e-3:
        sys.exit(f'seg1 frame 0 lambda {op1[0, 0]:.4f} != source row lambda {info["lam"]:.4f}: not a continuation')
    out = os.path.join(chk, 'path')
    if os.path.exists(out):
        sys.exit(f'{out} exists; remove it to repackage')
    os.makedirs(os.path.join(out, 'accepted'))
    name = f'bc_{os.path.basename(chk)}_seg1.trr'
    os.link(seg1, os.path.join(out, 'accepted', name))
    tj, op = [], []
    if not a.no_prefix:
        stj = rows(os.path.join(chk, 'src', 'traj.txt'))[:info['row']]
        sop = np.array([[float(x) for x in r] for r in rows(os.path.join(chk, 'src', 'order.txt'))])[:info['row']]
        for fn in sorted({r[1] for r in stj}):
            os.link(os.path.join(chk, 'src', 'accepted', fn), os.path.join(out, 'accepted', fn))
        tj += [(r[1], int(r[2]), int(r[3])) for r in stj]
        op += [row[1:] for row in sop]
    tj += [(name, i, 1) for i in range(n1)]
    op += list(op1)
    note = (f'basin check {os.path.basename(chk)}: '
            + ('' if a.no_prefix else f'source path rows 0-{info["row"] - 1} + ')
            + f'unbiased MD from source row {info["row"]} ({n1} frames, 0.2 ps)')
    with open(os.path.join(out, 'traj.txt'), 'w') as fh:
        fh.write(f'# {note}\n#     Step              Filename       index    vel\n')
        for i, (fn, idx, vel) in enumerate(tj):
            fh.write(f'{i:>10}  {fn:>20s}  {idx:>10}  {vel:>5}\n')
    with open(os.path.join(out, 'order.txt'), 'w') as fh:
        fh.write(f'# {note}\n#     Time       Orderp\n')
        for i, row in enumerate(op):
            fh.write(f'{i:>10d}' + ''.join(f'{v:>12.6f}' for v in row) + '\n')
    # verdict data: seg1 every 1 ps + seg2 (xtc, every 1 ps)
    cv = [np.r_[i * 0.2, row] for i, row in enumerate(op1) if i % 5 == 0]
    seg2 = os.path.join(chk, 'seg2.xtc')
    if os.path.isfile(seg2):
        t0 = (n1 - 1) * 0.2
        u2 = mda.Universe(conf, seg2)
        t_first = u2.trajectory[0].time
        for ts in u2.trajectory:
            cv.append(np.r_[t0 + ts.time - t_first, f(u2.atoms.positions / 10.0, dims_nm(ts))])
    np.savetxt(os.path.join(chk, 'cvs.txt'), np.array(cv), fmt='%.5g',
               header='time_ps lam_global ' + ' '.join(names))
    print(f'{out}: {len(tj)} rows ({len(tj) - n1} from the source path, {n1} from seg1); cvs.txt {len(cv)} rows')


def cmd_summary(a):
    for chk in a.check:
        info = json.load(open(os.path.join(chk, 'info.json')))
        with open(os.path.join(chk, 'cvs.txt')) as fh:
            names = fh.readline().lstrip('# ').split()
        X = np.loadtxt(os.path.join(chk, 'cvs.txt'))
        c = {n: X[:, i] for i, n in enumerate(names)}
        t, lam = c['time_ps'] / 1000.0, c['lam_global']
        la, lb = (info['interfaces'][0], info['interfaces'][-1]) if info['interfaces'] else (np.nan, np.nan)
        half = t >= t[-1] / 2
        below = np.flatnonzero(lam < la)
        p = np.quantile(lam[half], [0.05, 0.5, 0.95])
        print(f'{os.path.basename(chk)}: {t[-1]:.1f} ns from lambda {info["lam"]:.2f} '
              f'(source interfaces {la:.3f} .. {lb:.3f})')
        print(f'  lambda, 2nd half: p5 {p[0]:.2f}  p50 {p[1]:.2f}  p95 {p[2]:.2f};  end {lam[-1]:.2f};  '
              f'max {lam.max():.2f}')
        print(f'  below lambda_A of the source run: {np.mean(lam < la) * 100:.1f} % of the time'
              + (f', first at {t[below[0]]:.2f} ns' if len(below) else '')
              + f';  above lambda_B: {np.mean(lam > lb) * 100:.1f} %')
        med = {k: np.median(c[k][half]) for k in ('d_KE', 'w_KE', 'd_aC', 'd_T338', 'w_T338_ins', 'd_E339',
                                                    'd_M341_N', 'd_M341_O', 'd', 'd_clear')}
        print('  2nd-half medians: ' + '  '.join(f'{k} {v:.2f}' for k, v in med.items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    li = sub.add_parser('list')
    li.add_argument('campaign')
    li.add_argument('run', help='run dir name in the campaign, e.g. b1')
    s = sub.add_parser('start')
    s.add_argument('campaign')
    s.add_argument('path', help='an infinit path dir with traj.txt, order.txt, accepted/ (e.g. b1/load/123)')
    s.add_argument('check', help='new dir for this check, e.g. <campaign>/b1_check/p123')
    s.add_argument('--row', type=int, default=-1, help='traj.txt row of the start frame (default: path end)')
    p = sub.add_parser('package')
    p.add_argument('campaign')
    p.add_argument('check')
    p.add_argument('--no-prefix', action='store_true', help='package seg1 alone, without the source path')
    m = sub.add_parser('summary')
    m.add_argument('check', nargs='+')
    a = ap.parse_args()
    {'list': cmd_list, 'start': cmd_start, 'package': cmd_package, 'summary': cmd_summary}[a.cmd](a)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Initial staple paths for seed_staple/ (one per ensemble), cut from the stored paths of the infinit run.

Standalone port of examples/param_lambda/loop/seed.py (same cutting and validation rules; needs numpy, infretis
and MDAnalysis, so it runs in the workstation's rctis venv). lambda is column 1 of order.txt in both runs (same
lambda). Only paths whose trajectory files are all still in load/<n>/accepted/ can seed.

Per ensemble column e (infretis windows (L, M, R); [0*] = (l0, l0, l1)):
  e = 0   [0-]: a stored path in A except its two end frames;
  e >= 1  [e-1*]: a segment that crosses M inside (L, R), extended outward on both sides until infretis' turn
          rule fires or A / B is reached (or the whole stored path), validated with infretis' StaplePath.
Source paths: infinit's active paths (restart.toml) first, then the newest; each used once if possible.

    python make_seeds.py --src ../infinit [--src <run or path dir> ...] --toml infretis.toml --out load [--max-len 200000] [--dry]

--src may be repeated (several infinit runs, basin-check paths of src_dasatinib/aire/basin_check.py); a --src that
holds traj.txt itself is one stored path.

The order rows of the seeds are recomputed from the trr frames with the run's own order parameter (the toml's
[orderparameter]; OP_npneq.py now writes 123 columns, infinit wrote 84), checking that lambda is unchanged;
--keep-order copies infinit's rows instead.

Writes load/<e>/{order.txt, traj.txt, accepted/} with the trajectory files hard-linked (no extra disk space as
long as infinit's copies exist; deleting infinit's load/ later does not touch them), or with --compact each seed's
own frames copied into accepted/seed_<e>.trr (a few GB in total with --max-len 3000; for copying to an HPC).
--max-len 3000 keeps every seed a short cut-out (2026-12-04: all 23 ensembles, <= 977 frames each).

    python make_seeds.py --src ../infinit --max-len 3000 --compact"""
import argparse
import os
import sys

import numpy as np

try:
    import tomllib
except ImportError:                                     # pragma: no cover
    import tomli as tomllib


# ---- cutting rules (from loop/seed.py) ----------------------------------------------------------------------
def is_zero_minus(lam, la):
    return len(lam) > 2 and np.count_nonzero(lam > la) <= 2 and lam[1] < la and lam[0] > la and lam[-1] > la


def window(intf, e):
    if e == 0:
        return [float("-inf"), intf[0], intf[0]]
    if e == 1:
        return [intf[0], intf[0], intf[1]]
    return [intf[e - 2], intf[e - 1], intf[e]]


def window_cores(lam, L, M, R):
    inside = (lam > L) & (lam < R)
    if not inside.any():
        return []
    edges = np.flatnonzero(np.diff(np.r_[False, inside, False]))
    out = []
    for a, b in zip(edges[::2], edges[1::2] - 1):
        lo, hi = max(a - 1, 0), min(b + 1, len(lam) - 1)
        seg = lam[lo:hi + 1]
        if seg.min() < M <= seg.max() and a > 0 and b < len(lam) - 1:
            out.append((int(a), int(b)))
    return out


def extend_turn(lam, interfaces, m_idx, j, direction):
    intf = np.asarray(interfaces, float)
    n_i = len(intf)
    L, R = intf[max(m_idx - 1, 0)], intf[min(m_idx + 1, n_i - 1)]
    if m_idx == 0:
        L = intf[0]
    k = j + direction
    if not 0 <= k < len(lam):
        return None
    if lam[k] <= intf[0] or lam[k] >= intf[-1]:
        return int(k)
    lr = -1 if lam[k] < L else (1 if lam[k] > R else None)
    if lr is None:
        return None
    o = lam[j::direction] if direction > 0 else lam[j::-1]
    t = np.arange(len(o))
    E = np.maximum.accumulate(o) if lr == 1 else np.minimum.accumulate(o)
    is_ext = (o == E)
    if lr == 1:
        cnt = np.searchsorted(intf, E, side='right')
        ok2 = cnt >= 2
        cond = intf[np.clip(cnt - 2, 0, n_i - 1)]
        fire_turn = ok2 & ~is_ext & (o <= cond)
    else:
        cnt = n_i - np.searchsorted(intf, E, side='left')
        ok2 = cnt >= 2
        cond = intf[np.clip(n_i - cnt + 1, 0, n_i - 1)]
        fire_turn = ok2 & ~is_ext & (o >= cond)
    fire = (o <= intf[0]) | (o >= intf[-1]) | (lr * o <= lr * intf[m_idx]) | fire_turn
    fire &= t >= 2
    if len(o) > 2 and ok2[2]:
        e2 = int(np.argmax(o[:3]) if lr == 1 else np.argmin(o[:3]))
        if e2 < 2 and np.any(lr * o[e2:3] <= lr * cond[2]):
            fire[2] = True
    hit = np.flatnonzero(fire)
    return None if not len(hit) else int(j + direction * hit[0])


def staple_candidates(lam, intf, e, max_candidates=5):
    L, M, R = window(intf, e)
    m_idx = e - 1 if e >= 2 else 0
    out = []
    for a, b in window_cores(lam, L, M, R):
        end = extend_turn(lam, intf, m_idx, b, +1)
        start = extend_turn(lam, intf, m_idx, a, -1)
        if start is not None and end is not None and end - start >= 3:
            out.append((start, end))
        if len(out) >= max_candidates:
            break
    return out


def validate_staple(op, intf, e):
    """infretis' own checks (StaplePath.check_turns / get_pptype / get_sh_region) + the [1+] rule of
    REPEX_state_staple.load_paths. op: (n, k) with column 0 = lambda."""
    from infretis.classes.staple_path import StaplePath
    from infretis.classes.system import System
    path = StaplePath()
    for row in op:
        f = System()
        f.order = row
        path.phasepoints.append(f)
    st, end, valid = path.check_turns(list(intf))
    if not valid:
        return False, '***'
    w = window(intf, e)
    try:
        pptype = path.get_pptype(list(intf), w)
        region = path.get_sh_region(list(intf), w)
    except Exception:
        return False, '***'
    if pptype == '***' or region == (0, 0) or region[0] > region[1] or region[0] <= 0 or region[1] >= len(op) - 1:
        return False, pptype
    if e == 2 and st[1] == end[1] == 0 and pptype != 'LML':
        return False, pptype
    if e == 1 and pptype == 'RMR':
        return False, pptype
    return True, pptype


# ---- stored paths -------------------------------------------------------------------------------------------
MULTI = False                                           # several --src: labels 'src:pnr'


def read_rows(fn):
    with open(fn) as f:
        return [ln for ln in f if ln.strip() and not ln.startswith('#')]


def stored_paths(src):
    """(label, load dir) of infinit paths with all trajectory files present: active ones first, then newest.
    src may also be one path dir (traj.txt + order.txt + accepted/, e.g. a basin check's path/)."""
    if os.path.isfile(os.path.join(src, 'traj.txt')):
        yield os.path.basename(os.path.dirname(os.path.abspath(src))) + '/path', src
        return
    load = os.path.join(src, 'load')
    active = []
    rt = os.path.join(src, 'restart.toml')
    if os.path.isfile(rt):
        with open(rt, 'rb') as f:
            active = [int(x) for x in tomllib.load(f).get('current', {}).get('active', [])]
    pnrs = sorted((int(x) for x in os.listdir(load) if x.isdigit()), reverse=True)
    order = [p for p in active if p in set(pnrs)] + [p for p in pnrs if p not in set(active)]
    seen = set()
    for p in order:
        d = os.path.join(load, str(p))
        tj = os.path.join(d, 'traj.txt')
        if not os.path.isfile(tj):
            continue
        files = {ln.split()[1] for ln in read_rows(tj)}
        if not all(os.path.isfile(os.path.join(d, 'accepted', fn)) for fn in files):
            continue
        key = tuple(sorted(files))                      # infinit renumbers: the same path under several numbers
        if key in seen:
            continue
        seen.add(key)
        yield (f'{os.path.basename(os.path.abspath(src))}:{p}' if MULTI else p), d


def load_order(d):
    rows = read_rows(os.path.join(d, 'order.txt'))
    op = np.array([[float(x) for x in r.split()] for r in rows])
    return op                                           # column 0 time, 1 lambda, 2.. CVs


def compact_frames(dst, src_dir, rows, conf, name):
    """Copy the seed's frames into one new trr (accepted/<name>.trr, frames in path order, velocities as stored,
    so the vel flags of traj.txt keep their meaning); .g96 frames are copied as files. Returns the new traj rows."""
    import shutil
    import MDAnalysis as mda
    out_trr = os.path.join(dst, 'accepted', f'{name}.trr')
    new_rows, u, cur, writer = [], None, None, None
    for r in rows:
        src = os.path.join(src_dir, 'accepted', r[1])
        if r[1].endswith('.g96'):
            if not os.path.exists(os.path.join(dst, 'accepted', r[1])):
                shutil.copy2(src, os.path.join(dst, 'accepted', r[1]))
            new_rows.append((r[1], int(r[2]), int(r[3])))
            continue
        if cur != src:
            u, cur = mda.Universe(conf, src), src
        u.trajectory[int(r[2])]
        if writer is None:
            writer = mda.Writer(out_trr, u.atoms.n_atoms)
        writer.write(u.atoms)
        new_rows.append((os.path.basename(out_trr), None, int(r[3])))
    if writer is not None:
        writer.close()
    k = 0                                               # frame numbers in the new trr, in write order
    for i, (fn, _, vel) in enumerate(new_rows):
        if fn.endswith('.trr'):
            new_rows[i] = (fn, k, vel)
            k += 1
    return new_rows


def write_seed(dst, src_dir, s, t, op, note, recompute=None, compact_conf=None, name='seed'):
    rows = [ln.split() for ln in read_rows(os.path.join(src_dir, 'traj.txt'))]
    if t >= len(rows) or len(rows) != len(op):
        raise ValueError(f'{src_dir}: traj.txt {len(rows)} rows, order.txt {len(op)}')
    os.makedirs(os.path.join(dst, 'accepted'))
    if compact_conf is not None:
        out_rows = compact_frames(dst, src_dir, rows[s:t + 1], compact_conf, name)
    else:
        for fn in sorted({r[1] for r in rows[s:t + 1]}):
            os.link(os.path.join(src_dir, 'accepted', fn), os.path.join(dst, 'accepted', fn))
        out_rows = [(r[1], int(r[2]), int(r[3])) for r in rows[s:t + 1]]
    with open(os.path.join(dst, 'traj.txt'), 'w') as f:
        f.write(f'# {note}\n#     Step              Filename       index    vel\n')
        for i, (fn, idx, vel) in enumerate(out_rows):
            f.write(f'{i:>10}  {fn:>20s}  {idx:>10}  {vel:>5}\n')
    s0 = s
    if recompute is not None:                           # this run's OP on the seed's own files (checks the copy)
        rows_op = []
        for i, (fn, idx, _) in enumerate(out_rows):
            new = recompute(os.path.join(dst, 'accepted', fn), idx)
            if abs(new[0] - op[s0 + i, 1]) > 1e-3:
                raise ValueError(f'{dst} frame {i}: lambda {new[0]:.4f} recomputed, {op[s0 + i, 1]:.4f} stored')
            rows_op.append(new)
    else:
        rows_op = [row[1:] for row in op[s:t + 1]]
    with open(os.path.join(dst, 'order.txt'), 'w') as f:
        f.write(f'# {note}\n#     Time       Orderp\n')
        for i, row in enumerate(rows_op):
            f.write(f'{i:>10d}' + ''.join(f'{v:>12.6f}' for v in row) + '\n')


def order_function(cfg, toml_dir):
    """frame(trr file, index) -> order row of the run's order parameter ([orderparameter] of the toml), from the
    file's positions and velocities (what infretis hands the order parameter), or None if the OP is unchanged."""
    import importlib.util
    import MDAnalysis as mda
    opc = cfg['orderparameter']
    path = os.path.normpath(os.path.join(toml_dir, opc['module']))
    spec = importlib.util.spec_from_file_location('run_orderp', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    kw = {k: v for k, v in opc.items() if k not in ('class', 'module')}
    conf = kw.pop('conf', os.path.join(toml_dir, cfg['engine']['input_path'], 'conf.gro'))
    orderp = getattr(mod, opc['class'])(conf=conf, **kw)
    unis = {}

    def frame(trr, idx):
        if trr.endswith('.g96'):                        # single configurations (shooting points, initial frames)
            from infretis.classes.engines.gromacs import read_gromos96_file
            _, pos, vel, box = read_gromos96_file(trr)
            vel = np.asarray(vel, float) if vel is not None and np.size(vel) else None
            return orderp.compute(np.asarray(pos, float), np.asarray(box, float).ravel(), vel)
        if trr not in unis:
            unis.clear()                                # one trr open at a time
            unis[trr] = mda.Universe(conf, trr)
        ts = unis[trr].trajectory[idx]
        vel = ts.velocities / 10.0 if ts.has_velocities else None
        return orderp.compute(ts.positions / 10.0, ts.dimensions[:3] / 10.0, vel)
    print(f'order rows recomputed with {path} ({len(orderp.names)} columns)')
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', action='append', default=None,
                    help='infinit run dir or a single path dir; repeat for several (default ../infinit)')
    ap.add_argument('--toml', default='infretis.toml')
    ap.add_argument('--out', default='load')
    ap.add_argument('--max-len', type=int, default=None, help='longest seed (frames); default the toml maxlength')
    ap.add_argument('--dry', action='store_true', help='only report what would be cut')
    ap.add_argument('--max-candidates', type=int, default=500,
                    help='window crossings tried per stored path and ensemble (short cut-outs before whole paths)')
    ap.add_argument('--compact', action='store_true',
                    help='write each seed\'s frames into its own trr (portable, e.g. to an HPC) instead of '
                         'hard-linking the whole infinit trajectory files')
    ap.add_argument('--keep-order', action='store_true',
                    help="copy infinit's order rows instead of recomputing them with this run's order parameter")
    a = ap.parse_args()
    with open(a.toml, 'rb') as f:
        cfg = tomllib.load(f)
    intf = [float(x) for x in cfg['simulation']['interfaces']]
    max_len = a.max_len or int(cfg['simulation']['tis_set']['maxlength'])
    n = len(intf)
    if not a.dry and os.path.exists(a.out):
        sys.exit(f'{a.out} exists; remove it first')
    cache, chosen, used = {}, {}, set()
    global MULTI
    srcs = a.src or ['../infinit']
    MULTI = len(srcs) > 1
    paths = [pd for s in srcs for pd in stored_paths(s)]
    print(f'{len(paths)} stored paths with trajectory files')
    for e in range(n):
        found = None
        for prefer_unused in (True, False):
            for p, d in paths:
                if prefer_unused and p in used:
                    continue
                if p not in cache:
                    cache[p] = load_order(d)
                op = cache[p]
                lam = op[:, 1]
                if e == 0:
                    cands = [(0, len(lam) - 1)] if is_zero_minus(lam, intf[0]) else []
                else:
                    cands = staple_candidates(lam, intf, e, a.max_candidates) + [(0, len(lam) - 1)]
                for s, t in cands:
                    if t - s + 1 > max_len:
                        continue
                    ok, pp = (True, '0-') if e == 0 else validate_staple(op[s:t + 1, 1:], intf, e)
                    if ok:
                        found = (p, d, s, t, pp)
                        break
                if found:
                    break
            if found:
                break
        name = '[0-]' if e == 0 else f'[{e - 1}*]'
        if not found:
            sys.exit(f'ensemble {e} {name}: no stored path gives a valid staple path')
        p, d, s, t, pp = found
        used.add(p)
        chosen[e] = found
        lam = cache[p][s:t + 1, 1]
        print(f'{e:3d} {name:6s} path {str(p):>12s} frames {s:7d}-{t:7d} ({t - s + 1:7d}) {pp}  '
              f'lambda {lam.min():6.2f}-{lam.max():6.2f}')
    if a.dry:
        return
    recompute = None if a.keep_order else order_function(cfg, os.path.dirname(os.path.abspath(a.toml)))
    for e, (p, d, s, t, pp) in chosen.items():
        conf = os.path.join(os.path.dirname(os.path.abspath(a.toml)), cfg['engine']['input_path'], 'conf.gro')
        write_seed(os.path.join(a.out, str(e)), d, s, t, cache[p],
                   note=f'seed from infinit path {p} frames {s}-{t} ({pp})', recompute=recompute,
                   compact_conf=conf if a.compact else None, name=f'seed_{e}')
        print(f'  seed {e} written ({t - s + 1} frames)', flush=True)
    print(f'wrote {n} seed paths to {a.out}/')


if __name__ == '__main__':
    main()

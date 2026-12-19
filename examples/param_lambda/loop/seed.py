"""Seed paths: one valid initial path per ensemble of a new (lambda, interfaces) set, cut from stored paths.

The new lambda is evaluated on the recorded CV pool of every stored path (constraint 2 keeps the states exact,
so start/end-in-state conditions survive the switch). Per ensemble type:

- RETIS [0-]: a stored path that lies in A except for its two end frames.
- RETIS [i+]: a segment of a stored path from a frame in A to the next frame in A or B whose maximum lambda
  exceeds lambda_i (whole stored A-started paths, or the A-excursions of any path).
- staple [i*] (infretis windows (L, M, R) = (lambda_{i-1}, lambda_i, lambda_{i+1}); [0*] = (lambda_0, lambda_0,
  lambda_1)): a window segment that crosses M as the core, followed outward on both sides along the stored path
  until the sampler's turn rule (infretis `turn_detected`) fires or A / B is reached. The candidate is validated
  with infretis' own StaplePath (check_turns, get_sh_region, get_pptype).

Candidates are taken from the most recent passes first, untainted paths before tainted ones (constraint 7), each
stored path used once per seed set when possible. If an ensemble gets no candidate, `SeedError` names it.

The seeds are written as infretis load directories: order.txt = [lambda_new, cv_0, ...] per frame, traj.txt rows
of the stored path's frames (the trajectory files hard-linked into accepted/, so lineage inodes carry over).
"""
import os
import shutil

import numpy as np

import infretis_data

from loop import ase_systems
from loop.backends import infretis_backend as be


class SeedError(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------------------
# cutting rules on a lambda array
# ---------------------------------------------------------------------------------------------------
def retis_segments(lam, lambda_a, lambda_b):
    """(start, end) of every segment that starts with a frame in A and ends with the next frame in A or B."""
    in_a, in_b = lam <= lambda_a, lam >= lambda_b
    out = []
    starts = np.flatnonzero(in_a[:-1] & ~in_a[1:])          # an A frame followed by a frame outside A
    for s in starts:
        nxt = np.flatnonzero(in_a[s + 1:] | in_b[s + 1:])
        if len(nxt):
            out.append((int(s), int(s + 1 + nxt[0])))
    return out


def is_zero_minus(lam, lambda_a):
    """infretis' [0-] signature: all frames but at most two (the ends) in A, and frame 1 in A."""
    return len(lam) > 2 and np.count_nonzero(lam > lambda_a) <= 2 and lam[1] < lambda_a and lam[0] > lambda_a and lam[-1] > lambda_a


def window_cores(lam, L, M, R):
    """(start, end) of every maximal run of frames strictly inside (L, R) whose excursion (the run plus the
    frames just before and after it) crosses M."""
    inside = (lam > L) & (lam < R)
    if not inside.any():
        return []
    edges = np.flatnonzero(np.diff(np.r_[False, inside, False]))
    out = []
    for a, b in zip(edges[::2], edges[1::2] - 1):            # inclusive run [a, b]
        lo, hi = max(a - 1, 0), min(b + 1, len(lam) - 1)
        seg = lam[lo:hi + 1]
        if seg.min() < M <= seg.max() and a > 0 and b < len(lam) - 1:
            out.append((int(a), int(b)))
    return out


def extend_turn(lam, interfaces, m_idx, j, direction):
    """Follow the stored path from frame j outward (direction +1 forward, -1 backward) until infretis'
    turn_detected fires or A / B is reached. Returns the index of the last frame of the turn, or None.

    Vectorized form of the sampler's rule (infretis staple_path.turn_detected applied after every new frame, on the
    orders [lam[j], lam[j + d], ...]): with lr the side of the window the first new frame lies on and E_t the running
    extremum (max for lr = +1, min for lr = -1), the extension stops at the first t >= 2 where the new frame is in A
    or B, or lr * o_t <= lr * lambda_M, or o_t is not the extremum, at least two interfaces lie at or below (above)
    E_t, and lr * o_t <= lr * cond(E_t) with cond the second-highest (second-lowest) of them. (A point after the
    extremum that satisfies the condition fires at its own step, so the first such t is the stopping step; the
    first check, at three frames, also covers frames 0 and 1.) Checked against turn_detected on random walks.)"""
    intf = np.asarray(interfaces, float)
    n_i = len(intf)
    L, R = intf[max(m_idx - 1, 0)], intf[min(m_idx + 1, n_i - 1)]
    if m_idx == 0:
        L = intf[0]
    k = j + direction
    if not 0 <= k < len(lam):
        return None
    if lam[k] <= intf[0] or lam[k] >= intf[-1]:            # the sampler stops on entering A or B
        return int(k)
    lr = -1 if lam[k] < L else (1 if lam[k] > R else None)
    if lr is None:
        return None
    o = lam[j::direction] if direction > 0 else lam[j::-1]
    t = np.arange(len(o))
    E = np.maximum.accumulate(o) if lr == 1 else np.minimum.accumulate(o)
    is_ext = (o == E)
    if lr == 1:
        cnt = np.searchsorted(intf, E, side='right')          # interfaces <= E
        ok2 = cnt >= 2
        cond = intf[np.clip(cnt - 2, 0, n_i - 1)]
        fire_turn = ok2 & ~is_ext & (o <= cond)
    else:
        cnt = n_i - np.searchsorted(intf, E, side='left')      # interfaces >= E
        ok2 = cnt >= 2
        cond = intf[np.clip(n_i - cnt + 1, 0, n_i - 1)]
        fire_turn = ok2 & ~is_ext & (o >= cond)
    fire = (o <= intf[0]) | (o >= intf[-1]) | (lr * o <= lr * intf[m_idx]) | fire_turn
    fire &= t >= 2
    # the first check (3 frames) also sees frames 0 and 1 after the extremum, which had no check of their own
    if len(o) > 2 and ok2[2]:
        e2 = int(np.argmax(o[:3]) if lr == 1 else np.argmin(o[:3]))
        if e2 < 2 and np.any(lr * o[e2:3] <= lr * cond[2]):
            fire[2] = True
    hit = np.flatnonzero(fire)
    if not len(hit):
        return None
    return int(j + direction * hit[0])


def staple_candidates(lam, interfaces, e, max_candidates=5):
    """(start, end) candidates of a staple path for infretis ensemble column e (>= 1), cut from a stored path."""
    L, M, R = infretis_data.ensemble_window({'interfaces': list(interfaces), 'lambda_minus_one': None}, e)
    m_idx = e - 1 if e >= 2 else 0
    out = []
    for a, b in window_cores(lam, L, M, R):
        end = extend_turn(lam, interfaces, m_idx, b, +1)
        start = extend_turn(lam, interfaces, m_idx, a, -1)
        if start is not None and end is not None and end - start >= 3:
            out.append((start, end))
        if len(out) >= max_candidates:
            break
    return out


def validate_staple(op, interfaces, e):
    """infretis' own validity of a candidate staple path (order array (n, k), column 0 = lambda) in ensemble
    column e: valid turns, a shooting region, a path type; and the [1+] rule of REPEX_state_staple.load_paths.
    Returns (ok, pptype, sh_region)."""
    settings = {'interfaces': list(interfaces), 'lambda_minus_one': None}
    path = infretis_data._staple_path(op)
    st, end, valid = path.check_turns(list(interfaces))
    if not valid:
        return False, '***', (0, 0)
    window = infretis_data.ensemble_window(settings, e)
    try:
        pptype = path.get_pptype(list(interfaces), window)
        region = path.get_sh_region(list(interfaces), window)
    except Exception:
        return False, '***', (0, 0)
    if pptype == '***' or region == (0, 0) or region[0] > region[1] or region[0] <= 0 or region[1] >= len(op) - 1:
        return False, pptype, region
    if e == 2 and st[1] == end[1] == 0 and pptype != 'LML':
        return False, pptype, region
    if e == 1 and pptype == 'RMR':
        return False, pptype, region
    return True, pptype, region


# ---------------------------------------------------------------------------------------------------
# seed sets from the pool
# ---------------------------------------------------------------------------------------------------
_FILE_INDEX = {}


def _file_index(workdir):
    """{frame file name: path} of every frame file still present in <workdir>/load/*/accepted/ (cached)."""
    if workdir not in _FILE_INDEX:
        idx = {}
        load = os.path.join(workdir, 'load')
        if os.path.isdir(load):
            for d in os.listdir(load):
                acc = os.path.join(load, d, 'accepted')
                if os.path.isdir(acc):
                    for fn in os.listdir(acc):
                        idx.setdefault(fn, os.path.join(acc, fn))
        _FILE_INDEX[workdir] = idx
    return _FILE_INDEX[workdir]


def path_source(workdir, pnr):
    """Where the frames of stored path pnr of a run are: dict(rows=[(file, index, vel)], files={file: path}), or
    None. From load/<pnr>/traj.txt if the path directory exists; for a pruned run (loop/archive_runs.py keeps only
    the active paths) from the traj.txt rows in <workdir>/archive.h5, usable if every frame file it names is still
    present somewhere in the run's load/ (infretis hard-links frame files between paths, so the kept paths can hold
    them). The archive holds no coordinates, so a path whose frame files are all gone cannot seed."""
    d = os.path.join(workdir, 'load', str(pnr))
    if os.path.isfile(os.path.join(d, 'traj.txt')):
        rows = []
        with open(os.path.join(d, 'traj.txt')) as f:
            for line in f:
                if line.startswith('#') or not line.strip():
                    continue
                parts = line.split()
                rows.append((parts[1], int(parts[2]), int(parts[3])))
        acc = os.path.join(os.path.realpath(d), 'accepted')
        files = {}
        for fn in {r[0] for r in rows}:
            p = os.path.join(acc, fn)
            if not os.path.isfile(p):
                # a frame file removed from this path (delete_old, or a trr clean-up of a hand-made run such as
                # the G5 infinit's cleanup_trr): another kept path may hold the same hard-linked file
                p = _file_index(workdir).get(fn)
                if p is None:
                    return None
            files[fn] = p
        return dict(rows=rows, files=files)
    h5 = os.path.join(workdir, 'archive.h5')
    if not os.path.isfile(h5):
        return None
    import h5py
    with h5py.File(h5, 'r') as h:
        g = h.get(str(int(pnr)))
        if g is None or 'traj.txt' not in g:
            return None
        t = g['traj.txt'][()]
    rows = [(r['trajfile'].decode() if isinstance(r['trajfile'], bytes) else str(r['trajfile']), int(r['index']),
             int(r['vel'])) for r in t]
    idx = _file_index(workdir)
    names = {r[0] for r in rows}
    if not names <= idx.keys():
        return None
    return dict(rows=rows, files={fn: idx[fn] for fn in names})


def _stored_paths(pool, passes):
    """Stored whole paths, most recent pass first, untainted first within a pass (CVs only; lambda is evaluated
    lazily)."""
    out = []
    for k in sorted(passes, reverse=True):
        z, m = pool.load(k)
        starts = np.r_[0, np.cumsum(z['raw_n'])[:-1]]
        order = np.argsort(z['raw_tainted'], kind='stable')              # untainted first
        for i in order:
            out.append(dict(pass_index=k, workdir=m['workdir'], pnr=int(z['raw_pnr'][i]),
                            cv=z['raw_cv'][starts[i]:starts[i] + z['raw_n'][i]].astype(float),
                            tainted=bool(z['raw_tainted'][i])))
    return out


def run_stored_paths(run_dirs, max_paths=3000, max_scan=5000):
    """`_stored_paths` entries of finished runs instead of the pool: the paths with frames to cut seeds from
    (`path_source`: load/<pnr>, or for a pruned run its archive.h5 rows whose frame files are still in load/),
    newest first, untainted first within a run. cv is the recorded order [lambda, cv_0, ...] and lam its column 0,
    the run's own order parameter."""
    from inftools.istar.reading import OrderSource
    out = []
    for i, d in enumerate(dict.fromkeys(run_dirs)):
        load, h5 = os.path.join(d, 'load'), be.order_h5(d) or (os.path.join(d, 'archive.h5')
                                                               if os.path.isfile(os.path.join(d, 'archive.h5')) else None)
        pnrs = {int(x) for x in os.listdir(load) if x.isdigit()} if os.path.isdir(load) else set()
        if h5:
            import h5py
            with h5py.File(h5, 'r') as h:
                pnrs |= {int(k) for k in h.keys() if k.isdigit()}
        tainted = be.read_taint(d)
        rows = []
        with OrderSource(load_dir=load, h5_file=h5) as src:
            for pnr in sorted(pnrs, reverse=True)[:max_scan]:         # the newest; a pruned run has few with frames
                if len(rows) >= max_paths:
                    break
                where = path_source(d, pnr)
                op = src.get(pnr) if where is not None else None
                if op is not None and len(op) > 1:
                    op = np.asarray(op, float)
                    rows.append(dict(pass_index=i, workdir=d, pnr=pnr, cv=op, lam=op[:, 0], src=where,
                                     tainted=be.path_tainted(d, pnr, tainted)))
        out += sorted(rows, key=lambda r: r['tainted'])                 # stable: newest first within each group
    return out


def pool_seed_paths(pool):
    """Extra seed candidates of a loop whose pool paths carry no frames (pass 0 imported from a finished run whose
    load/ is gone, e.g. staple1): the paths with frames of the run directories in <loop_dir>/seed_dirs.json
    ({"dirs": [...], "n_cv": n}, written by controller.import_staple_pass0 from [pass0] seed_dirs), after every pool
    path. Their lambda is the new one (evaluated on their CVs), their order columns get the state column in front as
    the pool's do, and their pass index is 1000 + the position of the directory."""
    f = os.path.join(os.path.dirname(pool.dir), 'seed_dirs.json') if pool is not None else None
    if not f or not os.path.isfile(f):
        return []
    import json
    with open(f) as fh:
        c = json.load(fh)
    out = run_stored_paths(c['dirs'], max_paths=int(c.get('max_paths', 3000)))
    for p in out:
        p.pop('lam', None)
        if c.get('cv_names'):
            p['cv'] = ase_systems.to_loop_layout(p['cv'], c['cv_names'])
        elif p['cv'].shape[1] == int(c['n_cv']):
            p['cv'] = np.column_stack([p['cv'][:, 0], p['cv']])
        p['pass_index'] = 1000 + p['pass_index']
    return out


def build_seeds(pool, model, interfaces, mode, out_dir, passes=None, max_paths=3000, max_staple_len=None, log=None,
                stored=None):
    """One seed path directory per ensemble under out_dir/<i>. Returns (dirs, tainted_inodes, report).

    Paths are scanned in preference order (most recent pass, untainted, not yet used) and the first valid candidate
    per ensemble is taken, so lambda and the validity checks run only on the paths actually inspected. `stored`: the
    candidate paths themselves (`run_stored_paths`; pool and passes are then not used)."""
    passes = (pool.passes() if passes is None else passes) if stored is None else []
    # only paths whose frames can be found (path_source: the load directory, or for a pruned run the archive's
    # traj.txt with frame files still present) can seed; dropped before the cap, or the newest pruned runs fill it
    # (loop_z, 2026-11-20: [0-] found no candidate)
    paths, n_nosrc, nosrc_dirs = [], 0, set()
    for p in (_stored_paths(pool, passes) + pool_seed_paths(pool) if stored is None else stored):
        p['src'] = p.get('src') or path_source(p['workdir'], p['pnr'])
        if p['src'] is not None:
            paths.append(p)
        else:
            n_nosrc += 1
            nosrc_dirs.add(os.path.join(p['workdir'], 'load'))
        if len(paths) >= max_paths:
            break
    # last resort: artificial A -> B paths (loop/artificial_paths.py), all tainted, after every stored path
    if pool is not None:
        from loop import artificial_paths
        paths += artificial_paths.load(os.path.dirname(pool.dir))
    n = len(interfaces)
    la, lb = float(interfaces[0]), float(interfaces[-1])

    def lam_of(p):
        if 'lam' not in p:
            p['lam'] = model(p['cv'][:, 1:])                              # new lambda on the CV pool
        return p['lam']

    def candidates(e, p):
        lam = lam_of(p)
        if e == 0:
            return [(0, len(lam) - 1, {})] if is_zero_minus(lam, la) else []
        if mode == 'retis':
            lam_i = interfaces[max(e - 1, 0)]
            return [(s, t, dict(max_lambda=float(lam[s:t + 1].max()))) for s, t in retis_segments(lam, la, lb)
                    if lam[s:t + 1].max() > lam_i and t - s >= 2]
        out = []
        # the cut-outs around a window core, then the whole path (an active path of the ensemble is valid as it is;
        # the cut-outs miss some, which matters when few paths have frames left: a pruned run)
        for s, t in staple_candidates(lam, interfaces, e) + [(0, len(lam) - 1)]:
            if max_staple_len and t - s + 1 > max_staple_len:
                continue
            op = np.column_stack([lam[s:t + 1], p['cv'][s:t + 1, 1:]])
            ok, pptype, region = validate_staple(op, interfaces, e)
            if ok:
                out.append((s, t, dict(pptype=pptype, sh_region=region)))
                break                                                     # one per path is enough
        return out

    chosen, report, used = {}, {}, set()
    for e in range(n):
        found = None
        for prefer_unused in (True, False):
            for p in paths:
                key = (p['pass_index'], p['pnr'])
                if prefer_unused and key in used:
                    continue
                if p.get('src', True) is None:
                    continue                          # no frames left for this path (pruned run)
                c = candidates(e, p)
                if c:
                    found = (p, c[0])
                    break
            if found:
                break
        if not found:
            name = '[0-]' if e == 0 else ('[%d+]' % (e - 1) if mode == 'retis' else '[%d*]' % (e - 1))
            why = ''
            if n_nosrc:
                # the usual cause after moving a loop between machines: load/ missing or a dangling symlink
                why = (f'; {n_nosrc} stored paths have no frames (frames not found under '
                       f'{sorted(nosrc_dirs)[:3]}), {len(paths)} paths with frames were tried')
            raise SeedError(f'ensemble {e} ({name}): no stored path yields a valid path for interfaces '
                            f'{np.round(interfaces, 4).tolist()}{why}')
        p, (s, t, info) = found
        used.add((p['pass_index'], p['pnr']))
        chosen[e] = (p, s, t)
        report[e] = dict(pass_index=p['pass_index'], pnr=p['pnr'], frames=(s, t), tainted=p['tainted'], **info)
        if log:
            import common
            common.say(f'seed {e}: pass {p["pass_index"]} path {p["pnr"]} frames {s}-{t}', log=log)
    dirs, tainted = [], set()
    for e in range(n):
        p, s, t = chosen[e]
        dst = os.path.join(out_dir, str(e))
        write_seed(dst, p.get('src') or os.path.join(p['workdir'], 'load', str(p['pnr'])), s, t, p['lam'][s:t + 1], p['cv'][s:t + 1, 1:],
                   note=f'seed from pass {p["pass_index"]} path {p["pnr"]} frames {s}-{t}')
        dirs.append(dst)
        if p['tainted']:
            tainted |= be.path_inodes(dst)
    return dirs, tainted, report


def write_seed(dst, src_dir, start, end, lam, cvs, note=''):
    """Write one load path directory from frames [start, end] of a stored path: src_dir is its load directory or a
    `path_source` dict (traj.txt rows and frame-file locations, e.g. from a pruned run's archive)."""
    if isinstance(src_dir, dict):
        rows, where = src_dir['rows'], src_dir['files']
    else:
        rows = []
        with open(os.path.join(src_dir, 'traj.txt')) as f:
            for line in f:
                if line.startswith('#') or not line.strip():
                    continue
                parts = line.split()
                rows.append((parts[1], int(parts[2]), int(parts[3])))
        acc = os.path.join(os.path.realpath(src_dir), 'accepted')
        where = {fn: os.path.join(acc, fn) for fn in {r[0] for r in rows}}
    if end >= len(rows):
        raise ValueError(f'{src_dir if not isinstance(src_dir, dict) else "source"}: traj.txt has {len(rows)} rows, '
                         f'order.txt frames up to {end}')
    os.makedirs(os.path.join(dst, 'accepted'))
    files = sorted({r[0] for r in rows[start:end + 1]})
    for fn in files:
        src = where[fn]
        try:
            os.link(src, os.path.join(dst, 'accepted', fn))
        except OSError:
            shutil.copy2(src, os.path.join(dst, 'accepted', fn))
    with open(os.path.join(dst, 'traj.txt'), 'w') as f:
        f.write(f'# {note}\n#     Step              Filename       index    vel\n')
        for i, (fn, idx, vel) in enumerate(rows[start:end + 1]):
            f.write(f'{i:>10}  {fn:>20s}  {idx:>10}  {vel:>5}\n')
    with open(os.path.join(dst, 'order.txt'), 'w') as f:
        f.write(f'# {note}\n#     Time       Orderp\n')
        for i in range(len(lam)):
            # lambda at full precision: a frame within 1e-6 of an interface must stay on its side of it (6 decimals
            # moved a verify_1 seed start across 1.7233589, and infretis then found no start turn)
            f.write(f'{i:>10d}{lam[i]:>20.12f}' + ''.join(f'{v:>12.6f}' for v in cvs[i]) + '\n')
    return dst

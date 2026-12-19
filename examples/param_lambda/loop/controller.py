"""The loop controller: passes, pool, teacher, student, export, placement, seeding, diagnostics, stop, freeze.

    python run.py loop <config>                 run (resumes from the loop directory's state)
    python run.py loop <config> --pass0-only    pass 0 only (infinit with the seed order parameter)
    python run.py loop <config> --max-passes N

Loop directory: <examples/figures_by_potential/_shared/op_loop/<name>/> (common.out_dir of the config name):
    pass_0/            the infinit run (pass0.json, one infretis_data_<k>.txt + infretis_<k>.toml per iteration)
    pass_<k>/          the infretis run of pass k (k >= 1), its manifest.json
    pool/              frame pool (pool.py)
    models/            lambda exports per pass (lambda_<k>.npz) and their training info
    state.json         what has been done (resumable)
"""
import json
import os
import shutil
import time

import numpy as np

import common

from loop import env, ase_systems, inputs, manifest, pool as pool_mod
from loop.backends import infretis_backend as be


def loop_dir(cfg):
    root = os.environ.get('OP_LOOP_ROOT', os.path.join(common.OUT_ROOT, 'op_loop'))     # tests use a temporary root
    d = os.path.join(root, cfg['name'])
    os.makedirs(d, exist_ok=True)
    return d


def load_loop_config(name_or_path):
    cfg = common._read_toml(name_or_path)
    cfg['loop_dir'] = loop_dir(cfg)
    cfg['system_spec'] = ase_systems.get(cfg['system'], cfg.get('system_overrides'))
    inputs.apply_saved(cfg)                        # <loop_dir>/inputs.toml: the answers given at the loop's start
    duration_units(cfg)
    return cfg


def frame_ps(system):
    """Time between two stored frames (ps): the engine's timestep x the MD steps per frame (gmx_subcycles for a
    GROMACS system, else subcycles)."""
    return float(system['timestep']) * int(system.get('gmx_subcycles', system.get('subcycles', 1)))


def duration_units(cfg):
    """[interfaces] duration_budget_ps / duration_min_len_ps (simulated time) -> duration_budget / duration_min_len
    (frames), with frame_ps (default: the system's timestep x MD steps per frame) kept in [interfaces]. The duration
    rule and its re-check count frames; a budget in time stays the same when the frame stride changes."""
    ic = cfg.get('interfaces')
    if not ic or not any(k in ic for k in ('duration_budget_ps', 'duration_min_len_ps')):
        return
    fps = float(ic.get('frame_ps') or frame_ps(cfg['system_spec']))
    ic['frame_ps'] = fps
    if 'duration_budget_ps' in ic:
        ic['duration_budget'] = float(ic['duration_budget_ps']) / fps
    if 'duration_min_len_ps' in ic:
        ic['duration_min_len'] = int(round(float(ic['duration_min_len_ps']) / fps))


class State:
    def __init__(self, cfg):
        self.path = os.path.join(cfg['loop_dir'], 'state.json')
        self.data = manifest.read(self.path) if os.path.isfile(self.path) else dict(passes=[], md_steps=0, done=False)

    def save(self):
        manifest.write(self.path, **self.data)


# ---------------------------------------------------------------------------------------------------
# pass 0
# ---------------------------------------------------------------------------------------------------
def run_pass0(cfg, log=None):
    """infinit with the seed order parameter until B is reached; every iteration is stored as a pool pass."""
    system, run, p0 = cfg['system_spec'], cfg['run'], cfg['pass0']
    workdir = os.path.join(cfg['loop_dir'], 'pass_0')
    if not os.path.isfile(os.path.join(workdir, 'pass0.json')) and p0.get('import_staple_dir'):
        if os.path.isdir(workdir):
            raise FileExistsError(f'{workdir} exists without pass0.json: remove it to redo pass 0')
        rec = import_staple_pass0(workdir, p0, system, log=log)
    elif not os.path.isfile(os.path.join(workdir, 'pass0.json')) and p0.get('import_dir'):
        if os.path.isdir(workdir):
            raise FileExistsError(f'{workdir} exists without pass0.json: remove it to redo pass 0')
        rec = import_pass0(workdir, p0, system, log=log)
    elif not os.path.isfile(os.path.join(workdir, 'pass0.json')):
        if os.path.isdir(workdir):
            # [pass0] resume = true: continue an interrupted infinit run (infretis.toml with [infinit] cstep, restart.toml);
            # pass0_infinit.py takes the finished iterations from their restart_<k>.toml
            if not (p0.get('resume') and os.path.isfile(os.path.join(workdir, 'infretis.toml'))):
                raise FileExistsError(f'{workdir} exists without pass0.json: remove it to redo pass 0')
            common.say(f'pass 0: resuming infinit in {workdir}', log=log)
        else:
            be.write_pass0(workdir, system, run, p0, seed=int(cfg.get('seed', 0)))
            common.say(f'pass 0: infinit in {workdir}', log=log)
        rec = be.run_pass0(workdir, n_b=int(p0.get('n_b', 20)))
    else:
        with open(os.path.join(workdir, 'pass0.json')) as f:
            rec = json.load(f)
    common.say(f'pass 0: {len(rec["iterations"])} iterations, reached B: {rec["reached_b"]}, '
               f'{rec["saved_frames"]} saved frames, final interfaces {np.round(rec["final_interfaces"], 4).tolist()}', log=log)
    return workdir, rec


def import_staple_pass0(workdir, p0, system, log=None):
    """Pass 0 from a finished StapleTIS run ([pass0] import_staple_dir, e.g. runs/g5_tis/staple1) instead of infinit:
    pass_0/ becomes a run directory (infretis_data.txt and infretis.toml copied, archive.h5 a link to the run's order
    parameter archive [pass0] import_staple_h5, default <dir>/paths.h5, or the run's load/), with a one-iteration
    pass0.json (interfaces of the run). ingest_staple_pass0 stores it as an ordinary staple pass of the pool, so the
    placement's history, the duration rule and the passage weights treat it like any earlier staple run."""
    src = os.path.abspath(os.path.join(common.REPO, p0['import_staple_dir']) if not os.path.isabs(p0['import_staple_dir'])
                          else p0['import_staple_dir'])
    toml = os.path.join(src, p0.get('import_staple_toml', 'infretis.toml'))
    table = os.path.join(src, p0.get('import_staple_table', 'infretis_data.txt'))
    h5 = p0.get('import_staple_h5') or os.path.join(src, 'paths.h5')
    for f in (toml, table):
        if not os.path.isfile(f):
            raise FileNotFoundError(f)
    os.makedirs(workdir)
    shutil.copy2(table, os.path.join(workdir, 'infretis_data.txt'))
    shutil.copy2(toml, os.path.join(workdir, 'infretis.toml'))
    if os.path.isfile(h5):
        os.symlink(h5, os.path.join(workdir, 'archive.h5'))
    elif os.path.isdir(os.path.join(src, 'load')):
        os.symlink(os.path.join(src, 'load'), os.path.join(workdir, 'load'))
    else:
        raise FileNotFoundError(f'{h5}: no order parameter archive, and {src}/load does not exist')
    t = be.read_toml(toml)
    lam_b = float(system['lambda_b'])
    frames, n_b, n_rows = 0, 0, 0
    with open(table) as f:
        for line in f:
            if line.startswith('#') or not line.strip():
                continue
            parts = line.split()
            frames += int(float(parts[1]))
            n_b += float(parts[2]) >= lam_b
            n_rows += 1
    if p0.get('seed_dirs'):                 # the run's load/ is gone: seeds come from these run directories (seed.pool_seed_paths)
        dirs = [os.path.abspath(d if os.path.isabs(d) else os.path.join(common.REPO, d)) for d in p0['seed_dirs']]
        with open(os.path.join(os.path.dirname(workdir), 'seed_dirs.json'), 'w') as f:
            json.dump(dict(dirs=dirs, n_cv=len(system['cv_names']), cv_names=list(system['cv_names'])), f, indent=1)
    intfs = [float(v) for v in t['simulation']['interfaces']]
    rec = dict(iterations=[dict(cstep=n_rows, steps=n_rows, interfaces=intfs, data_file='infretis_data.txt',
                                toml='infretis.toml', saved_frames=frames, n_b=int(n_b), source_toml=toml,
                                source_table=table)],
               imported_from=src, reached_b=n_b > 0, saved_frames=frames, final_interfaces=intfs, staple=True)
    with open(os.path.join(workdir, 'pass0.json'), 'w') as f:
        json.dump(rec, f, indent=1)
    common.say(f'pass 0: imported the staple run {src} ({n_rows} rows, {len(intfs)} interfaces, {n_b} paths past '
               f'lambda_B)', log=log)
    return rec


def import_pass0(workdir, p0, system, log=None):
    """Pass 0 from an existing infinit run instead of running one ([pass0] import_dir; GROMACS systems).

    Every iteration k of the run (restart_<k>.toml, the last one restart.toml) becomes an iteration of pass0.json
    with its interfaces and its path table: [pass0] tables = a pattern with {k} for tables that replace the run's own
    (e.g. runs/g5_tis/loop/combine_with_active.py's <prefix>_it<k>.txt, which add the paths that were active when
    the iteration ended), else the run's data file of that iteration. pass_0/load is a symlink to the run's load/
    (infinit renumbers nothing across iterations: the tables' path numbers are load/<n>). The run is not modified."""
    src = os.path.abspath(os.path.join(common.REPO, p0['import_dir']) if not os.path.isabs(p0['import_dir'])
                          else p0['import_dir'])
    iters = []
    k = 1
    while os.path.isfile(os.path.join(src, f'restart_{k}.toml')):
        iters.append((k, os.path.join(src, f'restart_{k}.toml')))
        k += 1
    if os.path.isfile(os.path.join(src, 'restart.toml')):
        iters.append((k, os.path.join(src, 'restart.toml')))
    if not iters:
        raise FileNotFoundError(f'{src}: no restart_<k>.toml / restart.toml')
    os.makedirs(workdir)
    os.symlink(os.path.join(src, 'load'), os.path.join(workdir, 'load'))
    pc = os.path.join(src, 'last_infretis_pcross.txt')         # infinit's crossing probability: the measured levels
    if os.path.isfile(pc):                                      # of the placement (interfaces.measured_levels)
        os.symlink(pc, os.path.join(workdir, 'last_infretis_pcross.txt'))
    lam_b = float(system['lambda_b'])
    rec = dict(iterations=[], imported_from=src, reached_b=False, saved_frames=0)
    for k, toml in iters:
        t = be.read_toml(toml)
        table = (p0['tables'].format(k=k) if p0.get('tables') else os.path.join(src, t['output']['data_file']))
        table = table if os.path.isabs(table) else os.path.join(common.REPO, table)
        if not os.path.isfile(table):
            common.say(f'pass 0 import: iteration {k}: no table {table}, skipped', log=log)
            continue
        t['simulation']['load_dir'] = 'load'
        be.write_toml(t, os.path.join(workdir, f'infretis_{k}.toml'))
        shutil.copy2(table, os.path.join(workdir, f'infretis_data_{k}.txt'))
        frames, n_b = 0, 0
        with open(table) as f:
            for line in f:
                if line.startswith('#') or not line.strip():
                    continue
                parts = line.split()
                frames += int(float(parts[1]))
                n_b += float(parts[2]) >= lam_b
        rec['reached_b'] |= n_b > 0
        rec['saved_frames'] += frames
        rec['iterations'].append(dict(cstep=int(t['current']['cstep']), steps=int(t['current']['cstep']),
                                      interfaces=[float(v) for v in t['simulation']['interfaces']],
                                      data_file=f'infretis_data_{k}.txt', toml=f'infretis_{k}.toml',
                                      saved_frames=frames, n_b=int(n_b), source_toml=toml, source_table=table))
    rec['final_interfaces'] = rec['iterations'][-1]['interfaces']
    with open(os.path.join(workdir, 'pass0.json'), 'w') as f:
        json.dump(rec, f, indent=1)
    common.say(f'pass 0: imported {len(rec["iterations"])} infinit iterations from {src}', log=log)
    return rec


def _with_state_column(pieces, raw, names):
    """Runs whose order parameter is the system's CV source itself record [cv_0, ..., cv_n-1] (the state CV cv_0 is
    lambda; the derived CVs of the system, if any, are not recorded), the loop's runs [lambda, cv_0, ...]: append the
    derived CVs and put the state CV in front once more (ase_systems.to_loop_layout)."""
    n = len(names)
    if pieces['cv'].shape[1] in (n, n - len(ase_systems.derived_pairs(names))):
        pieces = dict(pieces, cv=ase_systems.to_loop_layout(pieces['cv'], names))
        raw = dict(raw, ops=[ase_systems.to_loop_layout(o, names) for o in raw['ops']])
    return pieces, raw


def ingest_staple_pass0(cfg, workdir, rec, log=None):
    """Store the imported staple run as pool pass 0 (kind 'staple': it is history for the placement like any later
    staple pass). All its paths and pieces ([pass0] burn_in rows dropped, no per-ensemble cap, [pass0] weighting, default
    path_f), in float32 so a 10^7-frame run stays under ~12 GB. The pieces are cut as sampled and mirrored (staple
    mode, no velocity CVs), exactly as tis_data / the NPNEq notebooks read them."""
    system, p0 = cfg['system_spec'], cfg['pass0']
    pool = pool_mod.Pool(cfg['loop_dir'])
    if pool.has(0):
        return pool, [0]
    r = cfg['run']
    sub = ase_systems.frame_steps(r.get('subcycles', 1), r.get('dt_factor', 1), r.get('frame_factor', 1))[1]
    it = rec['iterations'][0]
    data_file, toml_file = (os.path.join(workdir, it['data_file']), os.path.join(workdir, it['toml']))
    t0 = time.time()
    raw = be.raw_paths(workdir, data_file=data_file, toml_file=toml_file, dtype=np.float32)
    common.say(f'pool: pass 0 (staple import): {len(raw["rows"])} paths read in {time.time() - t0:.0f} s', log=log)
    pieces = be.load_pieces(workdir, burn_in_fraction=float(p0.get('burn_in', 0.0)), paths_per_ensemble=None,
                            weighting=p0.get('weighting', 'rejections'), data_file=data_file, toml_file=toml_file)
    pieces, raw = _with_state_column(pieces, raw, system['cv_names'])
    meta = dict(kind='staple', lambda_version='seed', lambda_model=None, interfaces=it['interfaces'], mode='staple',
                lambda_a=system['lambda_a'], lambda_b=system['lambda_b'], cv_names=system['cv_names'],
                state_cv=system['state_cv'], n_rows=len(raw['rows']), workdir=workdir, data_file=data_file,
                toml=toml_file, md_steps=int(it['saved_frames']) * sub, wall_seconds=None, cycles=it['steps'],
                imported_from=rec.get('imported_from'))
    m = pool.store(0, pieces, raw, meta)
    common.say(f'pool: pass 0 (staple import): {m["n_pieces"]} pieces, {m["n_frames"]} frames, {m["n_paths"]} paths', log=log)
    return pool, [0]


def ingest_pass0(cfg, workdir, rec, log=None):
    """Store every infinit iteration as a pool pass (pieces cut with its own interfaces, seed lambda)."""
    if rec.get('staple'):
        return ingest_staple_pass0(cfg, workdir, rec, log=log)
    system, pc = cfg['system_spec'], cfg['pool']
    pool = pool_mod.Pool(cfg['loop_dir'])
    r = cfg['run']                                              # MD steps per saved frame
    sub = ase_systems.frame_steps(r.get('subcycles', 1), r.get('dt_factor', 1), r.get('frame_factor', 1))[1]
    stored = []
    for i, it in enumerate(rec['iterations']):
        k = i
        if pool.has(k):
            stored.append(k)
            continue
        data_file = os.path.join(workdir, os.path.basename(it['data_file']))
        toml_file = os.path.join(workdir, it.get('toml', f'infretis_{it["cstep"] + 1}.toml'))
        pieces = be.load_pieces(workdir, burn_in_fraction=0.0, paths_per_ensemble=pc.get('cap_paths_per_ensemble'),
                                data_file=data_file, toml_file=toml_file,
                                # pass 0 runs RETIS with wire fencing: path_f / path_w undoes the WF acceptance
                                # weight (the loader's default); the path_f override is for staple runs
                                weighting=pc.get('weighting') if cfg['pass0'].get('mode', 'retis') == 'staple' else None)
        raw = be.raw_paths(workdir, data_file=data_file, toml_file=toml_file)
        pieces, raw = _with_state_column(pieces, raw, system['cv_names'])
        n_excl = 0
        if cfg['pass0'].get('exclude_box'):
            pieces, raw, n_excl = exclude_box(pieces, raw, cfg['pass0']['exclude_box'], system['cv_names'])
        meta = dict(kind='infinit', lambda_version='seed', lambda_model=None, interfaces=it['interfaces'],
                    mode=cfg['pass0'].get('mode', 'retis'), lambda_a=system['lambda_a'], lambda_b=system['lambda_b'],
                    cv_names=system['cv_names'], state_cv=system['state_cv'], n_rows=len(raw['rows']), workdir=workdir,
                    data_file=data_file, toml=toml_file, md_steps=int(it['saved_frames']) * sub,
                    wall_seconds=it.get('wall_seconds'), cycles=it['steps'], excluded_paths=n_excl)
        if system.get('exact'):
            q = ase_systems.exact_committor(system)
            pieces['q_exact'] = q(pieces['cv'][:, 1:]).astype(np.float32)
        m = pool.store(k, pieces, raw, meta)
        common.say(f'pool: pass {k} (infinit iteration {it["cstep"]}): {m["n_pieces"]} pieces, {m["n_frames"]} frames, '
                   f'{m["n_paths"]} paths' + (f' ({n_excl} paths in the exclusion box dropped)' if n_excl else ''), log=log)
        stored.append(k)
    return pool, stored


def exclude_box(pieces, raw, box, cv_names):
    """Drop every path with a frame inside `box` ({cv name: [lo, hi]}, all bounds must hold) from the pieces and
    the whole paths of a pass-0 store (M3 two-channel system: the initial data cover one channel only, `[pass0]
    exclude_box`). A path is judged on its whole stored trajectory and on its pieces. Only pass 0 is filtered: what
    the later passes sample is kept. Returns (pieces, raw, number of dropped paths)."""
    cols = [(1 + list(cv_names).index(c), float(lo), float(hi)) for c, (lo, hi) in box.items()]

    def inside(a):
        a = np.atleast_2d(a)
        m = np.ones(len(a), bool)
        for j, lo, hi in cols:
            m &= (a[:, j] >= lo) & (a[:, j] <= hi)
        return m.any()
    bad = {p for p, op in zip(raw['pnr'], raw['ops']) if inside(op)}
    starts = np.r_[0, np.cumsum(pieces['piece_n'])[:-1]]
    for i, p in enumerate(pieces['piece_pnr']):
        if int(p) not in bad and inside(pieces['cv'][starts[i]:starts[i] + pieces['piece_n'][i]]):
            bad.add(int(p))
    keep_piece = ~np.isin(pieces['piece_pnr'], list(bad))
    keep_frame = keep_piece[pieces['piece']]
    out = dict(pieces)
    out['cv'], out['t'] = pieces['cv'][keep_frame], pieces['t'][keep_frame]
    for key in ('piece_n', 'piece_w', 'piece_pnr', 'piece_ens', 'piece_row', 'piece_mirrored', 'piece_core', 'piece_tainted'):
        out[key] = pieces[key][keep_piece]
    out['piece'] = np.repeat(np.arange(int(keep_piece.sum()), dtype=np.int32), out['piece_n'])
    keep_raw = [p not in bad for p in raw['pnr']]
    r = dict(raw)
    for key in ('rows', 'pnr', 'ops', 'ptype', 'gen_ens', 'move', 'tainted', 'length'):
        r[key] = [v for v, k in zip(raw[key], keep_raw) if k]
    r['W'] = np.asarray(raw['W'])[np.asarray(keep_raw, bool)] if len(raw['W']) else raw['W']
    return out, r, len(bad)


# ---------------------------------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------------------------------
def cmd_loop(cfg, args):
    log = os.path.join(cfg['loop_dir'], 'loop.log')
    common.say(f'== loop {cfg["name"]} ({cfg["system"]}, {cfg["backend"]}) in {cfg["loop_dir"]}', log=log)
    inputs.resolve(cfg, args, log=log)               # prompt on a fresh loop (or --prompt), print the values in effect
    state = State(cfg)
    workdir, rec = run_pass0(cfg, log=log)
    pool, stored = ingest_pass0(cfg, workdir, rec, log=log)
    md0 = int(sum(pool.meta(k)['md_steps'] for k in stored))
    state.data['pass0'] = dict(workdir=workdir, pool_passes=stored, reached_b=rec['reached_b'], md_steps=md0)
    state.data['md_steps'] = (md0 + int(sum(p['cost']['md_steps'] for p in state.data['passes']))
                              + int(state.data.get('artificial_md_steps', 0)))      # loop/artificial_paths.py
    state.save()
    if getattr(args, 'pass0_only', False):
        return
    from loop import passes
    if state.data.get('done') and not os.path.isdir(os.path.join(cfg['loop_dir'], 'production')):
        state.data['done'] = False                       # the freeze was refused: continue
    if not state.data.get('done') and not os.path.isdir(os.path.join(cfg['loop_dir'], 'production')):
        passes.run_passes(cfg, state, pool, log=log, max_passes=getattr(args, 'max_passes', None))
    if getattr(args, 'production', False):
        run_production(cfg, log, name=getattr(args, 'production_name', None) or 'production')


def run_production(cfg, log=None, name='production'):
    """Run the frozen production directory <loop_dir>/<name> (lambda frozen; e.g. production_refill from
    loop.freeze_cmd --name) and its rate analysis (inftools iSTAR)."""
    from loop import rates
    out = os.path.join(cfg['loop_dir'], name)
    if not os.path.isfile(os.path.join(out, 'infretis.toml')):
        raise FileNotFoundError(f'{out}: no frozen production run (the loop has not finished)')
    if not os.path.isfile(os.path.join(out, 'restart.toml')):
        common.say(f'production: running {out}', log=log)
        cost = be.run(out)
    else:
        cost = be.cost(out)
    r = rates.staple_rate(out, burn_in=float(cfg.get('production', {}).get('burn_in', 0.1)))
    r['cost'] = cost
    ref = rates.reference_rate(cfg['system_spec'])
    if ref is not None:
        r['exact'] = ref
    manifest.write(os.path.join(out, 'rates.json'), **r)
    common.say(f'production: P_cross {r["pcross_global"]:.4g} (rel. error {r["rel_err_pcross"]:.2f}), rate '
               f'{r["rate_per_time"]:.4g} per time unit (rel. error {r["rel_err_rate"]:.2f})'
               + (f'; exact rate {r["exact"]["rate"]:.4g}' if 'exact' in r else ''), log=log)
    return r

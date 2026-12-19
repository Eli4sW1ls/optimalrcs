"""Passes k >= 1 of the loop (controller.cmd_loop calls run_passes):

    pool -> teacher (NPNEq, warm start) -> student (M3, warm start) -> export lambda_k
    -> diagnostics of lambda_{k-1} on the newest data (prospective) and stability against lambda_{k-1}
    -> plan (natural coordinate, ratio cap, length budget) -> gate (spacing checks on the stored paths under
       lambda_k, at the saved-frame resolution) -> seed paths -> infretis run of `cycles_per_pass` cycles with
       lambda_k frozen -> ingest -> re-check every spacing test on the pass's own paths
    -> stop test; freeze.

Every step writes into <loop_dir>/pass_<k>/ (manifest.json at the end) and state.json, so an interrupted pass is
redone from its last completed step.
"""
import json
import os
import time

import numpy as np

import common
from lambda_runtime import LambdaModel

from loop import diagnostics, explain, gpu, interfaces as itf, manifest, screen, seed as seed_mod, student, teacher
from loop.backends import infretis_backend as be


def _view(pool, cfg, need_labels=False):
    pc = cfg['pool']
    return pool.select(passes=pc.get('passes', 'all'), lineage=pc.get('lineage', 'exclude'),
                       burn_in=float(pc.get('burn_in', 0.0)), cap=pc.get('cap_paths_per_ensemble') or None,      # 0: no cap
                       block=float(pc.get('block', 0.1)), val_blocks=tuple(pc.get('val_blocks', [1])),
                       test_blocks=tuple(pc.get('test_blocks', [3])), need_labels=need_labels,
                       max_frames=pc.get('max_frames'), staple_first=bool(pc.get('staple_first', True)))


def _model_path(cfg, k):
    d = os.path.join(cfg['loop_dir'], 'models')
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f'lambda_{k}.npz')


def teach(cfg, pool, k, prev_model, log, cvs=None):
    """Labels for every frame of the selection (written back to the pool). `cvs`: the CVs of the fit (default
    all; the screening of the previous pass sets them)."""
    view = _view(pool, cfg)
    tc = dict(cfg['teacher'], name=cfg['name'])
    if cvs is not None:
        tc['cvs'] = list(cvs)
    # warm start (default): old frames keep their q, new frames start from the current model. [teacher] warm_start =
    # false: every pass fits from the linear ramp in the state CV, as pass 1 (loop_wq22 offline, final pool: linear
    # error 0.036 cold vs 0.056-0.062 warm; the logit error is lower for the warm labels, 1.2-1.3 vs 1.3-1.7)
    seed_q = None
    if tc.get('warm_start', True):
        seed_q = view.q_np.astype(float).copy()                 # old frames keep their q
        if prev_model is not None:
            new = ~np.isfinite(seed_q) & view.inside
            if new.any():
                seed_q[new] = prev_model.q(view.cv[new])        # new frames start from the current model
    prov = None
    n_b = int(tc.get('n_b', cfg['pass0'].get('n_b', 20)))
    if tc.get('provisional_b', True):
        _, arrivals = teacher.front(view, [view.lambda_b], n_front=n_b)
        if arrivals[0] < n_b:                                   # B not reached often enough: fit to the front
            lv = sorted(set(float(v) for ints in view.interfaces_of_pass.values() for v in ints))
            prov, _ = teacher.front(view, lv[:-1], n_front=int(tc.get('n_front', 50)))
            common.say(f'teacher: {arrivals[0]} paths reach B (< {n_b}); provisional B at s >= {prov}', log=log)
    common.mem('teacher: start (view, seed labels built)', log=log, trim=True)
    res = teacher.fit(view, tc, seed_q=seed_q, provisional_b=prov, seed=int(cfg.get('seed', 0)) + k, log=log,
                      out_dir=os.path.join(cfg['loop_dir'], f'pass_{k}') if cfg['run'].get('pass_figures', True) else None)
    common.mem('teacher: fit done', log=log, trim=True)
    pool.set_labels_from_view(view, res['q'])
    from loop import snapshot_labels
    snapshot_labels.save(cfg['loop_dir'], k)                    # the pool labels are overwritten next pass
    out = dict(n_frames=res['n_frames'], seconds=res['seconds'], iterations=res['iterations'], provisional_b=prov,
               cvs=res['features'], seeds=res.get('seeds'),
               final={key: v[-1] for key, v in res['history'].items() if v})
    if view.has_exact:
        ok = np.isfinite(res['q']) & view.inside
        out['rms_vs_exact'] = float(np.sqrt(np.average((res['q'][ok] - view.q_exact[ok]) ** 2, weights=view.w[ok])))
    return out


def learn(cfg, pool, k, prev_params, log, specs=None, view=None, front_s=None):
    """Student and export. `front_s`: the teacher's provisional B (state CV), or None: beyond it the exported
    lambda rises linearly in the state CV to lambda_B (lambda_runtime), instead of saturating where the labels were
    fitted to q = 1 (loop_stag pass 1: lambda flat at 0.307 from x = 0 to 1.2, no frames in the upper windows)."""
    view = view if view is not None else _view(pool, cfg, need_labels=True)
    params, info = student.train(view, cfg, seed=int(cfg.get('seed', 0)) + k,
                                 init_params=prev_params if cfg['student'].get('warm_start', True) else None, log=log,
                                 specs=specs)
    exp = student.build_export(view, params, cfg, front_s=front_s, blend=bool(cfg['student'].get('blend', True)), log=log)
    path = _model_path(cfg, k)
    np.savez(path, **exp)
    np.savez(path.replace('.npz', '_score.npz'), **params)
    return path, params, info, view


def _pass_figure(cfg, pool, k, model_path, interfaces, note, prev, log):
    """pass_<k>/interfaces_paths[_w..].png: the pass's interfaces over the (state CV, second CV) plane (3D systems:
    one slice per w well), the previous set, the exact isocommittors where known and a few of the pass's paths
    (loop.plots.fig_pass). Never stops the loop: a failure is logged."""
    if not cfg['run'].get('pass_figures', True):
        return []
    try:
        from loop import plots
        figs = plots.fig_pass(cfg, pool, k, model_path, interfaces, note, prev)
        if k >= 1:
            d = plots.fig_pass_diag(cfg, k)
            figs = figs + ([d] if d else [])
        common.say(f'pass {k}: figure {", ".join(figs)}', log=log)
        return figs
    except Exception as e:                                   # noqa: BLE001
        import traceback
        where = traceback.extract_tb(e.__traceback__)[-1]
        common.say(f'WARNING: pass {k} figure failed: {type(e).__name__}: {e} '
                   f'(at {os.path.basename(where.filename)}:{where.lineno} {where.name}: {where.line})', log=log)
        return []


def _confirm(cfg, k, figs, log, poll=20):
    """With [run] confirm_passes = true: wait after pass k until `python -m loop.confirm <config> continue|stop`
    writes pass_<k>/CONTINUE or STOP (stop = end the passes and freeze as usual). Returns 'continue' or 'stop'."""
    if not cfg['run'].get('confirm_passes', False):
        return 'continue'
    d = os.path.join(cfg['loop_dir'], f'pass_{k}')
    os.makedirs(d, exist_ok=True)
    flags = {name: os.path.join(d, name) for name in ('CONTINUE', 'STOP', 'WAITING')}
    if not (os.path.isfile(flags['CONTINUE']) or os.path.isfile(flags['STOP'])):
        with open(flags['WAITING'], 'w') as f:
            f.write('\n'.join(figs) + '\n')
        common.say(f'pass {k}: waiting for confirmation (figures: {", ".join(figs) or "none"}); '
                   f'python -m loop.confirm <config> continue|stop', log=log)
    while not (os.path.isfile(flags['CONTINUE']) or os.path.isfile(flags['STOP'])):
        time.sleep(poll)
    decision = 'stop' if os.path.isfile(flags['STOP']) else 'continue'
    if os.path.isfile(flags['WAITING']):
        os.remove(flags['WAITING'])
    common.say(f'pass {k}: confirmed, {decision}', log=log)
    return decision


def _duration_rel_budget(ic, state, log=None):
    """[interfaces] duration_rel = k: the duration budget (frames) of a pass is k x the median window q90 exit time of the
    first dp2 run's own paths (state.data['duration_ref'], frozen once: a reference recomputed every pass would shrink with
    every split), capped by the absolute duration_budget of the config (duration_budget_abs). Until the reference exists
    (pass 1) the absolute duration_budget applies. No-op without duration_rel."""
    k = float(ic.get('duration_rel', 0) or 0)
    ref = state.data.get('duration_ref')
    if k <= 0 or not ref:
        return
    cap = float(ic.get('duration_budget_abs', 0) or 0)
    ic['duration_budget'] = min(k * float(ref), cap) if cap > 0 else k * float(ref)
    common.say(f'duration_rel: budget {ic["duration_budget"]:.0f} frames = min({k:g} x reference {float(ref):.0f}, '
               f'ceiling {cap:.0f})', log=log)


def run_passes(cfg, state, pool, log=None, max_passes=None):
    sc = cfg['stop']
    run = cfg['run']
    system = cfg['system_spec']
    ic_rel = cfg.get('interfaces') or {}
    if ic_rel.get('duration_rel'):
        ic_rel.setdefault('duration_budget_abs', float(ic_rel.get('duration_budget', 0) or 0))   # the config's ceiling, read once
    mode = run.get('mode', 'staple')
    k0 = len(state.data['passes']) + 1
    prev_model = prev_params = None
    if state.data['passes']:
        last = state.data['passes'][-1]
        prev_model = LambdaModel(last['model'])
        prev_params = dict(np.load(last['model'].replace('.npz', '_score.npz')))
    n_done = 0
    k = k0
    # per-pass figure and optional confirmation ([run] pass_figures, confirm_passes): pass 0 before pass 1, and a
    # pass whose confirmation was still pending when the loop stopped
    if k0 == 1:
        figs = _pass_figure(cfg, pool, 0, None, seed_interfaces(cfg), 'infinit, seed lambda', None, log)
        if _confirm(cfg, 0, figs, log) == 'stop':
            return
    elif os.path.isfile(os.path.join(cfg['loop_dir'], f'pass_{k0 - 1}', 'WAITING')):
        if _confirm(cfg, k0 - 1, [], log) == 'stop':
            state.data['done'] = True
            state.save()
    while not state.data.get('done'):
        if k - 1 >= int(sc.get('max_passes', 5)) or state.data['md_steps'] >= float(sc.get('max_md_steps', np.inf)):
            common.say(f'stop: pass or MD-step budget reached ({k - 1} passes, {state.data["md_steps"]} MD steps)', log=log)
            break
        if max_passes is not None and n_done >= max_passes:
            break
        # the teacher sees every CV unless [screen] teacher = "kept": a CV the teacher never sees cannot shape the
        # labels, so the student could not bring it back in a later screening (loop_zw, 2026-11-17)
        # `[screen] cvs`: a fixed CV subset for teacher and student (loop_zu_xy: the embedding without its w)
        cvs = cfg.get('screen', {}).get('cvs')
        if cvs is None and state.data['passes'] and cfg.get('screen', {}).get('teacher', 'all') == 'kept':
            cvs = state.data['passes'][-1].get('cvs_kept')
        prev_rec = state.data['passes'][-1] if state.data['passes'] else None
        _duration_rel_budget(ic_rel, state, log)
        rec = one_pass(cfg, pool, k, prev_model, prev_params, mode, log, cvs=cvs,
                       prev_interfaces=prev_rec['interfaces'] if prev_rec else None)
        state.data['passes'].append(rec)
        state.data['md_steps'] += rec['cost']['md_steps']
        if ic_rel.get('duration_rel') and not state.data.get('duration_ref'):     # the first run's windows: the reference
            ex = [v for v in (rec['recheck'].get('exit_frames') or {}).values() if v is not None and np.isfinite(v) and v > 0]
            if ex:
                state.data['duration_ref'] = float(np.median(ex))
                common.say(f'duration_rel: reference = median window q90 exit time of pass {k} = '
                           f'{state.data["duration_ref"]:.0f} frames ({len(ex)} windows)', log=log)
        state.save()
        prev_model, prev_params = LambdaModel(rec['model']), dict(np.load(rec['model'].replace('.npz', '_score.npz')))
        n_done += 1
        rc = rec['recheck']
        note = (f'start {rec["plan"].get("start", "plan")}; '
                + ('all checks pass on its own paths' if rc['ok'] else f'own paths fail {[f[:2] for f in rc["fails"]][:4]}'))
        rf = rec.get('region_frames') or {}
        if rf.get('median'):
            note += (f'; shooting-region frames per ensemble (median, own run) '
                     f'{[None if v is None else int(v) for v in rf["median"]]}, max/median {rf["spread"]:.1f}x')
        prev = (dict(model=prev_rec['model'], interfaces=prev_rec['interfaces'], label=f'pass {k - 1}') if prev_rec
                else dict(model=None, interfaces=seed_interfaces(cfg), label='infinit (pass 0)'))
        figs = _pass_figure(cfg, pool, k, rec['model'], rec['interfaces'], note, prev, log)
        if _confirm(cfg, k, figs, log) == 'stop':
            state.data['done'] = True
            state.save()
            break
        if stop_test(cfg, state, log):
            state.data['done'] = True
            state.save()
            break
        k += 1
    if state.data.get('done') or (state.data['passes'] and k - 1 >= int(sc.get('max_passes', 5))):
        freeze(cfg, state, pool, log)


def _use_reference(ic, k):
    """[interfaces] start = "reference": passes 1..reference_passes (0 = every pass) start from the carried set."""
    if ic.get('start', 'plan') != 'reference':
        return False
    n = int(ic.get('reference_passes', 0))
    return n == 0 or k <= n


def seed_interfaces(cfg):
    """The interface set of infinit's last iteration (seed lambda), the one its stored paths sampled."""
    with open(os.path.join(cfg['loop_dir'], 'pass_0', 'pass0.json')) as f:
        return [float(v) for v in json.load(f)['iterations'][-1]['interfaces']]


def _reference(cfg, pool, model, k, prev_model, prev_interfaces, paths, mode, log):
    """The just-sampled interface set carried over to the new lambda at the same committor levels (interfaces.py,
    reference start), and its gate on the stored paths. None if no level could be carried over."""
    system, ic = cfg['system_spec'], cfg['interfaces']
    if prev_model is None:                                   # pass 1: infinit's set, seed lambda
        src = seed_interfaces(cfg)
        p0 = [q for q in pool.passes() if pool.meta(q).get('kind') == 'infinit']
        lv = itf.seed_reference_levels(pool, model, src, p0, system['state_cv'], system['lambda_a'],
                                       min_cross=int(ic.get('reference_min_crossings', 20)))
        h, source, n_cross = lv['h'], 'infinit (seed lambda)', lv['n_cross']
    else:
        src = list(prev_interfaces)
        h, source, n_cross = prev_model.h_of_lambda(np.asarray(src[1:-1], float)).tolist(), f'pass {k - 1}', None
    if not len(h):
        common.say(f'reference start: no level of the {source} set could be carried over; natural plan', log=log)
        return None
    lam = itf.reference_set(model, h, [model.lambda_a, model.lambda_b])
    gate = itf.check(paths, lam, ic, mode)
    common.say(f'reference start: the {source} set ({len(src)} interfaces) carried over at q = '
               f'{[float(f"{x:.2g}") for x in h]}: {len(lam)} interfaces, gate on the stored paths '
               + ('passes' if gate['ok'] else f'fails {len(gate["fails"])} checks (thinned next)'), log=log)
    return dict(source=source, source_interfaces=src, h=[float(x) for x in h], n_cross=n_cross, lam=lam,
                gate_ok=bool(gate['ok']), gate_fails=gate['fails'][:20])


def dp_set(model, paths, ic, mode, run_dir, rpaths, log, pool=None):
    """The dp placement ([interfaces] method = "dp"): levels (measured from the run in `run_dir` if levels =
    "measured"; the model's if no set is feasible on them), place_dp, then on the shooting-region lengths (`rpaths`)
    [interfaces] regions = "split" (default: split windows > max_len_ratio x the median), true (evening and balance)
    or false. None if no set with at least two interior interfaces passes the gate."""
    if ic.get('method') == 'dp2':
        return _dp2_set(model, paths, ic, mode, run_dir, rpaths, log, pool)
    lm = itf.level_model(model, run_dir, ic, log=log)
    local = None
    if mode == 'staple' and run_dir and ic.get('ban_measured', True):      # the last run's measured local p
        try:
            from loop import rates
            local = rates.local_probs(run_dir, burn_in=float(ic.get('levels_burn_in', 0.1)))
        except Exception:                                    # noqa: BLE001  (infinit's pass 0: no staple data)
            local = None
    # attempts, each only if the one before found no set with two interior interfaces: the measured levels, the model's
    # levels (a poor run can leave no feasible set on the measured ones: few reaches of B, a level far off), then both
    # again without the p-floor on the pairs (the gap rule stays): a pair at p 0.03 near B is better than the old
    # plan's interfaces on lambda_B (loop_wq2 pass 2: 0.9998 and 1.0 next to B, gap fails)
    tries = [('measured levels', lm, ic)]
    if lm is not model:
        tries.append(('model levels', model, ic))
    # (the end-pair floors p_floor_first / p_floor_last go too: they default to p_floor, but a config may set them)
    tries += [(f'{name} without the p-floor', m, dict(ic, p_floor=0.0, p_floor_first=0.0, p_floor_last=0.0))
              for name, m, _ in list(tries)]
    placed = None
    for i, (name, m, c_) in enumerate(tries):
        if i:
            common.say(f'placement (dp): no feasible set; dp on the {name}', log=log)
        placed = itf.place_dp(m, paths, c_, mode, log=log, local=local if c_ is ic else None)
        if placed is not None and len(placed['interfaces']) >= 4:
            lm = m
            break
    if placed is None or len(placed['interfaces']) < 4:
        common.say('placement (dp): no feasible set with two or more interior interfaces', log=log)
        return None
    reg = ic.get('regions', 'split')
    if reg == 'split':                  # split windows with staples > max_len_ratio x the median (no merges, no
        # balance): equal p is not equal cost where q changes slowly but paths wander (Z below B; REPORT.md 5.2)
        placed = itf.even_regions(lm, paths, placed, dict(ic, long_ratio=float(ic.get('max_len_ratio', 4.0)),
                                                          split_rule='gain', even_merge=False),
                                  mode, log=log, rpaths=rpaths)
    elif reg is True:                   # the full evening step and balance (off by default: uniform path lengths
        placed = itf.even_regions(lm, paths, placed, ic, mode, log=log, rpaths=rpaths)    # are no optimum)
        placed = itf.balance_regions(lm, paths, placed, ic, mode, log=log, rpaths=rpaths)
    if float(ic.get('duration_budget', 0) or 0) > 0:     # split windows whose moves take too long (metastable basins)
        if ic.get('duration_history', 'last') == 'all' and pool is not None:
            dpaths = _exit_history(pool, model, ic, run_dir, rpaths, log)
        else:
            dpaths = list(rpaths if rpaths is not None else paths) + itf.long_moves(
                run_dir, model, state_cv=int(ic.get('state_cv', 0)), min_len=int(ic.get('duration_min_len', 2000)))
        placed = itf.duration_splits(lm, paths, placed, ic, mode, log=log, dpaths=dpaths)
        if not placed['check']['ok']:
            # the repair checks on what duration_splits checked: with the measured-skip waiver, stored paths + long moves
            chk_paths = list(paths)
            if ic.get('duration_gap_waive_min_cross'):
                chk_paths += dpaths.gate_extra if isinstance(dpaths, itf.ExitData) else list(dpaths)
            placed = _repair_set(placed, chk_paths, ic, mode, log)
    if not placed['check']['ok']:
        common.say(f'placement (dp): fails {placed["check"]["fails"]} on the stored paths', log=log)
        return None
    return placed


def _dp2_set(model, paths, ic, mode, run_dir, rpaths, log, pool):
    """[interfaces] method = "dp2" (loop/dp2.py): one dynamic program on the pooled history (every earlier staple pass
    replayed under the new lambda + long moves) with one rule per concern: window balance fw / bw (soft floor
    p_floor, hard minimum p_min), q90 exit time <= duration_budget, skips (soft), empty shooting regions (yield to
    p_min). `paths` only give the state levels of the end pairs. None if no set."""
    from loop import dp2
    lm = itf.level_model(model, run_dir, ic, log=log)
    ed = _exit_history(pool, model, ic, run_dir, rpaths, log)
    out = dp2.place_dp2(lm, paths, ed, ic, mode, log=log)
    if out['interfaces'] is None:
        return None
    lv = out['interfaces']
    f_ = float(ic.get('frame_ps') or 1.0)
    common.say(f'placement (dp2): {len(lv)} interfaces {[round(v, 5) for v in lv]}; window fw '
               f'{[round(x, 2) for x in out["fw"]]}, bw {[round(x, 2) for x in out["bw"]]} (measured: '
               f'{"".join("m" if x else "." for x in out["measured"])}); q90 exit '
               + ('ps' if ic.get('frame_ps') else 'frames') + f' {[round(x * f_, 1) for x in out["T90"]]}; '
               f'below the floor {out["below_floor"]}, below p_min {out["below_min"]}; skips charged at pairs '
               f'{out["skip_charged"]}; empty regions accepted (p_min first) {out["empty_accepted"]}; '
               f'{out["n_grid"]} levels, {out["rounds"]} round(s), {out["t_total"]:.0f}s', log=log)
    keep = {k: out[k] for k in ('interfaces', 'below_floor', 'below_min', 'empty_accepted', 'p', 'fw', 'bw',
                                'measured', 'T90', 'skip_charged', 'rounds', 'n_grid')}
    # the old gate on the stored paths, reported only (dp2 has its own rules)
    keep.update(check=itf.check(paths, lv, dict(ic, hard_checks=[]), mode), removed=[], refilled=[], method='dp2')
    return keep


def _dp2_recheck(run_dir, pdir, raw, intfs, ic, mode, recheck, label, log):
    """The dp2 verification rules on a run's own data (with run_and_check's duration and frame-spacing checks):
    empty shooting regions by the sampler's own definition above max_empty, except [0+] with empty_region_first =
    false and the windows the placement accepted (pdir/placement.json: empty_accepted, p_min first), and the
    measured local p (fw, bw, p0) below the hard minimum p_min (default 0.1). The rest of `interfaces.check`
    (gaps, skips, ...) is reported only."""
    fails = []
    esr = recheck['empty_shooting_regions'] = itf.empty_shooting_regions(raw, intfs, mode)
    acc = []
    pf = os.path.join(pdir, 'placement.json')
    if os.path.isfile(pf):
        acc = manifest.read(pf).get('empty_accepted', []) or []
    lim = float(ic.get('max_empty', ic.get('eps', 0.01)))
    for e, v in esr.items():
        if e == 1 and not ic.get('empty_region_first', True):
            continue
        if e >= 2 and any(abs(intfs[e - 2] - a[0]) < 1e-9 and abs(intfs[e] - a[2]) < 1e-9 for a in acc):
            continue
        if np.isfinite(v['fraction']) and v['fraction'] > lim:
            fails.append(('empty_region', int(e), float(v['fraction'])))
    if mode == 'staple':
        fails += _p_floor(run_dir, dict(ic, p_floor=float(ic.get('p_min', 0.1))), recheck, label, log)
    return fails


def _exit_history(pool, model, ic, run_dir, rpaths, log):
    """The duration rule's data: every earlier staple pass (the loop's pool and [interfaces] duration_history_dirs):
    stored paths under `model` plus the long unfinished moves of their run directories; frames counted equally (the
    ensemble weights hid rare traps: OAH-G5 replay 2026-12-11). A run the pool does not hold (a verification) adds its own
    paths."""
    src = itf.history_sources(pool, ic)
    combo = None
    if not src and ic.get('passage_weights') in ('mc', 'wham'):      # pass 1: no staple pass yet, pass 0's combo weights instead
        c0 = itf.pass0_combo(pool, ic)
        if c0 is not None:
            src, combo = c0
            common.say(f'placement: no earlier staple pass; pass 0 ({len(src)} iterations) with the weights of its last '
                       f'combo file ({len(combo["lv"])} interfaces)', log=log)
    have = {wd for _, _, wd in src if wd}
    extra = list(rpaths) if (rpaths is not None and run_dir and run_dir not in have) else []
    kw = dict(state_cv=int(ic.get('state_cv', 0)), start=ic.get('duration_start', 'frame'),
              stat=ic.get('duration_stat', 'q'), weighted=bool(ic.get('duration_weighted', False)),
              km=bool(ic.get('duration_km', False)))
    ed = itf.build_exit_data(src, model, ic, extra=extra, extra_long_dirs=[run_dir] if run_dir else [], combo=combo, **kw)
    if ic.get('duration_pass0') and src and combo is None:
        # duration data only (ed.dur_ed): pass 0's long, barely censored RETIS paths next to the staple passes' short ones
        # (staple paths end at their own narrow windows, so exits from a wider window are mostly cut: 2026-12-16)
        c0 = itf.pass0_combo(pool, dict(ic, passage_weights='mc', pass0_wham=False))
        if c0 is not None:
            src0, combo0 = c0
            ed.dur_ed = itf.build_exit_data(list(src) + list(src0), model, ic, extra=extra,
                                            extra_long_dirs=[run_dir] if run_dir else [], combo=combo0, **kw)
            common.say(f'placement: durations also from pass 0 ({len(src0)} iterations): {len(ed.dur_ed)} series', log=log)
    common.say(f'placement: duration data of {len(src)} earlier pool entries (pass-0 iterations + staple passes; {len(ed)} series, '
               f'{len(ed.gate_extra)} long moves)', log=log)
    return ed


def _repair_set(placed, paths, ic, mode, log, max_removals=8):
    """A set that fails the final spacing check keeps its interfaces except the offenders: one failing interface at a
    time loses the duration-added interface nearest to it (else the failing interior interface itself), then the check
    is redone. (OAH-G5 pass 5, 2026-12-11: one gap of 0.03 at one of 20 interfaces discarded the whole set; the natural
    plan that replaced it had no duration split and three windows of 16000-31000 frames.)"""
    lv = [float(v) for v in placed['interfaces']]
    added = [float(m_['lam']) for m_ in placed.get('refilled', []) if m_.get('kind') in ('split', 'swept')]
    cfg = dict(ic, max_empty=float(ic.get('duration_max_empty', ic.get('max_empty', ic.get('eps', 0.01)))))
    if ic.get('duration_gap_waive_min_cross'):           # the duration step's measured-skip waiver (duration_splits)
        margin = float(ic.get('place_margin', 1.25))
        cfg.update(gap_waive_min_cross=int(ic['duration_gap_waive_min_cross']),
                   gap_waive_skip=float(ic.get('duration_gap_waive_skip',
                                               float(ic.get('skip_eps', ic.get('eps', 0.01))) / margin)))
    chk = placed['check']
    removed = []
    for _ in range(max_removals):
        if chk['ok'] or len(lv) <= 4:
            break
        kind, where, val = chk['fails'][0]
        if kind in ('empty_region', 'region_frames'):
            near = [where - 2, where - 1, where]                  # window of ensemble e: interfaces e-2 .. e
        elif kind in ('gap', 'gap_b'):
            near = [where, where + 1]
        elif kind in ('single_step_turns', 'bandwidth'):
            near = list(range(1, len(lv) - 1))
        else:
            near = [where]
        near = [i_ for i_ in near if 1 <= i_ <= len(lv) - 2]
        cand = [i_ for i_ in near if any(abs(lv[i_] - a_) < 1e-9 for a_ in added)] or near
        if not cand:
            break
        i_ = min(cand, key=lambda j: abs(j - where))
        removed.append((kind, round(lv[i_], 5)))
        lv = lv[:i_] + lv[i_ + 1:]
        chk = itf.check(paths, lv, cfg, mode)
    if removed:
        common.say(f'placement (dp): final check repaired by removing {removed}; '
                   + ('now passes' if chk['ok'] else f'still fails {chk["fails"]}'), log=log)
    return dict(placed, interfaces=lv, check=chk, repaired=removed)


def _place_dp(cfg, pool, model, view, paths, k, mode, log):
    """dp_set for learning pass k (measured levels from the last run, regions on its own paths); pass 1 also reports
    infinit's set at its levels under the new lambda. None: the natural plan instead."""
    ic, system = cfg['interfaces'], cfg['system_spec']
    if k == 1:
        try:
            src = seed_interfaces(cfg)
            p0 = [q for q in pool.passes() if pool.meta(q).get('kind') == 'infinit']
            lv = itf.seed_reference_levels(pool, model, src, p0, system['state_cv'], system['lambda_a'])
            common.say(f'infinit set (reported, not used): {len(src)} interfaces at q = '
                       f'{[float(f"{x:.2g}") for x in lv["h"]]} under lambda_1', log=log)
        except Exception as e:                               # noqa: BLE001
            common.say(f'infinit set: not reported ({type(e).__name__}: {e})', log=log)
    rp = itf.region_paths(pool, model, state_cv=system['state_cv'], n_passes=int(ic.get('region_passes', 1)))
    placed = dp_set(model, paths, ic, mode, last_run_dir(pool), rp, log, pool=pool)
    if placed is None:
        common.say('placement (dp): natural plan instead', log=log)
    return placed


def _region_report(raw, intfs, state_cv, label, log):
    """Shooting-region length per staple ensemble on the run's own accepted paths (interfaces.region_frames:
    weighted median frames of the runs inside (lambda_{i-1}, lambda_{i+1}) crossing lambda_i), for ensembles 2..n-1,
    and its spread (max / median). The natural plan keeps these about even except where a window straddles a
    ridge; a large spread points at a window the sampler crosses badly."""
    try:
        rf = itf.region_frames(own_paths(raw, state_cv), intfs)
        med = [None if not np.isfinite(v[0]) else float(v[0]) for _, v in sorted(rf.items())]
        vals = [v for v in med if v]
        spread = float(max(vals) / np.median(vals)) if vals else float('nan')
        common.say(f'{label}: shooting-region frames per ensemble 2..{len(intfs) - 1} (median, own paths) '
                   f'{[None if v is None else int(v) for v in med]}; max / median {spread:.1f}x', log=log)
        return dict(median=med, n=[int(v[1]) for _, v in sorted(rf.items())], spread=spread)
    except Exception as e:                                   # noqa: BLE001
        common.say(f'WARNING: {label} shooting-region frames failed: {type(e).__name__}: {e}', log=log)
        return None


def one_pass(cfg, pool, k, prev_model, prev_params, mode, log, cvs=None, prev_interfaces=None):
    t_pass = time.time()
    pdir = os.path.join(cfg['loop_dir'], f'pass_{k}')
    os.makedirs(pdir, exist_ok=True)
    system, run, ic = cfg['system_spec'], cfg['run'], cfg['interfaces']
    common.say(f'== pass {k}', log=log)
    common.WARN_MARK = len(common.WARNINGS)
    # A pass interrupted during its run resumes it with the same lambda and interfaces (fit.json, written before the
    # run): GPU fits are not bit-reproducible, so a refit would place slightly different interfaces and the
    # partial run could not be continued.
    fit_file = os.path.join(pdir, 'fit.json')
    if os.path.isfile(fit_file):
        f = manifest.read(fit_file)
        model_path, tinfo, sinfo, diag, plan, placed, scr, specs, fit_seconds, gpu_wait = (
            f['model'], f['teacher'], f['student'], f['diagnostics'], f['plan'], f['placed'], f['screen'], f['specs'],
            f['fit_seconds'], f['gpu_wait_seconds'])
        model = LambdaModel(model_path)
        intfs = placed['interfaces']
        common.say(f'pass {k}: fits, lambda and interfaces from {fit_file} (resuming)', log=log)
    else:
        # A pass interrupted after its fits but before fit.json (diagnostics, placement) resumes from the fitted
        # lambda (models.json, written right after the export), so a placement setting can be changed without
        # refitting. Only if the model file is unchanged (md5) and the pool has no newer data than at the fit; the
        # pool's labels are this pass's teacher labels (the next teacher overwrites them only in pass k + 1).
        models_file = os.path.join(pdir, 'models.json')
        fm = manifest.read(models_file) if os.path.isfile(models_file) else None
        if fm is not None and not (os.path.isfile(fm['model']) and manifest.md5(fm['model']) == fm['model_md5']
                                   and fm['pool_last'] == pool.passes()[-1]):
            common.say(f'pass {k}: {models_file} does not match the model file or the pool: refitting', log=log)
            fm = None
        if fm is not None:
            model_path, tinfo, sinfo, scr, specs = fm['model'], fm['teacher'], fm['student'], fm['screen'], fm['specs']
            fit_seconds, gpu_wait = fm['fit_seconds'], fm['gpu_wait_seconds']
            view = _view(pool, cfg, need_labels=True)
            common.say(f'pass {k}: teacher and student from {models_file} (resuming after the fits)', log=log)
        else:
            # 1. teacher (all CVs by default), 1b. CV screening (the student's inputs), 2. student and export: all on
            # the GPU
            # A pass interrupted after its teacher (teacher.json, written right after the fit) resumes from the
            # teacher's labels: the pool labels are restored from pass_k/teacher_q.npz and only the student runs.
            # Only if the pool has no newer data than at the teacher fit and the snapshot is unchanged (md5).
            teacher_file = os.path.join(pdir, 'teacher.json')
            snap = os.path.join(pdir, 'teacher_q.npz')
            ft = manifest.read(teacher_file) if os.path.isfile(teacher_file) else None
            if ft is not None and not (os.path.isfile(snap) and manifest.md5(snap) == ft['labels_md5']
                                       and ft['pool_last'] == pool.passes()[-1]):
                common.say(f'pass {k}: {teacher_file} does not match the label snapshot or the pool: refitting '
                           f'the teacher', log=log)
                ft = None
            tcfg_figs = dict(cfg['teacher'], name=cfg['name'])
            with gpu.exclusive(log=log, what=f'fits of pass {k}') as gpu_wait:
                t0 = time.time()
                if ft is not None:
                    tinfo = ft['teacher']
                    with np.load(snap) as z:
                        for name in z.files:                            # 'pass_<j>': the q of every frame of store j
                            pool.set_labels(int(name[5:]), z[name])
                    t0 -= float(tinfo.get('seconds', 0.0))              # fit_seconds includes the stored teacher time
                    common.say(f'pass {k}: teacher labels from {snap} (resuming after the teacher)', log=log)
                else:
                    tinfo = teach(cfg, pool, k, prev_model, log, cvs=cvs)
                    common.say(f'teacher: {tinfo}', log=log)
                    manifest.write(teacher_file, teacher=tinfo, pool_last=pool.passes()[-1],
                                   labels_md5=manifest.md5(snap))
                view = _view(pool, cfg, need_labels=True)
                common.mem('after teacher, view rebuilt', log=log, trim=True)
                specs = list(cvs) if cvs is not None else list(view.cv_names)
                scr = None
                if screen.enabled(cfg, view):
                    # candidates: [screen] cvs if set (WQ: the positions, not the state CV s), otherwise every CV of
                    # the system; either way the full list each pass, so a CV dropped earlier can come back
                    base = list(cfg.get('screen', {}).get('cvs') or view.cv_names)
                    scr = screen.run(view, cfg, base, seed=int(cfg.get('seed', 0)) + k, log=log)
                    specs = scr['kept']
                model_path, params, sinfo, view = learn(cfg, pool, k, prev_params, log, specs=specs, view=view,
                                                        front_s=tinfo.get('provisional_b'))
                common.mem('after student and export', log=log, trim=True)
                if cfg['run'].get('pass_figures', True):          # the student through the teacher's diagnostics
                    teacher.student_figures(view, model_path, pdir, tcfg_figs, int(cfg.get('seed', 0)) + k,
                                            tinfo.get('provisional_b'), log)
            common.mem('after the fits and figures', log=log, trim=True)
            fit_seconds = time.time() - t0
            manifest.write(models_file, model=model_path, model_md5=manifest.md5(model_path),
                           pool_last=pool.passes()[-1], teacher=tinfo,
                           student={key: v for key, v in sinfo.items() if key != 'checkpoints'}, screen=scr,
                           specs=specs, fit_seconds=fit_seconds, gpu_wait_seconds=gpu_wait)
        model = LambdaModel(model_path)
        # 3. diagnostics: prospective (old model on the newest data, before this refit used them) and stability
        newest = pool.passes()[-1]
        diag = dict(new=dict(zq=diagnostics.zq_profile(model, view, view.pass_of_frame == newest),
                             ood=diagnostics.ood_by_ensemble(model, view, view.pass_of_frame == newest)))
        levels = np.exp(np.linspace(np.log(1e-3), np.log(0.95), 10))
        if prev_model is not None:
            diag['prospective'] = dict(zq=diagnostics.zq_profile(prev_model, view, view.pass_of_frame == newest),
                                       ood=diagnostics.ood_by_ensemble(prev_model, view, view.pass_of_frame == newest))
            ref_cv, ref_w = diagnostics.reference_set(view)
            diag['stability'] = diagnostics.stability(model, prev_model, ref_cv, ref_w, levels)
        ex = diagnostics.exact_metrics(model, view, levels)
        if ex is not None:
            diag['exact'] = ex
        common.say(f'diagnostics: SD(Z_q) new {diag["new"]["zq"]["sdzqs"]:.3f}'
                   + (f', previous model on the newest data {diag["prospective"]["zq"]["sdzqs"]:.3f}' if prev_model else '')
                   + (f'; exact: spread {ex["spread_mean"]:.4f}, logit RMSE {ex["logit_rmse"]:.3f}' if ex else ''), log=log)
        common.mem('after diagnostics', log=log, trim=True)
        # 4. interfaces: plan + gate on all stored paths under the new lambda
        plan = itf.plan_natural(model, view, dict(ic, no_growth=True) if ic.get('method', 'plan') in ('dp', 'dp2') else ic, log=log)
        paths = itf.path_arrays(pool, model, state_cv=system['state_cv'], lineage='include')
        common.mem('after path_arrays', log=log, trim=True)
        plan['start'] = 'plan'
        start_lam = plan['lam']
        dp = None
        if ic.get('method', 'plan') in ('dp', 'dp2'):
            dp = _place_dp(cfg, pool, model, view, paths, k, mode, log)
            if dp is not None:
                plan['start'] = 'dp'
                plan['dp'] = {key: v for key, v in dp.items() if key not in ('check', 'interfaces')}
        if dp is None and _use_reference(ic, k):
            ref = _reference(cfg, pool, model, k, prev_model, prev_interfaces, paths, mode, log)
            plan['reference'] = ref
            if ref is not None:
                start_lam, plan['start'] = ref['lam'], 'reference'
        placed = dp if dp is not None else itf.place(model, paths, start_lam, ic, mode, log=log)
        if plan['start'] == 'reference':
            # the natural plan, thinned and refilled the same way, as the alternative: the reference result is kept
            # unless it fails the gate, or leaves a gap over max_ratio that the plan's result closes better
            alt = itf.place(model, paths, plan['lam'], ic, mode, log=log)
            R = float(ic.get('max_ratio', 10.0))
            r_ref, pair_ref = itf.worst_ratio(model, paths, placed['interfaces'])
            r_plan, _ = itf.worst_ratio(model, paths, alt['interfaces'])
            plan['reference'].update(placed=placed['interfaces'], worst_ratio=r_ref, plan_placed=alt['interfaces'],
                                     plan_worst_ratio=r_plan)
            use_plan = (not placed['check']['ok'] and alt['check']['ok']) or (r_ref > R and r_plan < r_ref)
            common.say(f'reference start: reference -> {len(placed["interfaces"])} interfaces, worst neighbour ratio '
                       f'{r_ref:.1f} (between {pair_ref[0]:.4f} and {pair_ref[1]:.4f}); natural plan -> '
                       f'{len(alt["interfaces"])} interfaces, worst ratio {r_plan:.1f}; using the '
                       + ('natural plan' if use_plan else 'reference'), log=log)
            if use_plan:
                placed, plan['start'] = alt, 'plan (reference left a gap)'
        intfs = placed['interfaces']
        if not placed['check']['ok']:
            common.say(f'WARNING: the placed set still fails {placed["check"]["fails"]} on the stored paths', log=log)
        manifest.write(fit_file, model=model_path, teacher=tinfo,
                       student={key: v for key, v in sinfo.items() if key != 'checkpoints'}, diagnostics=diag,
                       plan=plan, placed=dict(interfaces=intfs, removed=placed['removed'],
                                              refilled=placed.get('refilled', []), check=_slim(placed['check'])),
                       screen=scr, specs=specs, fit_seconds=fit_seconds, gpu_wait_seconds=gpu_wait)
    # 5-6. seeds, the run, ingest, re-check on the pass's own paths
    # [run] cycles_per_ensemble: the pass runs that many cycles per ensemble of its set (overrides cycles_per_pass)
    n_cycles = (int(run['cycles_per_ensemble']) * len(intfs) if run.get('cycles_per_ensemble')
                else int(run.get('cycles_per_pass', 1000)))
    # [run] cycles_factor (default 1) from pass cycles_factor_from_pass on: later passes run more cycles (2026-12-16:
    # 2 from pass 3, the fits and the placement of the learning passes need more crossings than the first passes)
    if run.get('cycles_factor') and k >= int(run.get('cycles_factor_from_pass', 1)):
        n_cycles = int(round(n_cycles * float(run['cycles_factor'])))
    if placed.get('method') == 'dp2':                     # the windows its re-check exempts (_dp2_recheck)
        manifest.write(os.path.join(pdir, 'placement.json'), interfaces=intfs,
                       empty_accepted=placed.get('empty_accepted', []), below_min=placed.get('below_min', []))
    cost, raw, recheck = run_and_check(cfg, pool, pdir, model, model_path, intfs, mode,
                                       n_cycles, int(cfg.get('seed', 0)) + k,
                                       f'pass {k}', 'pass', log)
    lengths = _path_lengths(raw, len(intfs))
    region = _region_report(raw, intfs, system['state_cv'], f'pass {k}', log)
    rec = dict(k=k, model=model_path, model_md5=manifest.md5(model_path), interfaces=intfs,
               interfaces_md5=manifest.md5_of(intfs), plan=plan, removed=placed['removed'], refilled=placed.get('refilled', []),
               placement_check=_slim(placed['check']), recheck=_slim(recheck), teacher=tinfo,
               student={key: v for key, v in sinfo.items() if key != 'checkpoints'}, diagnostics=diag,
               screen=scr, cvs_kept=specs,
               cost=dict(cost, fit_seconds=fit_seconds, gpu_wait_seconds=gpu_wait, pass_seconds=time.time() - t_pass),
               lengths=lengths, region_frames=region,
               pool_pass=pool.passes()[-1], data_md5=manifest.md5(pool.path(pool.passes()[-1])), seed=int(cfg.get('seed', 0)) + k)
    manifest.write(os.path.join(pdir, 'manifest.json'), config={key: v for key, v in cfg.items() if key != 'system_spec'},
                   system=cfg['system_spec'], **rec)
    return rec


def _extend_until_sampled(cfg, run_dir, target_file, mode, log):
    """The pass_stop = "paths" rule on a finished block: resume the run by check_every cycles until every ensemble
    holds min_paths_per_ensemble accepted paths (after the burn-in, unweighted: the weights only set the
    distribution of the same data) and the run min_paths_total accepted paths (all rows). Hard stops: the total
    reaches hard_paths_per_ensemble x n_ens (a stuck ensemble does not recover with more cycles: loop_zu_xy_b_s2_x12
    pass 9, ensemble 7 had 11, 13, 15 paths at 1000, 1250, 1500 cycles), or max_cycles.
    The target is written before each extension, so an interrupted pass resumes to it."""
    run = cfg['run']
    need_total = int(run.get('min_paths_total', 0))
    need_ens = int(run.get('min_paths_per_ensemble', 0))
    hard_per_ens = run.get('hard_paths_per_ensemble')
    warn = int(run.get('warn_paths_per_ensemble', 0))
    step = int(run.get('check_every', 250))
    cap = int(run.get('max_cycles', 4000))
    burn = float(cfg['pool'].get('burn_in', 0.0))
    weighting = cfg['pool'].get('weighting') if mode == 'staple' else None
    ext_wall = 0.0
    while True:
        done = be.cost(run_dir)['cycles']
        c = be.ensemble_counts(run_dir, burn_in=burn, weighting=weighting)
        worst = int(np.argmin(c['count']))
        hard = int(hard_per_ens) * len(c['count']) if hard_per_ens else None
        ok = c['total'] >= need_total and c['count'][worst] >= need_ens
        common.say(f'pass stop: cycle {done}, {c["total"]} accepted paths (min {need_total}'
                   + (f', hard stop {hard}' if hard else '') + f'); per ensemble after the burn-in {c["count"]} '
                   f'(fewest: ensemble {worst}, {c["count"][worst]} of {need_ens})', log=log)
        hit_hard = hard is not None and c['total'] >= hard
        if ok or hit_hard or done >= cap:
            if not ok:
                common.say(f'WARNING: {"hard path stop " + str(hard) if hit_hard else "max_cycles " + str(cap)} reached '
                           f'with {c["total"]} accepted paths, ensemble {worst} at {c["count"][worst]} of {need_ens}', log=log)
            low = [e for e, v in enumerate(c['count']) if v < warn]
            if low:
                common.say(f'WARNING: fewer than {warn} accepted paths in ensembles {low} '
                           f'({[c["count"][e] for e in low]})', log=log)
            return dict(rule='paths', min_paths_total=need_total, min_paths_per_ensemble=need_ens, hard_paths=hard,
                        stopped_by='target' if ok else ('hard_paths' if hit_hard else 'max_cycles'), cycles=done, total=c['total'], kept=c['kept'],
                        count=c['count'], reached=bool(ok), worst_ensemble=worst, low_paths=low,
                        extension_wall_seconds=ext_wall)
        target = min(done + step, cap)
        manifest.write(target_file, cycles=target)
        ext_wall += float(be.resume(run_dir, target).get('wall_seconds') or 0.0)


def _slim(res):
    return {key: v for key, v in res.items() if key not in ('rows',)} | dict(rows=[{a: b for a, b in r.items()} for r in res['rows']])


def _path_lengths(raw, n_ens):
    """Median and 90th percentile of the accepted path lengths per ensemble (weighted by occupancy > 0)."""
    out = {}
    L = np.array([len(o) for o in raw['ops']])
    W = np.asarray(raw['W'])
    for e in range(n_ens):
        sel = W[:, e] > 0 if len(W) else np.zeros(0, bool)
        if sel.any():
            out[e] = dict(median=float(np.median(L[sel])), p90=float(np.percentile(L[sel], 90)), n=int(sel.sum()))
    return out


def stop_test(cfg, state, log):
    """All of: stability spread below threshold at every resolved level; prospective SD(Z_q) within tolerance of
    the refit; the re-check passing on the last pass's own paths with no unverified interface (and, for the plan
    method, interfaces unchanged within interface_tol); OOD fraction below threshold and not rising."""
    sc = cfg['stop']
    if len(state.data['passes']) < 2:
        return False
    cur, prev = state.data['passes'][-1], state.data['passes'][-2]
    d = cur['diagnostics']
    rows = []                                   # (criterion, met, detail, what it means when not met)
    st = d.get('stability')
    if st:
        nmin = int(sc.get('stability_min_n', 100))      # a slab with fewer frames than this (either model) is too noisy
        pairs = list(zip(st['new_on_old'], st.get('n_old', [nmin] * len(st['levels'])))) + \
            list(zip(st['old_on_new'], st.get('n_new', [nmin] * len(st['levels']))))
        vals = [v for v, n in pairs if v is not None and np.isfinite(v) and n >= nmin]
        skipped = sum(1 for v, n in pairs if v is not None and np.isfinite(v) and n < nmin)
        thr = float(sc.get('stability', 3 * st['floor']))
        worst = max(vals) if vals else float('nan')
        rows.append(('stability', bool(vals) and worst <= thr, f'largest spread of lambda between this pass\'s model and the '
                     f'previous one, each on the other\'s data: {worst:.4f} (limit {thr:.4f}); {skipped} thin slab(s) '
                     f'(< {nmin} frames) ignored',
                     'the order parameter still changes noticeably from pass to pass.'))
    pz, nz = d.get('prospective', {}).get('zq', {}).get('sdzqs'), d['new']['zq']['sdzqs']
    tol = float(sc.get('zq_tolerance', 0.2))
    rows.append(('prospective SD(Z_q)', pz is not None and pz <= (1 + tol) * nz,
                 f'previous model on the newest data {pz if pz is None else round(float(pz), 3)} vs the refit {nz:.3f} '
                 f'(allowed {1 + tol:.2f} x)',
                 'the old model predicts the new data clearly worse than the refit: the model is still improving with data.'))
    # the set itself: unchanged within interface_tol for the plan method; the dp places afresh each pass, so the
    # measured local p of the re-check (p_floor) stands in for it there
    a, b = np.asarray(cur['interfaces']), np.asarray(prev['interfaces'])
    if cfg['interfaces'].get('method', 'plan') not in ('dp', 'dp2'):
        rows.append(('interfaces unchanged', not (len(a) != len(b) or np.max(np.abs(a - b)) > float(sc.get('interface_tol', 0.02)) * (a[-1] - a[0])),
                     f'{len(a)} interfaces now, {len(b)} before', 'the interface set is still moving.'))
    rc = cur['recheck']
    fails = rc.get('fails') or []
    rows.append(('spacing checks on the pass\'s own paths', bool(rc['ok']) and not rc['unverified'],
                 ('passed' if rc['ok'] and not rc['unverified'] else
                  f'{len(fails)} failure(s): ' + ', '.join(f'{f[0]} @{int(f[1])}' for f in fails[:6])
                  + (f'; unverified interfaces {rc["unverified"]}' if rc['unverified'] else '')),
                 'the interface set did not hold up on its own data (see the CHECK SUMMARY above for each failure).'))
    ood, ood_prev = d['new']['ood'].get('all', 0), prev['diagnostics']['new']['ood'].get('all', 0)
    lim = float(sc.get('ood', 0.01))
    rows.append(('out-of-distribution fraction', ood <= lim,
                 f'{ood:.4f} of the newest pass\'s frames are outside the new model\'s training region (limit {lim:g}, previous '
                 f'pass {ood_prev:.4f}; a rise below the limit is not counted)',
                 'the sampling keeps reaching new regions: the model has not seen what it is now asked about.'))
    warns = common.WARNINGS[common.WARN_MARK:]
    if warns:
        common.say(f'warnings of this pass ({len(warns)}):', log=log)
        for line in explain.warning_report(warns):
            common.say(line, log=log)
    for line in explain.stop_report(rows, len(state.data['passes']), sc.get('max_passes'), state.data.get('md_steps'),
                                    sc.get('max_md_steps')):
        common.say(line, log=log)
    return all(r[1] for r in rows)


def last_run_dir(pool):
    """The run directory of the newest pool pass (the last learning pass or verification run), or None."""
    try:
        return pool.meta(pool.passes()[-1]).get('workdir')
    except Exception:                                        # noqa: BLE001
        return None


def _freeze_place(model, paths, intfs, ic, mode, log, rpaths=None, run_dir=None, pool=None):
    """Placement of a freeze / verification round: dp_set afresh on the given paths with method = "dp" (the thinning
    of `intfs` if it finds no set), otherwise thinning and refill of `intfs` (interfaces.place)."""
    if ic.get('method', 'plan') in ('dp', 'dp2'):
        placed = dp_set(model, paths, ic, mode, run_dir, rpaths, log, pool=pool)
        if placed is not None:
            return placed
        common.say('placement (dp): thinning the given set instead', log=log)
    return itf.place(model, paths, intfs, ic, mode, log=log)


def freeze(cfg, state, pool, log, name='production', start=None, start_paths=None):
    """The production configuration: the last lambda, interfaces and seed paths, as an infretis run directory that
    is not started (`run.py loop <config> --production` runs it).

    The hand-off is gated (constraint 9): the frozen interfaces must be exactly those of a run with the frozen
    lambda whose re-check on its own paths passed. If the last pass passes, its interfaces are used. Otherwise, with
    lambda frozen, up to `production.verify_rounds` short verification runs (`production.verify_cycles` cycles):
    re-place (thin) the interfaces on all stored paths, run, re-check on the run's own paths. Thinning only removes
    interfaces, so the rounds settle. If none passes, nothing is written except freeze.json.

    `name` / `start`: a second production from an earlier frozen set (`start` = its interfaces), e.g. after a change
    to placement (refill): at least one verification round is then forced (place, run, re-check), and everything is
    written under the name (<name>/, <name>_verify_<r>/, <name>_seeds/, <name>_freeze.json).

    Thinning in the verification rounds uses the paths of the run that failed (`own_paths`), not the pool: the
    failing run's statistics are what the gate will see again, and on the pool (thousands of paths from other
    interface sets) a marginal failure is diluted and the set never changes (Z: three rounds kept all 13 interfaces
    while the same ensemble failed in the runs). The first round uses the pool, or `start_paths` when given (the
    own paths of an earlier failed verification run, with `start` its interface set)."""
    last = state.data['passes'][-1]
    out = os.path.join(cfg['loop_dir'], name)
    pre = '' if name == 'production' else f'{name}_'
    if os.path.isdir(out):
        common.say(f'freeze: {out} exists, left as is', log=log)
        return out
    pc = cfg.get('production', {})
    system, ic = cfg['system_spec'], cfg['interfaces']
    run = dict(cfg['run'], **pc.get('run', {}))                              # production sampler settings
    mode = run.get('mode', 'staple')
    model = LambdaModel(last['model'])
    intfs, rc, source = last['interfaces'], last['recheck'], f'pass {last["k"]}'
    if start is not None:                                        # re-place from a given set: force a verification
        intfs, rc, source = list(start), dict(ok=False, fails=['re-placement forced']), 'start set'
    rounds = []
    own = start_paths
    last_vrun = None
    for r in range(int(pc.get('verify_rounds', 3))):
        if rc['ok']:
            break
        if own is not None:
            paths = own                                          # thin on the failed run's own paths
        else:
            paths = itf.path_arrays(pool, model, state_cv=system['state_cv'], lineage='include')
        # region lengths on the last run's own paths: the failed verification run's, else the newest pool pass
        rpaths = own if own is not None else itf.region_paths(pool, model, state_cv=system['state_cv'],
                                                              n_passes=int(ic.get('region_passes', 1)))
        # measured levels: from the failed verification run, else [interfaces] levels_run (a run directory under the
        # loop directory, e.g. a finished production with the same lambda), else the newest pool pass's run
        lrun = last_vrun if own is not None and last_vrun else (
            os.path.join(cfg['loop_dir'], ic['levels_run']) if ic.get('levels_run') else last_run_dir(pool))
        # [interfaces] length_budget_verify: the length budget of verification rounds 2.. (round 1 re-places the
        # set the finished verify_1 ran, so it keeps length_budget)
        icr = dict(ic, length_budget=ic['length_budget_verify']) if r > 0 and 'length_budget_verify' in ic else ic
        # [production] verify_prefix: a new series of verification directories (dp2 after the dp's verify_1-3)
        vdir = os.path.join(cfg['loop_dir'], f'{pc.get("verify_prefix", pre)}verify_{r + 1}')
        vpl = os.path.join(vdir, 'placement.json')
        if os.path.isfile(vpl) and os.path.isfile(os.path.join(vdir, 'run', 'restart.toml')):
            # a round that already ran (loop restarted): keep its set; a re-placement would differ (the pool now
            # holds that run, the placement code may have changed) and the run could not be resumed or re-checked
            placed = dict(manifest.read(vpl), removed=[], refilled=[], method=ic.get('method'))
            common.say(f'freeze: round {r + 1} resumes {vdir} with its own set ({len(placed["interfaces"])} '
                       f'interfaces)', log=log)
        else:
            placed = _freeze_place(model, paths, intfs, icr, mode, log, rpaths=rpaths, run_dir=lrun, pool=pool)
        intfs = placed['interfaces']
        os.makedirs(vdir, exist_ok=True)
        if placed.get('method') == 'dp2':
            manifest.write(os.path.join(vdir, 'placement.json'), interfaces=intfs,
                           empty_accepted=placed.get('empty_accepted', []), below_min=placed.get('below_min', []))
        cost, raw, rc = run_and_check(cfg, pool, vdir, model, last['model'], intfs, mode,
                                      int(pc.get('verify_cycles', 500)), int(cfg.get('seed', 0)) + 500 + r,
                                      f'verification {r + 1}', 'verify', log)
        state.data['md_steps'] += cost['md_steps']
        own = own_paths(raw, system['state_cv'])
        last_vrun = os.path.join(vdir, 'run')
        rounds.append(dict(round=r + 1, interfaces=intfs, removed=placed['removed'], refilled=placed.get('refilled', []), ok=rc['ok'], fails=rc['fails'],
                           unmeasured_windows=rc.get('unmeasured_windows', []), md_steps=cost['md_steps']))
        source = f'verification {r + 1}'
        state.save()
    manifest.write(os.path.join(cfg['loop_dir'], f'{pre}freeze.json'), pass_index=last['k'], model=last['model'],
                   interfaces=intfs, ok=rc['ok'], fails=rc.get('fails', []), source=source, verification=rounds,
                   unmeasured_windows=rc.get('unmeasured_windows', []))
    if not rc['ok']:
        common.say(f'freeze REFUSED: {source} fails {rc["fails"]} on its own paths', log=log)
        return None
    seeds_dir = os.path.join(cfg['loop_dir'], f'{name}_seeds')
    dirs, tainted, report = seed_mod.build_seeds(pool, model, intfs, mode, seeds_dir)
    be.write_run(out, system, run, intfs, be.learned_order_table(system, last['model']),
                 int(pc.get('cycles', 10000)), mode, dirs, tainted_inodes=tainted,
                 shooting=run.get('shooting', 'sh'), seed=int(cfg.get('seed', 0)) + 1000, note='production')
    manifest.write(os.path.join(out, 'manifest.json'), model=last['model'], model_md5=last['model_md5'],
                   interfaces=intfs, verified_by=source, recheck=_slim(rc), verification=rounds, seeds=report,
                   passes=len(state.data['passes']), initialization_md_steps=state.data['md_steps'])
    common.say(f'freeze: production run prepared in {out} (not started); {len(intfs)} interfaces, verified by '
               f'{source} on its own paths' + (f'; {len(rc.get("unmeasured_windows", []))} window direction(s) were not '
               f'checked (too few paths): {rc.get("unmeasured_windows")}' if rc.get('unmeasured_windows') else ''), log=log)
    return out


def own_paths(raw, state_cv):
    """[(lam, s, w)] of a run's own accepted paths (the arrays `interfaces.check` takes)."""
    return [(o[:, 0], o[:, 1 + state_cv], float(W.max())) for o, W in zip(raw['ops'], raw['W']) if W.max() > 0]


def _duration_check(run_dir, model, own, intfs, ic, mode, state_cv, recheck, label, log):
    """Move durations on the run itself: per window the duration_q (0.9) quantile of the frames lambda takes to leave
    it (`interfaces.window_exit`) on the run's own paths plus its long unfinished moves (`interfaces.long_moves`; the
    moves the run never accepted, which the spacing checks cannot see: OAH-G5 verify_1 / v2_verify_1, 2026-12-10,
    passed them with moves of 20000-70000 frames). Fails ('duration', e, frames) above duration_check_factor (default
    2) x [interfaces] duration_budget, the margin over the placement's target so that a window placed just under the
    budget does not fail on its own run's noise. Off (nothing measured) without a duration_budget."""
    budget = float(ic.get('duration_budget', 0) or 0)
    if budget <= 0:
        return []
    lim = budget * float(ic.get('duration_check_factor', 2.0))
    qd = float(ic.get('duration_q', 0.9))
    try:
        lm = itf.long_moves(run_dir, model, state_cv=state_cv, min_len=int(ic.get('duration_min_len', 2000)))
    except Exception as e:                                   # noqa: BLE001
        common.say(f'{label} move durations: long moves not read ({type(e).__name__}: {e})', log=log)
        lm = []
    lam_all = itf._exit_series(list(own) + lm)
    km = bool(ic.get('duration_km', False))        # as the placement: exits cut by a series end are censored
    ex = {e: itf.window_exit(lam_all, L, R, qd, km=km) for e, L, M, R in itf.ensembles_of(intfs, mode) if e >= 2}
    recheck['exit_frames'] = {int(e): v[0] for e, v in ex.items()}
    recheck['exit_censored'] = {int(e): v[3] for e, v in ex.items()}
    fps = ic.get('frame_ps')
    f_ = fps or 1.0
    unit = 'ps' if fps else 'frames'
    common.say(f'{label} move durations: q{int(100 * qd)} exit {unit} per window (ensembles 2..'
               f'{", Kaplan-Meier" if km else ", plain quantile of the cut times"}) '
               f'{[None if not np.isfinite(v[0]) else int(v[0] * f_) for v in ex.values()]} ({len(lm)} long unfinished '
               f'moves); limit {lim * f_:.0f} {unit}; censored share of the starts per window '
               f'{[round(float(v[3]), 2) for v in ex.values()]}', log=log)
    return [('duration', int(e), float(v[0])) for e, v in ex.items() if np.isfinite(v[0]) and v[0] > lim]


def _frame_spacing(run_dir, ic, recheck, label, log, max_files=400):
    """The time between the first two frames of the run's trajectory files (load/*/accepted and worker*/; GROMACS .trr
    headers) against [interfaces] frame_ps. Fails ('frame_spacing', n_bad, dt) on any mismatch: on 2026-12-11 a second
    infretis engine set up on the same gromacs_input folder (shoot_band.py, subcycles 500) rewrote its infretis.mdp, and
    the loop's running pass 3 wrote 1 ps frames instead of 0.1 ps from then on (every frame-based check mixed both).
    Nothing is checked without frame_ps or .trr files."""
    fps = ic.get('frame_ps')
    if not fps:
        return []
    import glob
    try:
        from infretis.classes.engines.gromacs import read_trr_header, skip_trr_data
    except Exception:                                        # noqa: BLE001
        return []
    files = sorted(glob.glob(os.path.join(run_dir, 'load', '*', 'accepted', '*.trr'))
                   + glob.glob(os.path.join(run_dir, 'worker*', '*.trr')), key=os.path.getmtime)
    if len(files) > max_files:
        files = [files[i] for i in np.linspace(0, len(files) - 1, max_files).astype(int)]
    seen, bad = {}, []
    for f in files:
        try:
            with open(f, 'rb') as fh:
                h0, _ = read_trr_header(fh)
                skip_trr_data(fh, h0)
                h1, _ = read_trr_header(fh)
            dt = round(float(h1['time']) - float(h0['time']), 6)
        except Exception:                                    # noqa: BLE001  (one frame, or cut by a kill)
            continue
        seen[dt] = seen.get(dt, 0) + 1
        if abs(dt - fps) > 1e-6 * max(1.0, fps):
            bad.append((os.path.relpath(f, run_dir), dt))
    recheck['frame_spacing'] = {str(k): v for k, v in seen.items()}
    common.say(f'{label} frame spacing (ps, first two frames of {sum(seen.values())} trajectory files): {seen}; '
               f'expected {fps}' + (f'; MISMATCH in {len(bad)} files, e.g. {bad[:3]}' if bad else ''), log=log)
    return [('frame_spacing', len(bad), bad[0][1])] if bad else []


def _p_floor(run_dir, ic, recheck, label, log):
    """Measured local crossing probabilities of the run (rates.local_probs: the [0+] pair and, per window, forward
    L -> R and backward R -> L), stored in `recheck`. Returns the failures: any of them below [interfaces] p_floor
    (default 0.05; 0 = report only) where at least p_floor_min_paths (20) paths measure it. Such a window is
    estimated from few paths and dominates the error of P_cross (loop_z_dp_v pass 8: last pair 0.48 -> B)."""
    from loop import rates
    try:
        lp = recheck['local_p'] = rates.local_probs(run_dir, burn_in=float(ic.get('levels_burn_in', 0.1)))
    except Exception as e:                                   # noqa: BLE001
        common.say(f'{label} local p: not measured ({type(e).__name__}: {e})', log=log)
        return []
    floor, min_n = float(ic.get('p_floor', 0.05)), int(ic.get('p_floor_min_paths', 20))
    vals = [('p0_low', 0, lp['p0'], lp['n0'])]
    vals += [('p_fw_low', m, v, n) for m, (v, n) in enumerate(zip(lp['fw'], lp['n_fw']), start=1)]
    vals += [('p_bw_low', m, v, n) for m, (v, n) in enumerate(zip(lp['bw'], lp['n_bw']), start=1)]
    common.say(f'{label} local p (measured): [0+] {lp["p0"]:.3g} ({lp["n0"]} paths); window m forward/backward: '
               + ', '.join(f'{m}: {f:.3g}/{b:.3g}' for m, (f, b) in enumerate(zip(lp['fw'], lp['bw']), start=1))
               + f' [floor {floor:g}]', log=log)
    # windows measured by fewer than min_n paths are NOT checked (their p is too uncertain to fail on); they are
    # listed here and in the freeze record so that a pass is not read as "every window verified" (OAH-G5 s1 verify_3:
    # seven window directions in lambda 1.71-1.97, where rounds 1 and 2 had failed, rested on 5-18 paths)
    recheck['unmeasured_windows'] = [(name.replace('p_', '').replace('_low', ''), int(m), int(n))
                                     for name, m, v, n in vals if floor > 0 and n < min_n]
    if recheck['unmeasured_windows']:
        common.say(f'{label} NOT CHECKED (fewer than {min_n} paths measure them): ' + ', '.join(
            (k if k == 'p0' else f'{k}{m}') + f' ({n} paths)' for k, m, n in recheck['unmeasured_windows']), log=log)
    low = [(name, m, v) for name, m, v, n in vals if floor > 0 and n >= min_n and not v >= floor]
    # [interfaces] p_check = "upper": a window fails only when it is confidently below the floor, i.e. the upper
    # bootstrap bound (p_check_q, default 0.95; rates.local_probs_upper) is below it. The point values rest on effective
    # sample sizes of 2-60 paths per window (OAH-G5 run 3, passes 4-5: every failure a window placed at 0.12-0.16
    # that measured 0.04-0.10)
    if low and ic.get('p_check') == 'upper':
        try:
            ub = recheck['local_p_upper'] = rates.local_probs_upper(
                run_dir, q=float(ic.get('p_check_q', 0.95)), n_boot=int(ic.get('p_check_boot', 400)),
                block=int(ic.get('p_check_block', 20)), burn_in=float(ic.get('levels_burn_in', 0.1)))
        except Exception as e:                               # noqa: BLE001  no bounds: the point values decide
            common.say(f'{label} local p upper bounds: not computed ({type(e).__name__}: {e})', log=log)
            return low

        def upper(name, m):
            return ub['p0_hi'] if name == 'p0_low' else (ub['fw_hi'] if name == 'p_fw_low' else ub['bw_hi'])[m - 1]
        kept = [(name, m, v) for name, m, v in low if not (np.isfinite(upper(name, m)) and upper(name, m) >= floor)]
        common.say(f'{label} local p below the floor {floor:g}: ' + ', '.join(
            f'{name} {m}: {v:.3g} (upper {ub["q"]:g} bound {upper(name, m):.3g})' for name, m, v in low)
            + f'; confidently below: {[(n_, m_) for n_, m_, _ in kept]}', log=log)
        return kept
    return low


def run_and_check(cfg, pool, pdir, model, model_path, intfs, mode, cycles, seed, label, kind, log):
    """Seeds cut from the pool, an infretis run with lambda frozen (resumed if it exists), ingested as a new pool
    pass, and every spacing check on the run's own paths (plus accepted paths with an empty shooting region).
    Returns (cost, raw paths, re-check)."""
    import shutil
    system, run, ic = cfg['system_spec'], dict(cfg['run']), cfg['interfaces']
    run_dir = os.path.join(pdir, 'run')
    # [run] pass_stop = "paths": a learning pass runs min_cycles, then blocks of check_every cycles until every
    # ensemble holds min_paths_per_ensemble accepted paths after the pool's burn-in and the run min_paths_total in
    # all; hard stops at hard_paths_per_ensemble x n_ens accepted paths and at max_cycles. An ensemble with fewer
    # than warn_paths_per_ensemble paths at the end is reported. Verification and production runs keep their
    # fixed cycle counts.
    adaptive = kind == 'pass' and run.get('pass_stop', 'cycles') == 'paths'
    target_file = os.path.join(pdir, 'run_target.json')
    if adaptive:
        cycles = int(run.get('min_cycles', 500))
    if not os.path.isfile(os.path.join(run_dir, 'restart.toml')):
        if os.path.isfile(target_file):
            os.remove(target_file)
        for d in (run_dir, os.path.join(pdir, 'seeds')):
            if os.path.isdir(d):
                shutil.rmtree(d)
        dirs, tainted, seed_report = seed_mod.build_seeds(pool, model, intfs, mode, os.path.join(pdir, 'seeds'))
        be.write_run(run_dir, system, run, intfs, be.learned_order_table(system, model_path), cycles, mode, dirs,
                     tainted_inodes=tainted, shooting=run.get('shooting', 'sh'), seed=seed,
                     note=f'seeds cut from the pool for {label}')
        manifest.write(os.path.join(pdir, 'seeds.json'), report=seed_report)
        common.say(f'run: {len(intfs)} interfaces, {cycles} cycles in {run_dir}', log=log)
        if run.get('prepare_only'):           # [run] prepare_only: fits, placement, seeds and the run directory, no MD
            raise SystemExit(f'[run] prepare_only: {run_dir} written, not started (remove the key and restart; the pass '
                             f'resumes from its fit.json)')
        cost = be.run(run_dir)
    else:
        ran = be.read_toml(os.path.join(run_dir, 'infretis.toml'))['simulation']['interfaces']
        if len(ran) != len(intfs) or not np.allclose(ran, intfs, rtol=0, atol=1e-9):
            raise ValueError(f'{run_dir} was run with interfaces {np.round(ran, 5).tolist()}, not the requested '
                             f'{np.round(intfs, 5).tolist()}: a re-check on it would be meaningless; move the run '
                             f'directory aside (or rerun with the original set)')
        if adaptive and os.path.isfile(target_file):     # the extension the stop rule had asked for
            cycles = int(manifest.read(target_file)['cycles'])
        if be.cost(run_dir)['cycles'] < cycles:              # interrupted (stopped or suspended): continue it
            common.say(f'run: resuming {run_dir} at cycle {be.cost(run_dir)["cycles"]} of {cycles}', log=log)
            be.resume(run_dir, cycles)
        cost = be.cost(run_dir)
    # a run that ends short was killed (the loop stopped from outside: systemctl stop kills infretisrun first and the
    # loop went on to ingest the partial run as a finished pass, OAH-G5 pass 3, 2026-12-11): stop here, unstored; the
    # next start resumes it (restart.toml)
    n_done = be.cost(run_dir)['cycles']
    if n_done < cycles:
        raise RuntimeError(f'{run_dir} ended at cycle {n_done} of {cycles} (killed?): not stored; '
                           f'restart the loop to resume it')
    if adaptive:                    # the cost of the whole run, after the extensions
        stop = _extend_until_sampled(cfg, run_dir, target_file, mode, log)
        cost = dict(be.cost(run_dir), wall_seconds=(cost.get('wall_seconds') or 0.0) + stop['extension_wall_seconds'],
                    pass_stop=stop)
    pieces = be.load_pieces(run_dir, burn_in_fraction=0.0, paths_per_ensemble=cfg['pool'].get('cap_paths_per_ensemble'),
                            weighting=cfg['pool'].get('weighting') if mode == 'staple' else None)
    raw = be.raw_paths(run_dir)
    if system.get('exact'):
        from loop import ase_systems
        pieces['q_exact'] = ase_systems.exact_committor(system)(pieces['cv'][:, 1:]).astype(np.float32)
    meta = dict(kind=kind, lambda_version=manifest.md5(model_path), lambda_model=model_path, interfaces=intfs,
                mode=mode, lambda_a=system['lambda_a'], lambda_b=system['lambda_b'], cv_names=system['cv_names'],
                state_cv=system['state_cv'], n_rows=len(raw['rows']), workdir=run_dir, md_steps=cost['md_steps'],
                wall_seconds=cost.get('wall_seconds'), cycles=cost['cycles'])
    # stored already: same directory AND the same run (cycles, path rows); a name alone is not enough, since a
    # directory can be deleted and its name reused by a later run
    stored = [(pool.meta(j).get('workdir'), pool.meta(j).get('cycles'), pool.meta(j).get('n_rows')) for j in pool.passes()]
    if (run_dir, meta['cycles'], meta['n_rows']) not in stored:
        pool.store(pool.passes()[-1] + 1, pieces, raw, meta)
    own = own_paths(raw, system['state_cv'])
    if ic.get('method') == 'dp2':
        recheck = itf.check(own, intfs, dict(ic, hard_checks=[]), mode)
        recheck['fails'] = _dp2_recheck(run_dir, pdir, raw, intfs, ic, mode, recheck, label, log)
        recheck['fails'] += _duration_check(run_dir, model, own, intfs, ic, mode, system['state_cv'], recheck, label,
                                            log)
        recheck['fails'] += _frame_spacing(run_dir, ic, recheck, label, log)
        recheck['ok'] = not recheck['fails']
        common.say(f'{label} re-check on its own paths (dp2 rules: empty regions, p >= p_min, durations): '
                   f'{"OK" if recheck["ok"] else recheck["fails"]}\n' + itf.health_table(recheck), log=log)
        for line in explain.failure_report(label, recheck, ic):
            common.say(line, log=log)
        return cost, raw, recheck
    recheck = itf.check(own, intfs, ic, mode)
    # NSG by the sampler's own definition: any accepted path without a shooting region fails, unless [interfaces]
    # max_empty allows that fraction per ensemble (infretis then only rejects the move)
    esr = recheck['empty_shooting_regions'] = itf.empty_shooting_regions(raw, intfs, mode)
    n_empty = sum(v['empty'] for v in esr.values())
    worst = max([v['fraction'] for v in esr.values() if np.isfinite(v['fraction'])] or [0])
    lim = ic.get('max_empty')
    if (n_empty and lim is None) or (lim is not None and worst > float(lim)):
        recheck['fails'].append(('accepted_paths_with_empty_shooting_region', -1, n_empty))
    if mode == 'staple':
        recheck['fails'] += _p_floor(run_dir, ic, recheck, label, log)
    recheck['fails'] += _duration_check(run_dir, model, own, intfs, ic, mode, system['state_cv'], recheck, label, log)
    recheck['fails'] += _frame_spacing(run_dir, ic, recheck, label, log)
    recheck['ok'] = not recheck['fails']
    common.say(f'{label} re-check on its own paths: {"OK" if recheck["ok"] else recheck["fails"]}'
               + (f'; reported only: {recheck["notes"][:6]}' if recheck.get('notes') else '') + '\n'
               + itf.health_table(recheck), log=log)
    for line in explain.failure_report(label, recheck, ic):
        common.say(line, log=log)
    return cost, raw, recheck

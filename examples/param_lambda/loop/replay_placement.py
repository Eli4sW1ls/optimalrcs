"""Replay the dp placement of one loop pass with the current code, on the data that pass had (offline, no MD).

    python -m loop.replay_placement <config> <pass k> [--out file.json] [--set key=value ...]

Pass k places its interfaces with lambda_k (models/lambda_<k>.npz) on the pool passes that existed before its run
(the infinit iterations and the runs of passes 1..k-1), the measured levels from the newest of those runs, and the
shooting-region lengths on that run's own paths, as passes._place_dp does. Prints and writes the measured levels, the
dp set and its local p, the evening and balance moves, the final set with the local p of every pair (end pairs from
the effective state levels) and the gate result. --set overrides [interfaces] keys (e.g. --set eps=0.02).
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lambda_runtime import LambdaModel  # noqa: E402
from loop import controller, interfaces as itf, pool as pool_mod  # noqa: E402


def _val(s):
    for f in (int, float):
        try:
            return f(s)
        except ValueError:
            pass
    return {'true': True, 'false': False}.get(s.lower(), s)


def replay(cfg_name, k, sets=(), log=None):
    cfg = controller.load_loop_config(cfg_name)
    ic = dict(cfg['interfaces'])
    for kv in sets:
        key, v = kv.split('=', 1)
        ic[key] = _val(v)
    sy, mode = cfg['system_spec'], cfg['run'].get('mode', 'staple')
    pool = pool_mod.Pool(cfg['loop_dir'])
    model = LambdaModel(os.path.join(cfg['loop_dir'], 'models', f'lambda_{k}.npz'))
    # pool passes before pass k's run: every infinit iteration and the runs of passes 1..k-1 (a pass's run is stored
    # with that pass's lambda_<j>.npz)
    before = []
    for q in pool.passes():
        m = pool.meta(q)
        if m.get('kind') == 'infinit':
            before.append(q)
            continue
        mp = os.path.basename(m.get('lambda_model') or '')
        if mp.startswith('lambda_') and mp[7:-4].isdigit() and int(mp[7:-4]) < k:
            before.append(q)
    last = before[-1]
    run_dir = pool.meta(last).get('workdir')
    paths = itf.path_arrays(pool, model, passes=before, state_cv=sy['state_cv'], lineage='include')
    rp = itf.path_arrays(pool, model, passes=[last], state_cv=sy['state_cv'])
    lm = itf.level_model(model, run_dir, ic, log=log)
    out = dict(config=cfg_name, k=k, pool_passes=before, run_dir=run_dir, overrides=list(sets),
               levels=lm.table() if hasattr(lm, 'table') else 'model levels')
    placed = itf.place_dp(lm, paths, ic, mode, log=log)
    if placed is None or len(placed['interfaces']) < 3 or not np.isfinite(placed.get('objective', 0)):
        out['dp'] = None if placed is None else dict(interfaces=placed['interfaces'], objective=placed.get('objective'))
        out['result'] = 'no feasible dp set: the loop takes the natural plan'
        return out
    out['dp'] = dict(interfaces=placed['interfaces'], p=placed['p'], rounds=placed['rounds'])
    ev = itf.even_regions(lm, paths, placed, ic, mode, log=log, rpaths=rp)
    out['even'] = dict(interfaces=ev['interfaces'], refilled=[(m['lam'], m.get('ensemble')) for m in ev['refilled']
                                                              if isinstance(m, dict)],
                       removed=ev['removed'])
    bal = ev
    if ic.get('balance', True):
        bal = itf.balance_regions(lm, paths, ev, ic, mode, log=log, rpaths=rp)
        out['balance'] = bal.get('balanced')
    lv = bal['interfaces']
    h_a, h_b = itf.state_levels(lm, itf._steps(paths), lv[0], lv[-1])
    h = np.r_[h_a, np.clip(lm.h_of_lambda(np.asarray(lv[1:-1])), 1e-9, 1 - 1e-9), h_b]
    p = [itf._pair_p(h[j], h[j + 1], j == 0, j + 1 == len(lv) - 1, h_a > 1e-8, h_b < 1 - 1e-8)
         for j in range(len(lv) - 1)]
    out['final'] = dict(interfaces=lv, p=[float(x) for x in p], h_a=float(h_a), h_b=float(h_b),
                        region_frames=bal.get('region_frames'), gate_ok=bool(bal['check']['ok']),
                        gate_fails=[list(map(str, f)) for f in bal['check']['fails']])
    out['result'] = 'dp set used' if bal['check']['ok'] else 'final set fails the gate: the loop takes the natural plan'
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('config')
    ap.add_argument('k', type=int)
    ap.add_argument('--out')
    ap.add_argument('--set', action='append', default=[], help='[interfaces] override key=value (repeatable)')
    a = ap.parse_args()
    out_file = a.out or f'replay_{a.config}_pass{a.k}.json'
    log = os.path.splitext(out_file)[0] + '.log'
    r = replay(a.config, a.k, a.set, log=log)
    with open(out_file, 'w') as f:
        json.dump(r, f, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    print(f"pass {a.k}: {r['result']}")
    if r.get('dp'):
        print(f"  dp: {len(r['dp']['interfaces'])} interfaces, p {[round(x, 2) for x in r['dp'].get('p', [])]}")
    if r.get('final'):
        fi = r['final']
        print(f"  final: {[round(x, 4) for x in fi['interfaces']]}\n  p {[round(x, 3) for x in fi['p']]}\n"
              f"  gate {'ok' if fi['gate_ok'] else fi['gate_fails'][:3]}")
    print(f'  written {out_file} (log {log})')


if __name__ == '__main__':
    main()

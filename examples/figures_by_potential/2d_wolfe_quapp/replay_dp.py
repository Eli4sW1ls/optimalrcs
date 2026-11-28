"""Replay the current dp placement protocol (configs/loop_wq2.toml [interfaces]) on archived Wolfe-Quapp loops.

    python replay_dp.py <archived loop name> [passes...]   e.g. loop_wq2 3 5 7     (archive_2026-11-28/<name>)

For each loop pass k: the pool entries of the runs before pass k (infinit + learning passes < k), the model lambda_k,
the measured levels of the last run, then place_dp + even_regions + balance_regions as `passes._place_dp` does.
Reported: interfaces, the exact q on them (grid solve; x2.. = 0), predicted crossing probabilities, and what the
original loop placed. Nothing is written to the archived loops.
"""
import json, os, re, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze_loop as al                                   # sets sys.path, imports loop.*
from loop import controller, interfaces as itf, pool as pool_mod, passes
import lambda_runtime as lr

ARCH = os.path.join(al.OP_LOOP, 'archive_2026-11-28')


class ReplayPool(pool_mod.Pool):
    def __init__(self, loop_dir, upto, name):
        super().__init__(loop_dir)
        self.name, self.upto, self.root = name, upto, loop_dir
        self._ks = [k for k in super().passes() if self._pass_of(super().meta(k)) < upto]

    def _remap(self, s):
        return s.replace(f'/op_loop/{self.name}/', f'/op_loop/archive_2026-11-28/{self.name}/') if isinstance(s, str) else s

    def _pass_of(self, m):
        mm = re.search(r'/pass_(\d+)/', self._remap(m.get('workdir', '')) + '/')
        return int(mm.group(1)) if mm else 0

    def passes(self):
        return self._ks

    def meta(self, k):
        m = super().meta(k)
        m['workdir'] = self._remap(m.get('workdir'))
        return m


def exact_q_on(model, lam_levels):
    x0, x1, X0, X1 = al.grid(0.01)
    sol = dict(np.load(al.EXACT))
    q = al.exact_wq.eval_q(sol, X0.ravel(), X1.ravel()).reshape(X0.shape)
    m, lam, _ = al.model_q(model, X0, X1)
    U = al.wq.potential2(X0, X1); pi = np.exp(-(U - U.min()))
    out = []
    for v in lam_levels:
        b = np.abs(lam - v) < 2e-3
        if not b.any():
            out.append(np.nan); continue
        w = pi[b]; qq = q[b]; o = np.argsort(qq); c = np.cumsum(w[o]) / w.sum()
        out.append(float(qq[o][np.searchsorted(c, 0.5)]))
    return out


def main():
    name = sys.argv[1]
    sets = [a for a in sys.argv[2:] if '=' in a]
    sys.argv = sys.argv[:2] + [a for a in sys.argv[2:] if '=' not in a]
    cfg = controller.load_loop_config('loop_wq2')
    cfg['interfaces'].update({k: float(v) for k, v in (a.split('=') for a in sets)})
    ic = cfg['interfaces']; mode = cfg['run']['mode']; sys_ = cfg['system_spec']
    ldir = os.path.join(ARCH, name)
    ks = [int(a) for a in sys.argv[2:]] or [2, 3, 4, 5, 6, 7]
    res = []
    for k in ks:
        rp = ReplayPool(ldir, k, name)
        model = lr.LambdaModel(os.path.join(ldir, 'models', f'lambda_{k}.npz'))
        paths = itf.path_arrays(rp, model, state_cv=sys_['state_cv'], lineage='include')
        lm = itf.level_model(model, passes.last_run_dir(rp), ic)
        logf = '/tmp/claude-1001/replay_dp.log'; open(logf, 'w').close()
        placed = itf.place_dp(lm, paths, ic, mode, log=logf)
        if placed is None:
            print(f'{name} pass {k}: dp finds no feasible set ({len(paths)} paths)'); res.append(dict(pass_=k, ok=False)); continue
        rpaths = itf.region_paths(rp, model, state_cv=sys_['state_cv'])
        placed = itf.even_regions(lm, paths, placed, ic, mode, rpaths=rpaths)
        if ic.get('balance', True):
            placed = itf.balance_regions(lm, paths, placed, ic, mode, rpaths=rpaths)
        iv = [float(v) for v in placed['interfaces']]
        dpline = [l for l in open(logf) if 'local p' in l]
        if dpline: print('   ' + dpline[-1].strip()[:200])
        qx = exact_q_on(model, iv[1:-1])
        old = None
        pj = os.path.join(ldir, f'pass_{k}', 'manifest.json')
        if os.path.isfile(pj):
            try: old = json.load(open(pj)).get('interfaces')
            except Exception: pass
        chk = placed['check']
        print(f'{name} pass {k}: {len(iv) - 1} interfaces, gate ok {chk["ok"]}, fails {chk["fails"][:3]}\n'
              f'   new lambda {np.round(iv, 4).tolist()}\n   exact q    {[float(f"{v:.2g}") for v in qx]}\n'
              f'   old        {None if old is None else np.round(old, 4).tolist()}')
        res.append(dict(pass_=k, ok=bool(chk['ok']), interfaces=iv, q_exact=qx, old=old, fails=[list(map(str, f)) for f in chk['fails']]))
    out = os.path.join(HERE, f'replay_dp_{name}.json') if not sets else os.path.join(HERE, 'replay_dp_' + name + '_' + '_'.join(sets) + '.json')
    json.dump(res, open(out, 'w'), indent=1); print('wrote', out)


if __name__ == '__main__':
    main()

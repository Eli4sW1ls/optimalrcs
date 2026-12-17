"""Teacher: the nonparametric committor (NPNEq, optimalrcs-cupy CommittorNE) on the pooled pieces.

- Warm start: `seed_q` per frame (old frames keep their previous q, new frames start from the current
  parametric model's m(x), or from a linear ramp in the state CV on the first pass).
- Fixed iteration budget; frames capped by dropping whole pieces at random in two strata (paths that reach B, at
  most half the budget, and the rest), the kept pieces weighted by their inverse inclusion probability.
- Provisional B: when fewer than `n_b` paths of the data reach B, the committor is fitted to
  B_k = {s >= s_front}, the highest interface with at least `n_front` (weighted) arrivals.
- Returns q on every frame of the view (NaN for frames dropped by the cap, which the student never uses),
  the metric history and the cost.

The CVs of the fit are the pool CVs plus the configured extra linear forms (teacher.features, e.g. "u", "v" of
lambda_runtime.Features), standardized to unit range as the notebooks do (the polynomial basis in y).
Optional histories (`history_lags`, frames): the pool CVs at t - lag within the piece (the piece's first frame where
t - lag falls before it) as extra inputs. They only shape the teacher's labels; the student still sees the CVs at t.
"""
import os
import sys
import time

import numpy as np

import common
from lambda_runtime import Features

from loop import env

_CUPY_DIR = os.path.join(env.REPO, 'optimalrcs-cupy')


def lagged_cv(cv, piece, t, lag):
    """cv at t - lag within the same piece (the piece's first frame where t - lag falls before it)."""
    o = np.lexsort((t, piece))
    start = np.r_[True, piece[o][1:] != piece[o][:-1]]
    first = np.maximum.accumulate(np.where(start, np.arange(len(o)), 0))     # position of each piece's first frame
    src = np.maximum(np.arange(len(o)) - int(lag), first)
    out = np.empty_like(cv)
    out[o] = cv[o][src]
    return out


def _optimalrcs_cupy():
    import importlib.util
    if _CUPY_DIR not in sys.path:
        sys.path.insert(0, _CUPY_DIR)
    if 'optimalrcs_cupy' in sys.modules:
        return sys.modules['optimalrcs_cupy']
    spec = importlib.util.spec_from_file_location('optimalrcs_cupy', os.path.join(_CUPY_DIR, 'optimalrcs.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.modules['optimalrcs_cupy'] = mod
    return mod


# library histories on by default (2026-12-16): delta_t 0 (the plain (r, y) pair) or 1 frame back, the pair (r(t-d), y(t-d)),
# and where t - d falls before the trajectory's first frame the first frame's value, r(t0) (a history across a piece boundary
# would mix two trajectories). Off with `history_delta_t = []` (or "none" in inputs.toml).
DEFAULT_HISTORY_DT = [0, 1]
DEFAULT_HISTORY_TYPE = 'r(t-d),y(t-d)'
DEFAULT_HISTORY_SHIFT = 'r(t0)'


def npneq_options(orc, cfg):
    """The envelope and library-history arguments of CommittorNE.fit_transform from the [teacher] table (loop/inputs.py):
    envelope "sigmoid" (default) or "none" (uniform basis); envelope_scale (default 0.01, the library's) and
    envelope_warmup (iterations with a uniform basis before the sigmoid; default 0). With the defaults the library's own
    envelope_sigmoid is passed, so a config without these keys fits exactly as before. history_delta_t (frames),
    history_type, history_shift_type: the library's histories (on by default, DEFAULT_HISTORY_*; off with an empty
    history_delta_t)."""
    kw = {}
    kind = str(cfg.get('envelope', 'sigmoid')).lower()
    scale, warmup = float(cfg.get('envelope_scale', 0.01)), int(cfg.get('envelope_warmup', 0))
    if kind == 'none':
        kw['envelope'] = None
    elif kind != 'sigmoid':
        raise ValueError(f'[teacher] envelope = {kind!r}: "sigmoid" or "none"')
    elif scale != 0.01 or warmup > 0:
        import cupy as cp

        def envelope(r, it, max_iter):                       # orc.envelope_sigmoid with its own scale and a warm-up
            if it < warmup:
                return cp.ones_like(r)
            r0 = r[np.random.randint(r.shape[0])]
            delta_r = cp.max(cp.abs(r)) - cp.min(cp.abs(r))
            if delta_r < 1e-5:
                delta_r = 1e-5
            sign = 1.0 if np.random.random() < 0.5 else -1.0
            return orc.sigmoid(sign * (r - r0) / scale / delta_r)
        kw['envelope'] = envelope
    dts = cfg['history_delta_t'] if 'history_delta_t' in cfg else DEFAULT_HISTORY_DT
    if dts:
        kw['history_delta_t'] = [int(d) for d in dts]
        kw['history_type'] = (cfg['history_type'] if 'history_type' in cfg else DEFAULT_HISTORY_TYPE) or None
        kw['history_shift_type'] = (cfg['history_shift_type'] if 'history_shift_type' in cfg else DEFAULT_HISTORY_SHIFT) or None
    return kw


def front(view, interfaces, n_front=50):
    """(s_front, arrivals): arrivals[k] = number of distinct paths of the view whose maximum state CV reaches
    interfaces[k], each path weighted by its inverse inclusion probability under the pool's frame budget (an
    estimate of the pool's count); s_front = the highest interface above lambda_A with at least n_front arrivals
    (None if none)."""
    s = view.cv[:, view.state_cv]
    ip = np.searchsorted(view.path_id, view.path)
    smax = np.full(len(view.path_id), -np.inf)
    np.maximum.at(smax, ip, s)
    # paths counted with their inverse inclusion probability (pool frame budget): an estimate of the pool's count
    incl = np.ones(len(view.path_id))
    if hasattr(view, 'incl'):
        incl[ip] = view.incl
    arrivals = [int(round(float(incl[smax >= lv].sum()))) for lv in interfaces]
    ok = [k for k, a in enumerate(arrivals) if a >= n_front and interfaces[k] > view.lambda_a]
    return (float(interfaces[max(ok)]) if ok else None), arrivals


def select_frames(view, max_frames, seed=0, staple_first=True):
    """(frame mask, per-frame weight factor): whole pieces, thinned at random until about max_frames remain. Strata as in
    pool.Pool.select: pieces of paths that reach B (at most half of a tier's budget) and the rest; tiers: the staple passes
    are kept first and pass 0's infinit iterations fill what is left (`staple_first`, default on; off = one tier). The kept
    pieces are weighted by their inverse inclusion probability."""
    if view.n <= max_frames:
        return np.ones(view.n, bool), np.ones(view.n)
    from loop.pool import thin_tiers
    n_pieces = int(view.piece.max()) + 1
    b_piece = np.zeros(n_pieces, bool)
    b_piece[np.unique(view.piece[np.isin(view.path, np.unique(view.path[view.B]))])] = True
    sizes = np.bincount(view.piece, minlength=n_pieces)
    pass_of_piece = np.zeros(n_pieces, np.int64)
    pass_of_piece[view.piece] = view.pass_of_frame
    kinds = getattr(view, 'kind_of_pass', {})
    infinit = np.array([staple_first and kinds.get(int(k)) == 'infinit' for k in pass_of_piece], bool)
    n_t = [[int(sizes[b_piece & (infinit == t)].sum()), int(sizes[~b_piece & (infinit == t)].sum())] for t in (False, True)]
    fr = thin_tiers(n_t, max_frames)
    f = np.where(infinit, np.where(b_piece, fr[1][0], fr[1][1]), np.where(b_piece, fr[0][0], fr[0][1]))
    rng = np.random.default_rng(seed)
    keep = rng.random(n_pieces) < f
    return keep[view.piece], (1.0 / f)[view.piece]


def stop_ends(piece, boundary):
    """Per frame: True on the last frame of every piece that ends outside A and B (a turn of the staple path, a stop by a
    rule that depends on the trajectory). q.set_stopped_traj_end(stop_ends(...)): Z_q and the observed-vs-predicted check
    then count a window that passes such an end as staying at the last frame instead of dropping it (docs/npneq_tis_notes.md
    section 5; the notebooks' `stop_end`)."""
    piece = np.asarray(piece)
    last = np.r_[np.flatnonzero(piece[1:] != piece[:-1]), len(piece) - 1]
    stop = np.zeros(len(piece), bool)
    stop[last] = ~np.asarray(boundary)[last]
    return stop


def stopped_targets(piece, boundary, lag):
    """For each frame i: u_i = min(i + lag, tau_i), tau_i = the first boundary frame at or after i in its piece, or the
    piece's last frame. The lag-`lag` NPNEq windows are (i, u_i) for the non-boundary frames with u_i > i."""
    n = len(piece)
    idx = np.arange(n)
    last = np.r_[np.flatnonzero(piece[1:] != piece[:-1]), n - 1]             # last frame of each piece
    piece_end = last[np.searchsorted(last, idx)]
    bidx = np.flatnonzero(boundary)
    nb = np.searchsorted(bidx, idx)
    next_b = np.where(nb < len(bidx), bidx[np.minimum(nb, len(bidx) - 1)], n)
    tau = np.minimum(next_b, piece_end)
    u = np.minimum(idx + lag, tau)
    starts = np.flatnonzero(~boundary & (u > idx))
    return u, starts


def _npneq_lag(u, starts, chunk=500_000):
    """nonparametrics.npneq with the stopped lag windows (i, u_i): sum_i w_i f_k(i) [r(u_i) - r(i) + delta r(u_i) -
    delta r(i)] = 0 in the basis f_k, plus gamma |delta r|^2 (as figures_by_potential/1d_cos_well/langevin_staple/
    checks/well_test.py, where lag 4 beat lag 1 on staple paths with recorded velocities; on MD lag ~16 reaches the
    exact committor, lag 1 stalls along energy contours). `fk` is the lazy basis: columns fk(s, e)."""
    import cupy as cp
    u_g, st_all = cp.asarray(u), cp.asarray(starts)

    def npneq(r_traj, fk, i_traj=None, gamma=0, stable=False, train_mask=None, chunk_=None, w_traj=None, **kw):
        n = r_traj.shape[0]
        w = cp.ones(n, dtype=r_traj.dtype) if w_traj is None else cp.concatenate(
            [cp.asarray(w_traj, dtype=r_traj.dtype), cp.ones(1, dtype=r_traj.dtype)])
        akj, bb = 0, 0
        for c0 in range(0, st_all.size, chunk):
            st = st_all[c0:c0 + chunk]
            lo, hi = int(st[0]), int(min(int(u_g[st].max()) + 1, n))
            F = fk(lo, hi)                                                    # (n_basis, hi - lo)
            fa, fb, wt = F[:, st - lo], F[:, u_g[st] - lo], w[st]
            akj = akj + fa @ (fb * wt - fa * (wt + gamma)).T
            bb = bb + fa @ (-(r_traj[u_g[st]] - r_traj[st]) * wt)
            del F, fa, fb
        al = cp.linalg.lstsq(akj, bb, rcond=None)[0]
        if hasattr(fk, 'apply'):
            return fk.apply(r_traj, al, 0, 1)
        out = r_traj.copy()
        for c0 in range(0, n, chunk):
            out[c0:c0 + chunk] += al @ fk(c0, min(c0 + chunk, n))
        return cp.clip(out, 0, 1)
    return npneq


def fit_figures(q, out_dir, title='', log=None, prefix='teacher'):
    """The fitted teacher's (`prefix` = 'student': the student's) diagnostics on its own pieces (optimalrcs CommittorNE,
    the final r_traj): teacher_feps.png
    (path-weighted F(q), natural-dynamics F, Z_q), teacher_tis.png (Z_q at short lags, stopped Z_q, stopped observed vs
    predicted committor), teacher_obs_pred.png (observed vs predicted committor from the future boundary, ROC) and teacher_metrics.json (max |Z / SE| and max SD of the stopped Z_q, the metric history's last
    values, the observed-vs-predicted per bin). Never stops the loop: a failure is logged."""
    import json
    try:
        import matplotlib
        import matplotlib.pyplot as plt
        import cupy as cp
        plt.switch_backend('Agg')
        show = plt.show
        plt.show = lambda *a, **k: None
        os.makedirs(out_dir, exist_ok=True)
        try:
            for name, fn in (('feps', q.plots_feps), ('tis', q.plots_tis), ('obs_pred', q.plots_obs_pred)):
                fn()
                fig = plt.gcf()
                fig.suptitle(f'{title} {prefix}: {dict(feps="path-weighted F(q), Z_q", tis="stopped Z_q, observed vs predicted", obs_pred="observed vs predicted committor, ROC")[name]}'
                             f' (its own pieces)', y=1.02)
                fig.savefig(os.path.join(out_dir, f'{prefix}_{name}.png'), dpi=100, bbox_inches='tight')
                plt.close('all')
        finally:
            plt.show = show
        from metrics_tis import comp_obs_pred_stopped, max_z_zq_stopped, max_sd_zq_stopped
        pred, obs, sw = (cp.asnumpy(x) for x in comp_obs_pred_stopped(q.r_traj, q.b_traj, q.i_traj, q.path_weights))
        sw = sw / sw.sum()
        met = dict(max_z_zq_stopped=float(max_z_zq_stopped(q)), max_sd_zq_stopped=float(max_sd_zq_stopped(q)),
                   obs_pred_rms=float(np.sqrt(np.sum(sw * (obs - pred) ** 2))),
                   obs_pred_rms_inner=float(np.sqrt(np.sum((sw * (obs - pred) ** 2)[(pred > 0.02) & (pred < 0.98)])
                                                    / max(sw[(pred > 0.02) & (pred < 0.98)].sum(), 1e-12))),
                   history_last={k: float(v[-1]) for k, v in q.metrics_history.items() if len(v)},
                   obs_pred=dict(pred=pred.tolist(), obs=obs.tolist(), weight=sw.tolist()))
        with open(os.path.join(out_dir, f'{prefix}_metrics.json'), 'w') as f:
            json.dump(met, f)
        if log:
            common.say(f'{prefix} fit: max |Z/SE| {met["max_z_zq_stopped"]:.2f}, max SD(Z_q) {met["max_sd_zq_stopped"]:.1f}, '
                       f'observed vs predicted rms {met["obs_pred_rms"]:.3f} (0.02 < q < 0.98: {met["obs_pred_rms_inner"]:.3f}); '
                       f'figures {prefix}_feps / tis / obs_pred.png in {out_dir}', log=log)
    except Exception as e:                                   # noqa: BLE001
        if log:
            common.say(f'WARNING: {prefix} figures failed: {type(e).__name__}: {e}', log=log)


def student_figures(view, model_path, out_dir, tcfg, seed=0, provisional_b=None, log=None):
    """The exported student's m(x) on the teacher's frames (same whole-piece selection, weights and boundaries as `fit`),
    through the same diagnostics as the teacher (`fit_figures`, prefix 'student'): student_feps / tis / obs_pred.png and
    student_metrics.json in `out_dir`. Never stops the loop."""
    try:
        import cupy as cp
        from lambda_runtime import LambdaModel
        orc = _optimalrcs_cupy()
        mask, wscale = select_frames(view, int(tcfg.get('max_frames', 4_000_000)), seed, bool(tcfg.get('staple_first', True)))
        idx = np.flatnonzero(mask)
        piece, t = view.piece[idx], view.t[idx].astype(float)
        w = view.w[idx].astype(float) * wscale[idx]
        w = w / w.mean()
        s = view.cv[idx, view.state_cv]
        A = view.A[idx]
        B = view.B[idx] if provisional_b is None else (s >= provisional_b)
        m = LambdaModel(model_path)
        r = np.empty(len(idx))
        for a in range(0, len(idx), 500_000):                 # chunks: the model's features are large
            r[a:a + 500_000] = m.q(view.cv[idx[a:a + 500_000]])
        r = np.clip(r, 0, 1)
        r[A], r[B] = 0.0, 1.0
        q = orc.CommittorNE(boundary0=A, boundary1=B, i_traj=piece, t_traj=t, path_weights=w, group_traj=view.path[idx],
                            seed_r=r)
        longest = int(np.bincount(np.unique(piece, return_inverse=True)[1]).max()) if len(piece) else 0
        q.set_fixed_traj_length_trap(A | B, max(2 ** 16, longest + 2 ** 15 + 1))
        q.set_stopped_traj_end(stop_ends(piece, A | B))        # pieces that end at a turn: stopped ends
        q.r_traj = cp.asarray(r, dtype=q.prec)
        fit_figures(q, out_dir, tcfg.get('name', ''), log=log, prefix='student')
        del q
        cp.get_default_memory_pool().free_all_blocks()
    except Exception as e:                                   # noqa: BLE001
        if log:
            common.say(f'WARNING: student figures failed: {type(e).__name__}: {e}', log=log)


class _Tee:
    """stdout that also appends the library's progress lines (#=500, dr2=..., ...) to the loop log, prefixed."""

    def __init__(self, log, prefix):
        self.out, self.log, self.prefix, self.buf = sys.stdout, log, prefix, ''

    def write(self, s):
        self.out.write(s)
        self.buf += s
        while '\n' in self.buf:
            line, self.buf = self.buf.split('\n', 1)
            if self.log and line.strip():
                with open(self.log, 'a', encoding='utf-8') as f:
                    f.write(self.prefix + line.strip() + '\n')
        return len(s)

    def flush(self):
        self.out.flush()


PROGRESS_HELP = ('   teacher progress columns: #=iteration, dr2=delta_r2, zqs_z=max |Z/SE| of Z_q (the checkpoint metric, '
                 'lower is better), sdzqs=max SD of Z_q, |dx|=size of the last basis update (-> 0 when converged), time=seconds')


def fit(view, cfg, seed_q=None, provisional_b=None, seed=0, log=None, out_dir=None):
    """NPNEq on the view. cfg: the [teacher] table. seed_q: per-frame start values (NaN = unknown).
    provisional_b: s_front or None. out_dir: where the fit's figures and metrics go (teacher_feps.png, teacher_tis.png,
    teacher_metrics.json; `fit_figures`). Returns dict(q, mask, history, iterations, seconds, ...)."""
    import cupy as cp
    orc = _optimalrcs_cupy()
    mask, wscale = select_frames(view, int(cfg.get('max_frames', 4_000_000)), seed, bool(cfg.get('staple_first', True)))
    idx = np.flatnonzero(mask)
    # the arrays of the fit: contiguous pieces (the mask keeps whole pieces)
    piece = view.piece[idx]
    t = view.t[idx].astype(float)
    w = view.w[idx].astype(float) * wscale[idx]
    w = w / w.mean()
    group = view.path[idx]
    s = view.cv[idx, view.state_cv]
    A = view.A[idx]
    if provisional_b is not None and not view.lambda_a < provisional_b < view.lambda_b:
        provisional_b = None
    B = view.B[idx] if provisional_b is None else (s >= provisional_b)
    cv = view.cv[idx]
    specs = list(cfg.get('cvs') or view.cv_names) + list(cfg.get('features', []))
    feat = Features(list(view.cv_names), specs)
    X = feat(cv)
    names = list(specs)
    hist = list(cfg.get('cvs') or view.cv_names)            # histories: these CVs L frames back, as extra inputs
    hcol = [list(view.cv_names).index(n) for n in hist]
    for L in cfg.get('history_lags', []):
        X = np.column_stack([X, lagged_cv(cv, piece, t, L)[:, hcol]])
        names += [f'{n}(t-{int(L)})' for n in hist]
    lo, hi = np.quantile(X, 0.001, axis=0), np.quantile(X, 0.999, axis=0)
    X = (X - lo) / np.where(hi > lo, hi - lo, 1.0)          # unit range, as the raw CVs of the toy runs
    if seed_q is None:
        r0 = np.clip((s - view.lambda_a) / ((provisional_b or view.lambda_b) - view.lambda_a), 0, 1)
    else:
        r0 = np.asarray(seed_q, float)[idx]
        lin = np.clip((s - view.lambda_a) / ((provisional_b or view.lambda_b) - view.lambda_a), 0, 1)
        r0 = np.where(np.isfinite(r0), r0, lin)
    r0 = np.clip(r0, 0, 1)
    r0[A], r0[B] = 0, 1
    t0 = time.time()
    # the trap must outlast the longest piece (MD paths: up to ~60000 frames); 2**16 for the toy systems
    longest = int(np.bincount(np.unique(piece, return_inverse=True)[1]).max()) if len(piece) else 0

    def make_q(seed_r):
        q_ = orc.CommittorNE(boundary0=A, boundary1=B, i_traj=piece, t_traj=t, path_weights=w, group_traj=group,
                             seed_r=seed_r)
        q_.set_fixed_traj_length_trap(A | B, max(2 ** 16, longest + 2 ** 15 + 1))
        q_.set_stopped_traj_end(stop_ends(piece, A | B))        # pieces that end at a turn: stopped ends (Z_q, obs-vs-pred)
        return q_

    q = make_q(r0)
    X_gpu = cp.asarray(X, dtype=q.prec)

    if log:
        common.say(PROGRESS_HELP, log=log)

    def run(q_, n_iter, seed_i, tag=''):
        """n_iter NPNEq iterations of q_ with their own random stream (the library draws envelope pivots and history deltas
        from numpy's global generator; the input of each iteration is picked from this one). Progress every print_step
        (default 500) iterations, also written to the loop log with `tag`."""
        import contextlib
        np.random.seed(int(seed_i) % (2 ** 32))
        rng_i = np.random.default_rng(int(seed_i))

        def comp_y():
            return X_gpu[:, int(rng_i.integers(X_gpu.shape[1]))]
        with contextlib.redirect_stdout(_Tee(log, f'   teacher {tag}: ' if tag else '   teacher: ')):
            q_.fit_transform(comp_y, gamma=float(cfg.get('gamma', 0.1)), ny=int(cfg.get('ny', 6)), max_iter=int(n_iter),
                             print_step=int(cfg.get('print_step', 500)),
                             metrics_print=('iter', 'delta_r2', 'max_z_zq_stopped', 'max_sd_zq_stopped', 'delta_x',
                                            'time_elapsed'),
                             save_min_metric='max_z_zq_stopped', lazy_basis=True, **npneq_options(orc, cfg))

    # budget: [teacher] max_iter, or with iters_per_cv: iters_per_cv x (number of inputs, histories included) +
    # iters_base, at most max_iter_cap. Each NPNEq iteration updates along one input picked at random, so a fixed
    # budget spreads thinner with more inputs. (loop_wq22 offline: the best linear error was reached within ~2000
    # iterations for 2 and for 22 inputs; the base keeps a floor for few inputs, the cap bounds the cost.)
    max_iter = int(cfg.get('max_iter', 3000))
    if cfg.get('iters_per_cv'):
        max_iter = int(float(cfg['iters_per_cv']) * X.shape[1] + float(cfg.get('iters_base', 0)))
        if cfg.get('max_iter_cap'):
            max_iter = min(max_iter, int(cfg['max_iter_cap']))
    lag = int(cfg.get('lag', 1))
    orig_npneq = orc.nonparametrics.npneq
    if lag > 1:                         # stopped lag windows (underdamped systems, M5); lag 1 is the library update
        orc.nonparametrics.npneq = _npneq_lag(*stopped_targets(piece, A | B, lag))
    # seeds (default 3): short trial fits from the same start with different random streams (inputs picked, envelope
    # pivots, history deltas); the trial with the lowest max_z_zq_stopped (the metric the library's own checkpoint
    # selection uses) is continued, from its committor, for the rest of the budget: max_iter - seed_iters more iterations,
    # so the chosen fit has max_iter in all. The trials run one after the other (one fit's arrays on the GPU at a time).
    n_seeds, trial_iters = int(cfg.get('seeds', 3)), int(cfg.get('seed_iters', 1000))
    seed_info = None
    try:
        if n_seeds > 1 and max_iter > trial_iters:
            trials = []
            for j in range(n_seeds):
                qj = q if j == 0 else make_q(r0)
                run(qj, trial_iters, 1000 * int(seed) + j, tag=f'seed {j}/{n_seeds}')
                hist_j = {k: list(v) for k, v in qj.metrics_history.items()}
                zq = np.asarray(hist_j.get('max_z_zq_stopped') or [np.inf], float)
                score = float(np.min(np.where(np.isfinite(zq), zq, np.inf)))
                trials.append((score, j, cp.asnumpy(qj.r_traj), hist_j))
                if log:
                    common.say(f'   teacher seed {j}: {trial_iters} iterations, max_z_zq_stopped {score:.3f}', log=log)
                del qj
                cp.get_default_memory_pool().free_all_blocks()
            best = int(np.argmin([tr[0] for tr in trials]))
            r_best, hist_best = trials[best][2], trials[best][3]
            q = make_q(np.clip(np.where(A, 0.0, np.where(B, 1.0, r_best)), 0, 1))
            run(q, max_iter - trial_iters, 1000 * int(seed) + best, tag=f'final fit (seed {best} continued)')
            for k, v in list(q.metrics_history.items()):       # the figures show the chosen trial and its continuation as one
                pre = hist_best.get(k, [])
                q.metrics_history[k] = (pre + [x + trial_iters for x in v]) if k == 'iter' else (pre + list(v))
            seed_info = dict(scores=[tr[0] for tr in trials], chosen=best, seed_iters=trial_iters,
                             extra_iterations=(n_seeds - 1) * trial_iters)
            if log:
                common.say(f'teacher: seed {best} of {n_seeds} continued (max_z_zq_stopped '
                           f'{[round(tr[0], 3) for tr in trials]})', log=log)
        else:
            run(q, max_iter, int(seed), tag='fit')
    finally:
        orc.nonparametrics.npneq = orig_npneq
    r = cp.asnumpy(q.r_traj)
    secs = time.time() - t0
    if out_dir:
        fit_figures(q, out_dir, cfg.get('name', ''), log=log)
    history = {k: [float(v) for v in vals] for k, vals in q.metrics_history.items()}
    out = np.full(view.n, np.nan)
    out[idx] = r
    del X_gpu, q
    cp.get_default_memory_pool().free_all_blocks()
    res = dict(q=out, mask=mask, history=history, iterations=max_iter, seconds=secs, n_frames=int(len(idx)),
               provisional_b=provisional_b, features=names, seeds=seed_info)
    if log:
        common.say(f'teacher: {len(idx)} frames, {max_iter} iterations, {secs:.0f} s'
                   + (f', provisional B at s >= {provisional_b}' if provisional_b is not None else ''), log=log)
    return res

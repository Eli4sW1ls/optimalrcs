#!/usr/bin/env python3
"""Use an external committor (an NPNEq notebook fit) as the teacher of pass 1: the labels of the pool's staple pass 0
(loop.controller.import_staple_pass0 / `run.py loop <config> --pass0-only`) are read from the notebook's npz, and
pass_1/teacher.json + teacher_q.npz are written, so that pass 1 skips its own teacher and runs the student (MLP of
logit q), the export, the diagnostics and the dp2 placement on them.

    python -m loop.import_teacher <loop config> <committor.npz> [--key r_nohist] [--dry-run]

The npz is the notebook's (tis_data.prepare_data arrays): i_traj, t_traj, lam, group_traj, path_weights, r_<key>.
Frames are matched piece by piece from the END of each piece: the notebook's pieces carry up to `--history-frames`
history frames at their start (t < 0, weight 0), the loop's pieces one, and everything after them is the same frames.
The match is verified before anything is written: the same number of pieces, the same lambda on every frame (the
state CV is the first column of both), the same path number, and weights proportional (constant ratio) on the frames
with weight in both. Frames that the notebook did not load (burn-in rows) keep NaN.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from loop import env, controller, manifest, pool as pool_mod, snapshot_labels  # noqa: E402,F401
import numpy as np  # noqa: E402


def align(piece_n_loop, i_traj):
    """Index into the npz frames of every loop frame (loop pieces are suffixes of the npz pieces), and the piece
    length differences."""
    n_np = np.bincount(i_traj - i_traj.min())
    if len(n_np) != len(piece_n_loop):
        raise SystemExit(f'{len(n_np)} pieces in the npz, {len(piece_n_loop)} in the pool')
    if not np.all(np.diff(i_traj) >= 0):
        raise SystemExit('npz pieces are not contiguous')
    d = n_np - piece_n_loop
    if d.min() < 0:
        raise SystemExit(f'{int((d < 0).sum())} pieces are longer in the pool than in the npz')
    e_np = np.cumsum(n_np)
    start_lp = np.cumsum(piece_n_loop) - piece_n_loop
    n_tot = int(piece_n_loop.sum())
    rep = np.repeat(np.arange(len(piece_n_loop)), piece_n_loop)
    idx = (e_np - piece_n_loop)[rep] + (np.arange(n_tot) - start_lp[rep])
    return idx, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('config')
    ap.add_argument('npz')
    ap.add_argument('--key', default='nohist', help="the fit: r_<key> in the npz (default nohist)")
    ap.add_argument('--dry-run', action='store_true', help='verify the match only')
    a = ap.parse_args()
    cfg = controller.load_loop_config(a.config)
    L = cfg['loop_dir']
    pool = pool_mod.Pool(L)
    if pool.passes() != [0]:
        raise SystemExit(f'the pool must hold only pass 0 (it holds {pool.passes()})')
    with np.load(pool.path(0), allow_pickle=False) as f:
        lam_lp, n_lp, pnr_lp, w_lp = f['cv'][:, 0].astype(np.float64), f['piece_n'], f['piece_pnr'], f['piece_w']
    z = np.load(a.npz)
    i_traj, lam, g, w, q = (z[k] for k in ('i_traj', 'lam', 'group_traj', 'path_weights', f'r_{a.key}'))
    idx, d = align(n_lp, i_traj)
    piece = np.repeat(np.arange(len(n_lp)), n_lp)
    print(f'{len(n_lp)} pieces, {len(idx)} frames; npz pieces longer by (history frames): '
          f'{dict(zip(*np.unique(d, return_counts=True)))}')
    dl = float(np.abs(lam[idx] - lam_lp).max())
    same_pnr = bool(np.array_equal(g[idx], pnr_lp[piece]))
    wn, wl = w[idx], w_lp[piece]
    m = (wn > 0) & (wl > 0)
    ratio = wn[m] / wl[m]
    print(f'lambda max|diff| {dl:.2e}; path numbers equal: {same_pnr}; weight ratio npz/pool on {int(m.sum())} frames: '
          f'{ratio.min():.6g} .. {ratio.max():.6g}; frames with weight: npz {int((wn > 0).sum())}, pool {int((wl > 0).sum())}')
    ok = dl < 1e-6 and same_pnr and ratio.max() / ratio.min() - 1 < 1e-6
    q_lp = q[idx]
    print(f'q: {np.isfinite(q_lp).mean():.4f} finite, range {np.nanmin(q_lp):.3g} .. {np.nanmax(q_lp):.3g}, '
          f'{(q_lp > 0.999).sum()} frames >= 0.999')
    if not ok:
        raise SystemExit('the pool frames do not match the npz frames: nothing written')
    if a.dry_run:
        print('match verified (dry run)')
        return
    del lam_lp
    pool.set_labels(0, q_lp)
    snap = snapshot_labels.save(L, 1)
    tinfo = dict(n_frames=int(len(q_lp)), seconds=0.0, iterations=0, provisional_b=None, cvs=[str(c) for c in z['fit_cvs']],
                 source=f'external: {os.path.abspath(a.npz)}, r_{a.key}',
                 history=[int(h) for h in z['history']] if a.key != 'nohist' else [],
                 final={'max_z_zq_stopped': float(z[f'zqs_{a.key}'][-1])} if f'zqs_{a.key}' in z.files else {})
    manifest.write(os.path.join(L, 'pass_1', 'teacher.json'), teacher=tinfo, pool_last=pool.passes()[-1],
                   labels_md5=manifest.md5(snap))
    print('labels written to pool pass 0; pass_1/teacher.json, teacher_q.npz:', snap)


if __name__ == '__main__':
    main()

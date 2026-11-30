#!/usr/bin/env python3
"""Production report of a loop run: convergence against the seed-lambda control, swap flow, acceptance per ensemble.

    python -m loop.production_report <loop config> [--prod production] [--seed-run <dir>|none] [--x md|paths]
                                     [--redo-errors] [--burn-in 0.1] [--no-flow] [--out DIR]

Needs the production run directory as the run left it: infretis_data.txt, infretis.toml, rates.json, sim.log,
worker*.log, and load/ or archive.h5 (inftools' error analysis reads the order files; skipped if
<prod>/error_analysis/ exists). Written to <loop dir>/figures/ (or --out):
  production_convergence.png  running P_cross(lambda_B), flux, rate / exact rate against production cost (MD steps) or
                              accepted paths, learned lambda vs the seed-lambda control (default <ops>/loop_z/
                              production_seed), +-1 block error where inftools has it, exact references as dashed lines;
                              second row: running local crossing probability of every pair relative to its final value
                              for each run, and the final local p per pair.
  production_acceptance.png   shooting moves per ensemble from the worker logs: accepted / no-crossing / too-long
                              fractions and the median shooting-region length (interfaces.run_acceptance)
  production_flow.png         flow of the replicas through the ensembles (`inft calc_flow` on sim.log); round trips
                              between [0] and the top ensemble are counted. sim.log is rewritten by a resume, so a
                              resumed run shows only its last stretch.
References from the loop's system (loop/ase_systems.py, via loop.rates): reference_flux (`flux_ref`: P_B and the flux per
frame of the chain, e.g. z_br brute force 2026-11-26, wq2_br/wq22_br 2d_wolfe_quapp/exact/flux_md.json) and
reference_em_factor (`rate_em_factor`: z_br 1.035, the grid TPT rate against the Euler-Maruyama chain; 1 otherwise);
systems with a `rate_ref` naming another system take its values. No flux_ref: no dashed lines. Override with
--p-ref --flux-ref --em-factor."""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from loop import env, controller, ase_systems, plots  # noqa: E402,F401
from loop import interfaces as itf  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

BLUE, RED, INK2, MUTED = '#2a78d6', '#e34948', '#52514e', '#8a8984'


def ensure_errors(run_dir, burn_in, redo=False, interval=50):
    ea = os.path.join(run_dir, 'error_analysis')
    if os.path.isfile(os.path.join(ea, 'pcross_runav.txt')) and not redo:
        return ea
    from inftools.analysis.rec_error_staple import error_analysis_staple
    from loop.backends import infretis_backend as be
    df = os.path.join(run_dir, 'infretis_data.txt')
    n = sum(1 for line in open(df) if line.strip() and not line.startswith('#'))
    error_analysis_staple(run_dir, nskip=int(burn_in * n), interval=interval, pathlengths=True, h5=be.order_h5(run_dir),
                          outdir=ea, output=os.path.join(ea, 'report.txt'), quiet_progress=True)
    return ea


def load_run(run_dir, label, col, x_mode, burn_in, redo):
    ea = ensure_errors(run_dir, burn_in, redo)
    rj = json.load(open(os.path.join(run_dir, 'rates.json')))
    n_rows = sum(1 for line in open(os.path.join(run_dir, 'infretis_data.txt')) if line.strip() and not line.startswith('#'))
    hp, pc = plots._read_runav(os.path.join(ea, 'pcross_runav.txt'))
    hr, rt = plots._read_runav(os.path.join(ea, 'rate_runav.txt'))
    n_skip = n_rows - int(pc[-1, 0]) if pc[-1, 0] <= n_rows else 0
    mdpp = rj['cost']['md_steps'] / n_rows
    fx = lambda c: (n_skip + c) * (mdpp if x_mode == 'md' else 1.0)
    bf = [x for x in os.listdir(ea) if x.startswith('pcross_block_errors_') and x.endswith('.txt')]
    rf = [x for x in os.listdir(ea) if x.startswith('rate_block_errors_') and x.endswith('.txt')]
    rel_p = rel_r = np.nan
    if bf:
        _, rel, _ = plots._read_block(os.path.join(ea, bf[0])); rel_p = rel[-1]
    if rf:
        _, rrel, _ = plots._read_block(os.path.join(ea, rf[0])); rel_r = rrel[hr.index('Rate') - 1]
    flux = rt[:, hr.index('Flux')]
    good = np.isfinite(flux) & (flux > 0)
    fscale = rj['Flux'] / flux[good][-1] if good.any() else 1.0          # runav flux units -> per frame (as rates.json)
    return dict(label=label, col=col, dir=run_dir, rj=rj, n_rows=n_rows, mdpp=mdpp, x_p=fx(pc[:, 0]), x_r=fx(rt[:, 0]),
                P=pc[:, 1:], p_B=pc[:, -1], flux=flux * fscale, rate=rt[:, hr.index('Rate')] * ase_systems.TIME_FS,
                rel_p=rel_p, rel_r=rel_r, interfaces=rj['interfaces'], x_label='production MD steps' if x_mode == 'md' else 'accepted paths')


def fig_convergence(runs, a, out):
    ex_rate = next((r['rj'].get('exact', {}).get('rate') for r in runs if r['rj'].get('exact')), None)
    ref_rate = ex_rate * a.em_factor if ex_rate else None
    fig, ax = plt.subplots(2, 3, figsize=(16, 9))
    for r in runs:
        lab = f"{r['label']} ({len(r['interfaces'])} interfaces, {r['mdpp']:.0f} MD steps/path)"
        ok = r['p_B'] > 0
        ax[0, 0].plot(r['x_p'][ok], r['p_B'][ok], color=r['col'], lw=1.4, label=lab)
        if np.isfinite(r['rel_p']):
            band = r['rel_p'] * np.sqrt(r['x_p'][-1] / r['x_p'])
            ax[0, 0].fill_between(r['x_p'][ok], (r['p_B'] / (1 + band))[ok], (r['p_B'] * (1 + band))[ok], color=r['col'], alpha=0.15, lw=0)
        okf = np.isfinite(r['flux']) & (r['flux'] > 0)
        ax[0, 1].plot(r['x_r'][okf], r['flux'][okf], color=r['col'], lw=1.4, label=r['label'])
        okr = np.isfinite(r['rate']) & (r['rate'] > 0)
        y = r['rate'][okr] / ref_rate if ref_rate else r['rate'][okr]
        ax[0, 2].plot(r['x_r'][okr], y, color=r['col'], lw=1.4, label=f"{r['label']} (final {y[-1]:.2f})")
        if np.isfinite(r['rel_r']):
            band = r['rel_r'] * np.sqrt(r['x_r'][-1] / r['x_r'])[okr]
            ax[0, 2].fill_between(r['x_r'][okr], y / (1 + band), y * (1 + band), color=r['col'], alpha=0.15, lw=0)
    if a.p_ref:
        ax[0, 0].axhline(a.p_ref, color=INK2, ls='--', lw=0.9, label='reference P_B')
    if a.flux_ref:
        ax[0, 1].axhline(a.flux_ref, color=INK2, ls='--', lw=0.9, label='reference flux')
    if ref_rate:
        ax[0, 2].axhline(1, color=INK2, ls='--', lw=0.9)
    ax[0, 0].set(yscale='log', xlabel=runs[0]['x_label'], ylabel='P_cross(lambda_B)', title='running P_cross, +-1 block error')
    ax[0, 1].set(xlabel=runs[0]['x_label'], ylabel='flux per frame', title='running flux (scaled to rates.json)')
    ax[0, 2].set(yscale='log', xlabel=runs[0]['x_label'], ylabel='rate / reference' if ref_rate else 'rate',
                 title=f'running rate / (exact x {a.em_factor:g})' if ref_rate else 'running rate')
    for k_, ax_ in enumerate((ax[0, 0], ax[0, 1], ax[0, 2])):
        ax_.legend(fontsize=7, loc='best'); ax_.grid(color='#e6e5e1', lw=0.5)
    # row 2: local p convergence of the learned run and of the seed control, final local p per pair
    for j, r in enumerate(runs[:2]):
        P = r['P']
        loc = P[:, 1:] / np.where(P[:, :-1] > 0, P[:, :-1], np.nan)           # ploc of pair (k-1 -> k)
        fin = loc[-1]
        cm = plt.get_cmap('viridis')
        for k in range(loc.shape[1]):
            rel = loc[:, k] / fin[k]
            m = np.isfinite(rel) & (loc[:, k] > 0)
            ax[1, j].plot(r['x_p'][m], rel[m], color=cm(k / max(loc.shape[1] - 1, 1)), lw=1.0)
        ax[1, j].axhline(1, color=INK2, lw=0.8, ls='--'); ax[1, j].set_ylim(0.3, 3); ax[1, j].set_yscale('log')
        ax[1, j].set(xlabel=r['x_label'], ylabel='local p / final local p', title=f"local p per pair, {r['label']} (blue to yellow: A to B)")
        ax[1, j].grid(color='#e6e5e1', lw=0.5)
    for r in runs[:2]:
        P = r['P']
        loc = P[-1, 1:] / np.where(P[-1, :-1] > 0, P[-1, :-1], np.nan)
        ax[1, 2].plot(np.arange(1, len(loc) + 1), loc, 'o-', color=r['col'], label=r['label'])
    ax[1, 2].set(xlabel='pair (interface k-1 to k)', ylabel='final local crossing probability', title='final local p per pair', yscale='log')
    ax[1, 2].legend(fontsize=7); ax[1, 2].grid(color='#e6e5e1', lw=0.5)
    fig.suptitle('production convergence: ' + ' vs '.join(r['label'] for r in runs), fontsize=10)
    fig.tight_layout(); path = os.path.join(out, 'production_convergence.png'); fig.savefig(path, dpi=130); plt.close(fig)
    return path


def fig_acceptance(runs, out):
    res = {}
    for r in runs:
        try:
            res[r['label']] = (itf.run_acceptance(r['dir']), r['col'])
        except Exception as e:                                       # noqa: BLE001
            print(f'acceptance of {r["label"]}: {type(e).__name__}: {e}')
    res = {k: v for k, v in res.items() if v[0]}
    if not res:
        print('acceptance: no worker*.log found'); return None
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    nr = len(res)
    for i, (lab, (acc, col)) in enumerate(res.items()):
        e = np.array(sorted(acc)); w = 0.8 / nr; off = (i - (nr - 1) / 2) * w
        ax[0].bar(e + off, [100 * acc[k]['acc'] for k in e], w, color=col, label=lab)
        ax[1].bar(e + off, [100 * (acc[k]['ncr'] + acc[k]['too_long']) for k in e], w, color=col, label=lab)
        ax[2].bar(e + off, [acc[k]['sh_median'] for k in e], w, color=col, label=lab)
        print(f'{lab}: acceptance per ensemble (moves, ACC %, NCR %, too long %, median shooting region)')
        for k in e:
            print(f'   ens {k:2d}: {acc[k]["moves"]:6d}  {100 * acc[k]["acc"]:5.1f}  {100 * acc[k]["ncr"]:5.1f}  '
                  f'{100 * acc[k]["too_long"]:5.1f}  {acc[k]["sh_median"]:8.0f}')
    ax[0].set(xlabel='ensemble', ylabel='accepted shooting moves [%]', title='acceptance per ensemble')
    ax[1].set(xlabel='ensemble', ylabel='no-crossing + too-long moves [%]', title='rejected for NCR or length')
    ax[2].set(xlabel='ensemble', ylabel='median shooting-region frames', title='shooting region length', yscale='log')
    for a_ in ax:
        a_.grid(color='#e6e5e1', lw=0.5, axis='y'); a_.legend(fontsize=7)
    fig.tight_layout(); path = os.path.join(out, 'production_acceptance.png'); fig.savefig(path, dpi=130); plt.close(fig)
    return path


def fig_flow(run_dir, out):
    code = ("import matplotlib; matplotlib.use('Agg'); import sys; sys.argv = ['inft', 'calc_flow', '-plot', '0', "
            "'-out', 'flow_map.txt']; from inftools.bin import app; app()")
    p = subprocess.run([sys.executable, '-c', code], cwd=run_dir, capture_output=True, text=True,
                       env=dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path)))
    f = os.path.join(run_dir, 'flow_map.txt')
    if not os.path.isfile(f):
        print('calc_flow failed (sim.log is rewritten by a resume, so it may be incomplete); using the path weights of '
              'infretis_data.txt instead. calc_flow said:', (p.stderr or p.stdout).strip().splitlines()[-1][:160])
        return flow_from_data(run_dir, out)
    fm = np.loadtxt(f, dtype=int, ndmin=2)                             # moves x parents: ensemble of each parent path
    n_ens = int(fm.max()) + 1
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.6), gridspec_kw=dict(width_ratios=[3, 1]))
    cm = plt.get_cmap('tab20')
    for j in range(fm.shape[1]):
        ax[0].plot(fm[:, j], color=cm(j % 20), lw=0.8, alpha=0.8)
    ax[0].set(xlabel='MC move', ylabel='ensemble', title=f'flow of the {fm.shape[1]} replicas through the ensembles ({fm.shape[0]} moves)')
    trips, times = [], []
    for j in range(fm.shape[1]):
        t = fm[:, j]; state = None; last = None
        for i, e in enumerate(t):
            if e == 0 and state != 'low':
                if state == 'high' and last is not None:
                    trips.append(j); times.append(i - last)
                state, last = 'low', i
            elif e == n_ens - 1:
                state = 'high' if state == 'low' else state
    visits = np.bincount(fm.ravel(), minlength=n_ens)
    ax[1].barh(np.arange(n_ens), 100 * visits / visits.sum(), color=BLUE)
    ax[1].set(xlabel='share of all (replica, move) pairs [%]', ylabel='ensemble', title='time per ensemble')
    fig.tight_layout(); path = os.path.join(out, 'production_flow.png'); fig.savefig(path, dpi=130); plt.close(fig)
    print(f'flow: {fm.shape[0]} moves, {fm.shape[1]} replicas, {len(trips)} round trips [0] -> [{n_ens - 1}] -> [0]'
          + (f', mean {np.mean(times):.0f} moves' if times else ''))
    return path


def flow_from_data(run_dir, out, block=200):
    """Swap picture of an infinite-swap staple run from infretis_data.txt (always complete): row r holds, per ensemble e,
    the occupancy path_f[r, e] of the accepted path (> 0 where the path is valid in e, i.e. may be swapped into it).
      (a) share of the weight per ensemble in blocks of `block` accepted paths against the MC cycle (where the
          sampling goes in time; steady rows = a stationary flow);
      (b) overlap with the neighbours: of the paths valid in ensemble e, the share also valid in e+1 and in e-1 (how
          freely a path can swap upward / downward; a low value is a bottleneck of the replica flow);
      (c) number of ensembles a path is valid in (the swap reach), weighted, per ensemble it was generated in."""
    from loop.backends import infretis_backend as be  # noqa: F401  (puts examples/ on sys.path)
    import infretis_data
    settings = infretis_data.read_settings(run_dir)
    n_ens = len(settings['interfaces'])
    d = infretis_data.read_infretis_data(os.path.join(run_dir, 'infretis_data.txt'), n_ens)
    F = d['path_f']
    valid = F > 0
    n = len(F)
    nb = max(1, n // block)
    heat = np.array([F[i * block:(i + 1) * block].sum(0) for i in range(nb)])
    heat = heat / np.maximum(heat.sum(1, keepdims=True), 1e-300)
    up = np.array([np.sum(valid[:, e] & valid[:, e + 1]) / max(np.sum(valid[:, e]), 1) if e + 1 < n_ens else np.nan for e in range(n_ens)])
    dn = np.array([np.sum(valid[:, e] & valid[:, e - 1]) / max(np.sum(valid[:, e]), 1) if e > 0 else np.nan for e in range(n_ens)])
    reach = valid.sum(1)
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8), gridspec_kw=dict(width_ratios=[1.4, 1, 1]))
    im = ax[0].imshow(100 * heat.T, aspect='auto', origin='lower', cmap='viridis', extent=[0, n, -0.5, n_ens - 0.5])
    plt.colorbar(im, ax=ax[0], label='share of the weight [%]')
    ax[0].set(xlabel='accepted path (MC order)', ylabel='ensemble', title=f'weight per ensemble in blocks of {block} paths')
    e = np.arange(n_ens)
    ax[1].bar(e - 0.2, 100 * up, 0.4, color=BLUE, label='also valid in e+1'); ax[1].bar(e + 0.2, 100 * dn, 0.4, color=RED, label='also valid in e-1')
    ax[1].set(xlabel='ensemble', ylabel='share of its paths [%]', title='overlap with the neighbouring ensembles'); ax[1].legend(fontsize=8)
    gen = d['gen_ens']
    for g in sorted(set(gen)):
        m = gen == g
        if m.sum() > 20 and g >= 0:
            ax[2].scatter([g], [reach[m].mean()], color=BLUE, s=25)
    ax[2].plot([g for g in sorted(set(gen)) if g >= 0 and (gen == g).sum() > 20],
               [reach[gen == g].mean() for g in sorted(set(gen)) if g >= 0 and (gen == g).sum() > 20], color=BLUE, lw=1)
    ax[2].set(xlabel='generating ensemble', ylabel='ensembles a path is valid in (mean)', title='swap reach of the paths')
    for a_ in ax[1:]:
        a_.grid(color='#e6e5e1', lw=0.5)
    fig.suptitle(f'{os.path.basename(run_dir)}: swap flow from infretis_data.txt ({n} accepted paths, {n_ens} ensembles)', fontsize=10)
    fig.tight_layout(); path = os.path.join(out, 'production_flow.png'); fig.savefig(path, dpi=130); plt.close(fig)
    print('swap overlap per ensemble (up / down, %): ' + ' '.join(f'{e_}:{100 * u:.0f}/{100 * dd:.0f}' for e_, (u, dd) in enumerate(zip(up, dn))
                                                                    if np.isfinite(u) or np.isfinite(dd)))
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('config')
    ap.add_argument('--prod', default='production')
    ap.add_argument('--seed-run', default=None, help='seed-lambda control run directory, or "none" (default: <ops>/loop_z/production_seed)')
    ap.add_argument('--x', default='md', choices=['md', 'paths'])
    ap.add_argument('--burn-in', type=float, default=0.1)
    ap.add_argument('--redo-errors', action='store_true')
    ap.add_argument('--no-flow', action='store_true')
    ap.add_argument('--out')
    ap.add_argument('--p-ref', type=float, help='reference P(lambda_B | lambda_A) (default: the system\'s flux_ref)')
    ap.add_argument('--flux-ref', type=float, help='reference flux per frame (default: the system\'s flux_ref)')
    ap.add_argument('--em-factor', type=float, help='reference rate = exact x this (default: the system\'s rate_em_factor, else 1)')
    a = ap.parse_args()
    cfg = controller.load_loop_config(a.config)
    from loop import rates
    fr = rates.reference_flux(cfg['system_spec']) or {}
    a.p_ref = a.p_ref if a.p_ref is not None else fr.get('p_b')
    a.flux_ref = a.flux_ref if a.flux_ref is not None else fr.get('flux')
    a.em_factor = a.em_factor if a.em_factor is not None else rates.reference_em_factor(cfg['system_spec'])
    print(f"references ({cfg['system']}): P_B {a.p_ref}, flux {a.flux_ref} per frame, rate = exact x {a.em_factor:g}"
          + (f"; {fr['source']}" if fr.get('source') else '; no flux_ref for this system'))
    out = a.out or os.path.join(cfg['loop_dir'], 'figures'); os.makedirs(out, exist_ok=True)
    prod = os.path.join(cfg['loop_dir'], a.prod)
    runs = [load_run(prod, f"{cfg['name']}/{a.prod} (learned lambda)", BLUE, a.x, a.burn_in, a.redo_errors)]
    seed = a.seed_run or os.path.join(os.path.dirname(cfg['loop_dir']), 'loop_z', 'production_seed')
    if seed != 'none' and os.path.isfile(os.path.join(seed, 'rates.json')):
        runs.append(load_run(seed, 'seed lambda control', RED, a.x, a.burn_in, a.redo_errors))
    elif seed != 'none':
        print(f'no seed-lambda control at {seed}: learned lambda only')
    for p in (fig_convergence(runs, a, out), fig_acceptance(runs, out), None if a.no_flow else fig_flow(prod, out)):
        if p:
            print('wrote', p)


if __name__ == '__main__':
    main()

"""Running P_cross and running rate of production runs on a LINEAR scale, one figure each.

    python -m loop.plot_runav_linear <config> <run_dir> [<run_dir> ...] [--labels L1 L2 ...] [--out DIR]
        [--burn-in 0.1] [--xmin 0.05] [--ymax-pad 1.5]

`<config>` supplies the reference (exact rate, P_B and the EM factor of the system), e.g. configs/loop_z_dp.toml or
configs/loop_wq2.toml. Each `<run_dir>` is a production folder with error_analysis/ (pcross_runav.txt,
rate_runav.txt, *_block_errors_*.txt) and rates.json, as written by `inft error_analysis_staple`.

Writes  <out>/production_pcross_linear.png  and  <out>/production_rate_linear.png  (default out: <loop_dir>/figures).

- x axis: accepted paths of the run (the burn-in skipped by the error analysis is added back: n_skip =
  burn_in * n_rows, with n_rows from infretis_data.txt, else inferred from the last cycle / (1 - burn_in)).
- band: +-1 relative block error (the plateau value at the end, scaled by sqrt(N / n) back in time).
- rate: rate runav scaled so that its last point is rates.json's rate_per_time, divided by the reference rate
  (exact rate x the system's EM factor); the dashed line is 1.
- P_cross: the dashed line is the reference P(lambda_B | lambda_A) of the system when known.
- y axis: from 0 to `ymax-pad` x the largest value (plus band) over the part of the run after `xmin` of its length,
  so the start-up spikes are clipped; their values are in the .txt files.
"""
import argparse
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from loop import controller, plots, rates  # noqa: E402

COLORS = ['#2a78d6', '#e34948', '#1f9e6e', '#e8a317']
INK2 = '#52514e'


def _load(run_dir, burn_in):
    ea = os.path.join(run_dir, 'error_analysis')
    with open(os.path.join(run_dir, 'rates.json')) as f:
        rj = json.load(f)
    _, pc = plots._read_runav(os.path.join(ea, 'pcross_runav.txt'))
    rh, rt = plots._read_runav(os.path.join(ea, 'rate_runav.txt'))
    data = os.path.join(run_dir, 'infretis_data.txt')
    if os.path.isfile(data):
        n_rows = sum(1 for line in open(data) if line.strip() and not line.startswith('#'))
    else:
        n_rows = int(round(pc[-1, 0] / (1 - burn_in)))
        print(f'{run_dir}: no infretis_data.txt, n_rows inferred as {n_rows} from the last cycle and burn-in {burn_in}')
    n_skip = n_rows - int(pc[-1, 0]) if pc[-1, 0] <= n_rows else 0
    bf = [x for x in os.listdir(ea) if x.startswith('pcross_block_errors_') and x.endswith('.txt')]
    rf = [x for x in os.listdir(ea) if x.startswith('rate_block_errors_') and x.endswith('.txt')]
    rel_p = plots._read_block(os.path.join(ea, bf[0]))[1][-1] if bf else rj.get('rel_err_pcross', np.nan)
    rel_r = plots._read_block(os.path.join(ea, rf[0]))[1][rh.index('Rate') - 1] if rf else rj.get('rel_err_rate', np.nan)
    rate = rt[:, rh.index('Rate')]
    good = np.isfinite(rate) & (rate > 0)
    scale = rj['rate_per_time'] / rate[good][-1]            # runav time units -> the reference's time units
    return dict(x_p=n_skip + pc[:, 0], p=pc[:, -1], x_r=n_skip + rt[:, 0], rate=rate * scale, rel_p=rel_p, rel_r=rel_r, rj=rj,
                n_total=n_rows)


def _set_ylim(ax, xs, ys, bands, a):
    if a.yscale == 'log':
        vals = [y[np.isfinite(y) & (y > 0) & (x >= a.xmin * x[-1])] for x, y in zip(xs, ys)]
        vals = [v for v in vals if len(v)]
        ax.set_yscale('log')
        ax.set_ylim(min(v.min() for v in vals) / 2, _clip_top(xs, ys, bands, a.xmin, a.ymax_pad) * 2)
    else:
        ax.set_ylim(0, _clip_top(xs, ys, bands, a.xmin, a.ymax_pad))


def _clip_top(xs, ys, bands, xmin, pad):
    """Upper y limit: pad x max of (y + band) over the part of the run after xmin x its length."""
    top = 0.0
    for x, y, b in zip(xs, ys, bands):
        ok = np.isfinite(y) & (x >= xmin * x[-1])
        if ok.any():
            top = max(top, float(np.nanmax((y * (1 + b))[ok])))
    return pad * top


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('config')
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--labels', nargs='*')
    ap.add_argument('--out')
    ap.add_argument('--burn-in', type=float, default=0.1)
    ap.add_argument('--xmin', type=float, default=0.05, help='start-up fraction ignored when setting the y limit')
    ap.add_argument('--ymax-pad', type=float, default=1.5)
    ap.add_argument('--yscale', choices=['linear', 'log'], default='linear', help='log: files are production_*_log.png')
    ap.add_argument('--em-factor', type=float)
    ap.add_argument('--title', help='name in the figure titles (default: the config name)')
    a = ap.parse_args()

    cfg = controller.load_loop_config(a.config)
    spec = cfg['system_spec']
    fr = rates.reference_flux(spec) or {}
    em = a.em_factor if a.em_factor is not None else rates.reference_em_factor(spec)
    name = a.title or cfg['name']
    out = a.out or os.path.join(cfg['loop_dir'], 'figures')
    os.makedirs(out, exist_ok=True)
    labels = a.labels or [os.path.basename(os.path.dirname(os.path.abspath(r))) + '/' + os.path.basename(os.path.abspath(r))
                          for r in a.runs]
    runs = [_load(r, a.burn_in) for r in a.runs]
    ex = next((r['rj'].get('exact', {}).get('rate') for r in runs if r['rj'].get('exact')), None)
    ref_rate = ex * em if ex else None

    # P_cross
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    xs, ys, bs = [], [], []
    for i, (r, lab) in enumerate(zip(runs, labels)):
        c = COLORS[i % len(COLORS)]
        ok = np.isfinite(r['p']) & (r['p'] > 0)
        band = r['rel_p'] * np.sqrt(r['x_p'][-1] / r['x_p'])
        ax.plot(r['x_p'][ok], r['p'][ok], color=c, lw=1.5, label=f"{lab} (final {r['p'][ok][-1]:.2e}, block error {r['rel_p']:.2f})")
        ax.fill_between(r['x_p'][ok], (r['p'] / (1 + band))[ok], (r['p'] * (1 + band))[ok], color=c, alpha=0.15, lw=0)
        xs.append(r['x_p']); ys.append(r['p']); bs.append(band)
    ref_p = fr.get('p_b')
    if ref_p:
        ax.axhline(ref_p, color=INK2, ls='--', lw=1, label=f'reference P(lambda_B) {ref_p:.2e}')
    _set_ylim(ax, xs, ys, bs, a)
    ax.set(xlabel='accepted paths', ylabel='P_cross(lambda_B)', title=f"{name}: running P_cross ({a.yscale} scale, +-1 block error)")
    ax.grid(color='#e6e5e1', lw=0.5)
    if a.yscale == 'linear':
        ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
    ax.legend(fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.16), frameon=False)
    fig.tight_layout()
    p1 = os.path.join(out, f'production_pcross_{a.yscale}.png')
    fig.savefig(p1, dpi=150)
    plt.close(fig)

    # rate
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    xs, ys, bs = [], [], []
    for i, (r, lab) in enumerate(zip(runs, labels)):
        c = COLORS[i % len(COLORS)]
        y = r['rate'] / ref_rate if ref_rate else r['rate']
        ok = np.isfinite(y) & (y > 0)
        band = r['rel_r'] * np.sqrt(r['x_r'][-1] / r['x_r'])
        ax.plot(r['x_r'][ok], y[ok], color=c, lw=1.5, label=f"{lab} (final {y[ok][-1]:.2f}, block error {r['rel_r']:.2f})")
        ax.fill_between(r['x_r'][ok], (y / (1 + band))[ok], (y * (1 + band))[ok], color=c, alpha=0.15, lw=0)
        xs.append(r['x_r']); ys.append(y); bs.append(band)
    if ref_rate:
        ax.axhline(1, color=INK2, ls='--', lw=1, label=f'reference ({ref_rate:.3g} per time unit)')
    _set_ylim(ax, xs, ys, bs, a)
    ax.set(xlabel='accepted paths', ylabel='rate / reference rate' if ref_rate else 'rate',
           title=f"{name}: running rate ({a.yscale} scale, +-1 block error)")
    ax.grid(color='#e6e5e1', lw=0.5)
    ax.legend(fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.16), frameon=False)
    fig.tight_layout()
    p2 = os.path.join(out, f'production_rate_{a.yscale}.png')
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    print('wrote', p1)
    print('wrote', p2)


if __name__ == '__main__':
    main()

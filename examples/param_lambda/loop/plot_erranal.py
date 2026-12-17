"""Convergence plots of a StapleTIS run from its inftools error-analysis folder alone (no loop config, no exact rate).

    python -m loop.plot_erranal <erranal dir> [<erranal dir> ...] [--labels L1 ...] [--out DIR] [--nskip 0]
        [--rate-unit "s$^{-1}$"] [--rate-scale F [F ...]] [--xmin 0.3] [--ymax-pad 1.3]

Each <erranal dir> holds pcross_runav.txt, rate_runav.txt and the *_block_errors_<n>.txt files of
`inft error_analysis_staple`. Writes to --out (default: the first dir):
  production_pcross_linear.png   running P_cross(lambda_B), linear scale, +-1 block error
  production_rate_linear.png     running rate (the file's Rate column x --rate-scale), linear scale
  production_convergence.png     the same on log scales, plus the relative block error against block length

x axis: accepted paths (`--nskip` rows skipped by the analysis added back). The band is the plateau relative error at
the end ("Avg rel error" of the block-error file) scaled by sqrt(N / n) back in time. The linear y limit is
`ymax-pad` x the highest value (plus band) after `xmin` of the run, so the start-up spikes are clipped.
"""
import argparse
import os
import re
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from loop import plots  # noqa: E402

COLORS = ['#2a78d6', '#e34948', '#1f9e6e', '#e8a317']
GRID = '#e6e5e1'


_NUM = re.compile(r'[-+]?\d+\.\d{10}|[-+]?nan|[-+]?inf')


def read_runav(path):
    """Header and array of a runav file. Wide values print without a space between columns (%.10f), so every number
    is taken as an integer part, a point and exactly 10 decimals."""
    with open(path) as f:
        head = f.readline().split()
        rows = []
        for line in f:
            m = line.split(None, 1)
            if len(m) == 2:
                rows.append([float(m[0])] + [float(v) for v in _NUM.findall(m[1])])
    return head, np.array([r for r in rows if len(r) == len(head)])


def load(d, nskip, rate_scale):
    pr = lambda n: os.path.join(d, n)
    _, pc = read_runav(pr('pcross_runav.txt'))
    rh, rt = read_runav(pr('rate_runav.txt'))
    bf = sorted(x for x in os.listdir(d) if x.startswith('pcross_block_errors_') and x.endswith('.txt'))[0]
    rf = sorted(x for x in os.listdir(d) if x.startswith('rate_block_errors_') and x.endswith('.txt'))[0]
    _, rel_p, blocks = plots._read_block(pr(bf))
    _, rel_r, _ = plots._read_block(pr(rf))
    rate = rt[:, rh.index('Rate')]
    if np.nanmax(rate) < 1e-3:         # the Rate column prints 10 decimals: tiny rates keep few digits, so use 1 / MFPT
        with np.errstate(divide='ignore', invalid='ignore'):
            rate = 1.0 / rt[:, rh.index('MFPT_AB')]
    return dict(x_p=nskip + pc[:, 0], p=pc[:, -1], x_r=nskip + rt[:, 0], k=rate * rate_scale,
                rel_p=rel_p[-1], rel_r=rel_r[rh.index('Rate') - 1], blocks=blocks)


def band(r, key):
    x = r['x_p'] if key == 'p' else r['x_r']
    return (r['rel_p'] if key == 'p' else r['rel_r']) * np.sqrt(x[-1] / x)


def draw(ax, r, key, c, lab, fmt):
    x = r['x_p'] if key == 'p' else r['x_r']
    y = r[key] if key == 'p' else r['k']
    ok = np.isfinite(y) & (y > 0)
    b = band(r, key)
    rel = r['rel_p'] if key == 'p' else r['rel_r']
    ax.plot(x[ok], y[ok], color=c, lw=1.5, label=f'{lab} (final {y[ok][-1]:{fmt}}, block error {rel:.2f})')
    ax.fill_between(x[ok], (y / (1 + b))[ok], (y * (1 + b))[ok], color=c, alpha=0.15, lw=0)
    return x, y, b


def top(items, xmin, pad):
    t = 0.0
    for x, y, b in items:
        ok = np.isfinite(y) & (x >= xmin * x[-1])
        if ok.any():
            t = max(t, float(np.nanmax((y * (1 + b))[ok])))
    return pad * t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dirs', nargs='+')
    ap.add_argument('--labels', nargs='*')
    ap.add_argument('--out')
    ap.add_argument('--nskip', type=int, default=0)
    ap.add_argument('--rate-unit', default='per time unit of the analysis')
    ap.add_argument('--rate-scale', type=float, nargs='+', default=[1.0], help='one factor, or one per dir')
    ap.add_argument('--xmin', type=float, default=0.3)
    ap.add_argument('--ymax-pad', type=float, default=1.3)
    ap.add_argument('--title', default='production')
    a = ap.parse_args()
    out = a.out or a.dirs[0]
    os.makedirs(out, exist_ok=True)
    labels = a.labels or [os.path.basename(os.path.abspath(os.path.dirname(d))) for d in a.dirs]
    scales = a.rate_scale * len(a.dirs) if len(a.rate_scale) == 1 else a.rate_scale
    runs = [load(d, a.nskip, sc) for d, sc in zip(a.dirs, scales)]

    def linear(key, ylabel, title, fname, fmt):
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        items = [draw(ax, r, key, COLORS[i % 4], labels[i], fmt) for i, r in enumerate(runs)]
        ax.set_ylim(0, top(items, a.xmin, a.ymax_pad))
        ax.set(xlabel='accepted paths', ylabel=ylabel, title=title)
        ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
        ax.grid(color=GRID, lw=0.5)
        ax.legend(fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.16), frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(out, fname), dpi=150)
        plt.close(fig)
        print('wrote', os.path.join(out, fname))

    linear('p', 'P_cross(lambda_B)', f'{a.title}: running P_cross (linear scale, +-1 block error)',
           'production_pcross_linear.png', '.2e')
    linear('k', f'rate ({a.rate_unit})', f'{a.title}: running rate (linear scale, +-1 block error)',
           'production_rate_linear.png', '.3g')

    fig, axs = plt.subplots(1, 3, figsize=(13, 4.4))
    for i, r in enumerate(runs):
        c = COLORS[i % 4]
        for ax, key, fmt in ((axs[0], 'p', '.2e'), (axs[1], 'k', '.3g')):
            x, y, b = draw(ax, r, key, c, labels[i], fmt)
            ok = np.isfinite(y) & (y > 0) & (x >= a.xmin * x[-1])
            ax.set_ylim(y[ok].min() / 3, y[ok].max() * 3) if i == 0 else None
        bl = r['blocks']
        axs[2].plot(bl[:, 0], bl[:, -1], color=c, lw=1.2, label=f"{labels[i]}: plateau {r['rel_p']:.2f}")
        axs[2].axhline(r['rel_p'], color=c, lw=0.8, ls=':')
    axs[0].set(yscale='log', xlabel='accepted paths', ylabel='P_cross(lambda_B)', title='running P_cross, +-1 block error')
    axs[1].set(yscale='log', xlabel='accepted paths', ylabel=f'rate ({a.rate_unit})', title='running rate, +-1 block error')
    axs[2].set(xlabel='block length [paths]', ylabel='relative error of P_cross(lambda_B)', title='block error (inftools)')
    for ax in axs:
        ax.grid(color=GRID, lw=0.5)
        ax.legend(fontsize=6.5, loc='upper center', bbox_to_anchor=(0.5, -0.17), frameon=False)
    fig.suptitle(f'{a.title}: production convergence', fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'production_convergence.png'), dpi=150)
    plt.close(fig)
    print('wrote', os.path.join(out, 'production_convergence.png'))


if __name__ == '__main__':
    main()

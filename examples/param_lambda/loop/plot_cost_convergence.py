"""Convergence of the Z production runs against the MD cost, with and without the initialization of the loop.

    python -m loop.plot_cost_convergence [--out DIR] [--xmin 0.4]

Runs (paths relative to figures_by_potential/_shared/param_lambda/op_loop):
  learned lambda   loop_z_dp_w            state.json (pass 0 + 10 staple passes), production/
  dp2 (workstation) loop_z_dp_w/figures/ws_dp2_production   cost.json (pass 0 + 5 staple passes), error_analysis/
  seed lambda      loop_z/production_seed  initialization = pass 0 (infinit) of loop_z only: it places the seed lambda

Writes  <out>/cost_convergence_with_init.png   x = cumulative MD steps from the start of the loop (pass 0, the staple
                                               passes as ticks, then production); the curve starts where the production does
        <out>/cost_convergence_production.png  x = MD steps of the production only
Panels: running P_cross(lambda_B) and running rate / reference rate, +-1 block error band (as loop.plot_runav_linear).
MD steps of a production run = its saved frames x subcycles (restart.toml tsubcycles); the accepted paths of the
error analysis are converted with MD steps per row. Wall time is not shown: only the passes record it.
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
from loop.plot_runav_linear import _load  # noqa: E402

OP = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'figures_by_potential',
                                   '_shared', 'param_lambda', 'op_loop'))
COLORS = {'learned': '#2a78d6', 'dp2': '#e8a317', 'seed': '#1f9e6e'}   # seed green, not red
INK2, GRID = '#52514e', '#e6e5e1'


def runs():
    j = lambda *p: os.path.join(OP, *p)
    out = []
    st = json.load(open(j('loop_z_dp_w', 'state.json')))
    rj = json.load(open(j('loop_z_dp_w', 'production', 'rates.json')))
    n = sum(1 for line in open(j('loop_z_dp_w', 'production', 'infretis_data.txt')) if not line.startswith('#'))
    out.append(dict(key='learned', label='learned lambda (loop_z_dp_w)', dir=j('loop_z_dp_w', 'production'),
                    pass0=st['pass0']['md_steps'], passes=[p['cost']['md_steps'] for p in st['passes']],
                    prod_md=rj['cost']['md_steps'], n_rows=n))
    cj = json.load(open(j('loop_z_dp_w', 'figures', 'ws_dp2_production', 'cost.json')))
    out.append(dict(key='dp2', label='dp2 production (workstation)', dir=j('loop_z_dp_w', 'figures', 'ws_dp2_production'),
                    pass0=cj['pass0_md_steps'], passes=[p['md_steps'] for p in cj['passes']],
                    prod_md=cj['production_md_steps'], n_rows=cj['production_n_rows']))
    st = json.load(open(j('loop_z', 'state.json')))
    rj = json.load(open(j('loop_z', 'production_seed', 'rates.json')))
    n = sum(1 for line in open(j('loop_z', 'production_seed', 'infretis_data.txt')) if not line.startswith('#'))
    out.append(dict(key='seed', label='seed lambda control (loop_z)', dir=j('loop_z', 'production_seed'),
                    pass0=st['pass0']['md_steps'], passes=[], prod_md=rj['cost']['md_steps'], n_rows=n))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=os.path.join(OP, 'loop_z_dp_w', 'figures', 'cost_convergence'))
    ap.add_argument('--config', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'configs',
                                                     'loop_z_dp.toml'))
    ap.add_argument('--xmin', type=float, default=0.4)
    ap.add_argument('--burn-in', type=float, default=0.1)
    ap.add_argument('--skip', nargs='*', default=[], choices=['learned', 'dp2', 'seed'], help='runs to leave out')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cfg = controller.load_loop_config(a.config)
    spec = cfg['system_spec']
    p_ref = (rates.reference_flux(spec) or {}).get('p_b')
    em = rates.reference_em_factor(spec)
    data = [r for r in runs() if r['key'] not in a.skip]
    ex = None
    for r in data:
        d = _load(r['dir'], a.burn_in)
        r['d'] = d
        ex = ex or (d['rj'].get('exact') or {}).get('rate')
        r['init'] = r['pass0'] + sum(r['passes'])
        mdpp = r['prod_md'] / r['n_rows']
        r['mdpp'] = mdpp
    ref_rate = ex * em

    def figure(with_init, fname):
        fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
        pend = []
        for r in data:
            d, c = r['d'], COLORS[r['key']]
            off = r['init'] if with_init else 0.0
            for ax, x, y, rel, ref in ((axs[0], d['x_p'], d['p'], d['rel_p'], p_ref),
                                        (axs[1], d['x_r'], d['rate'] / ref_rate, d['rel_r'], 1.0)):
                xm = (off + x * r['mdpp']) / 1e6
                ok = np.isfinite(y) & (y > 0)
                band = rel * np.sqrt(x[-1] / x)
                ax.plot(xm[ok], y[ok], color=c, lw=1.5, label=f"{r['label']} (final {y[ok][-1]:.3g})" if ax is axs[0]
                        else r['label'] + f" (final {y[ok][-1]:.2f})")
                ax.fill_between(xm[ok], (y / (1 + band))[ok], (y * (1 + band))[ok], color=c, alpha=0.15, lw=0)
                if with_init and ax is axs[0] or with_init and ax is axs[1]:
                    ax.axvspan(0, r['init'] / 1e6, ymin=0, ymax=0.025 if r['key'] != 'seed' else 0.012, color=c, alpha=0.5, lw=0)
            if with_init:                      # pass ends: clear dashed lines, labelled at the top (infinit = pass 0)
                cum = r['pass0']
                marks = [(cum, 'infinit')] + []
                for i, pm in enumerate(r['passes'], 1):
                    cum += pm
                    marks.append((cum, f'{i}'))
                for j, (xv, tag) in enumerate(marks):
                    for ax in axs:
                        ax.axvline(xv / 1e6, color=c, lw=0.9, ls=(0, (4, 3)), alpha=0.75, zorder=1)
                    pend.append((xv / 1e6, tag, c, r['key']))
        if p_ref:
            axs[0].axhline(p_ref, color=INK2, ls=(0, (5, 3)), lw=1.1, zorder=1)
        axs[1].axhline(1, color=INK2, ls=(0, (5, 3)), lw=1.1, zorder=1)
        for ax in axs:
            later = [np.nanmax(((r['d']['p'] if ax is axs[0] else r['d']['rate'] / ref_rate)
                                * (1 + r['d']['rel_p'] * np.sqrt(r['d']['x_p'][-1] / r['d']['x_p'])))[r['d']['x_p'] >= a.xmin * r['d']['x_p'][-1]])
                     for r in data]
            low = [np.nanmin(np.where(((r['d']['p'] if ax is axs[0] else r['d']['rate'] / ref_rate) > 0),
                                      (r['d']['p'] if ax is axs[0] else r['d']['rate'] / ref_rate), np.nan)[r['d']['x_p'] >= a.xmin * r['d']['x_p'][-1]])
                   for r in data]
            ax.set_yscale('log')
            ax.set_ylim(min(low) / 2, max(later) * 1.6)
            ax.grid(color=GRID, lw=0.5)
            ax.set_xlabel('cumulative MD steps from the start of the loop (millions)' if with_init else 'production MD steps (millions)')
            ax.legend(fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.17), frameon=False)
        for ax, ref, txt in ((axs[0], p_ref, f'reference {p_ref:.2e}' if p_ref else ''), (axs[1], 1.0, 'reference')):
            if ref:
                ax.annotate(txt, xy=(0.0, ref), xycoords=('axes fraction', 'data'), xytext=(4, 3), textcoords='offset points',
                            ha='left', va='bottom', fontsize=6.5, color=INK2, alpha=0.9)
        yfrac = {'learned': 0.99, 'dp2': 0.83, 'seed': 0.67}
        for xv, tag, c, key in pend:
            for ax in axs:
                ax.annotate(tag, xy=(xv, yfrac[key]), xycoords=('data', 'axes fraction'), xytext=(1.5, 0),
                            textcoords='offset points', ha='left', va='top', fontsize=5.5, color=c, rotation=90, alpha=0.9)
        axs[0].set_ylabel('P_cross(lambda_B)')
        axs[1].set_ylabel('rate / reference rate')
        axs[0].set_title('running P_cross, +-1 block error')
        axs[1].set_title('running rate / reference')
        fig.suptitle('loop_z: convergence against MD cost' + (' (pass 0 + passes + production; dashed vertical lines: '
                     'end of infinit and of staple passes 1, 2, ..., bars at the bottom: initialization)' if with_init else ' (production only)'),
                     fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, fname), dpi=150)
        plt.close(fig)
        print('wrote', os.path.join(a.out, fname))

    figure(True, 'cost_convergence_with_init.png')
    figure(False, 'cost_convergence_production.png')
    print(f"{'run':36s} {'init (M)':>9s} {'prod (M)':>9s} {'total (M)':>9s}  MD steps per row")
    for r in data:
        print(f"{r['label']:36s} {r['init'] / 1e6:9.1f} {r['prod_md'] / 1e6:9.1f} {(r['init'] + r['prod_md']) / 1e6:9.1f}  {r['mdpp']:.0f}")


if __name__ == '__main__':
    main()

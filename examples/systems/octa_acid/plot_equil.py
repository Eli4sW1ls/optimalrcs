"""Time-series plots of the octa-acid equilibration and production runs (stability check).

    python plot_equil.py runs/bound runs/unbound [--out figures] [--stride 2]

Per run directory (made by run_equil.sh):
  figures/equil_<name>.png   potential energy, temperature, pressure, density/volume: equilibration stages
                             (nvt -> npt_posre -> npt_free) and production, raw + running mean
Over all runs:
  figures/cvs_prod[_<runs>].png  main CVs of the productions (one column per run; G4 bound+unbound: cvs_prod.png)
CVs are computed with oa_orderp.py from prod.xtc (MDAnalysis) and cached in <run>/cvs_prod_xtc.txt.
Needs gmx on PATH (source GMXRC).
"""
import argparse
import os
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import oa_orderp  # noqa: E402

C1, C2 = '#2a78d6', '#eb6834'          # categorical slots 1, 2
INK, MUTED, GRID = '#222222', '#6b6b6b', '#e4e4e0'
EQ_STAGES = ['nvt', 'npt_posre', 'npt_free']
LAM = {'G4': (0.12, 2.00), 'G5': (0.07, 2.00)}           # current lambda_A, lambda_B per guest


def guest_of(run):
    L = open(os.path.join(run, 'conf.gro')).read().splitlines()
    n = int(L[1])
    return 'G5' if any(a[5:10].strip() == 'MOL' and a[10:15].strip() == 'N1' for a in L[2:2 + n]) else 'G4'

plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED,
                     'ytick.color': MUTED, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False})


def gmx_term(run, stage, term):
    """time [ps], values of one energy term, or None if the term is absent."""
    edr = os.path.join(run, stage + '.edr')
    if not os.path.exists(edr):
        return None
    xvg = os.path.join(run, '_plot_energy.xvg')
    p = subprocess.run(['gmx', 'energy', '-f', edr, '-o', xvg], input=term + '\n\n', text=True,
                       capture_output=True)
    if p.returncode != 0 or not os.path.exists(xvg):
        return None
    with open(xvg) as f:
        legends = [l for l in f if l.startswith('@ s0 legend')]
    a = np.loadtxt(xvg, comments=('#', '@'))
    os.remove(xvg)
    if not legends or term not in legends[0] or a.ndim != 2:
        return None
    return a[:, 0], a[:, 1]


def running_mean(y, w):
    w = max(1, min(int(w), len(y)))
    c = np.cumsum(np.r_[0.0, y])
    m = (c[w:] - c[:-w]) / w
    return np.r_[np.full(w // 2, np.nan), m, np.full(len(y) - len(m) - w // 2, np.nan)]


def trace(ax, t, y, w, color=C1, label=None):
    ax.plot(t, y, color=color, lw=0.5, alpha=0.35)
    ax.plot(t, running_mean(y, w), color=color, lw=1.6, label=label)


def plot_energies(run, name, out):
    terms = [('Potential', 'E$_{pot}$ [kJ/mol]'), ('Temperature', 'T [K]'), ('Pressure', 'P [bar]'),
             ('Density', r'$\rho$ [kg/m$^3$]')]
    fig, axes = plt.subplots(len(terms), 2, figsize=(10, 8), gridspec_kw={'width_ratios': [1, 1.6]},
                             sharex='col')
    bounds, t0 = [], 0.0
    for i, (term, ylab) in enumerate(terms):
        ax = axes[i, 0]
        t0 = 0.0
        bounds, ys = [], []
        for s in EQ_STAGES:
            d = gmx_term(run, s, term)
            if d is not None:
                t, y = d
                dt = np.median(np.diff(t)) if len(t) > 1 else 1.0
                trace(ax, (t - t[0] + t0) / 1000.0, y, 50.0 / dt)
                ys.append(y[(t - t[0]) > 20.0])          # skip the first 20 ps (EM -> MD transient) for the y-range
                t0 += t[-1] - t[0]
            else:
                tpr = os.path.join(run, s + '.log')
                t0 += {'nvt': 100.0, 'npt_posre': 500.0, 'npt_free': 2000.0}[s] if os.path.exists(tpr) else 0.0
            bounds.append(t0 / 1000.0)
        ax.set_ylabel(ylab)
        if ys:
            lo_, hi_ = np.percentile(np.concatenate(ys), [0.1, 99.9])
            ax.set_ylim(lo_ - 0.15 * (hi_ - lo_), hi_ + 0.15 * (hi_ - lo_))
        ax2 = axes[i, 1]
        d = gmx_term(run, 'prod', term)
        if d is not None:
            t, y = d
            dt = np.median(np.diff(t))
            trace(ax2, t / 1000.0, y, 1000.0 / dt)
            m, sd = y.mean(), y.std()
            k = len(y) // 2
            drift = np.polyfit(t / 1000.0, y, 1)[0]
            ax2.text(0.99, 0.95, f'mean {m:.5g} ± {sd:.3g} (sd)   2nd half {y[k:].mean():.5g}   '
                     f'drift {drift:+.3g} /ns', transform=ax2.transAxes, ha='right', va='top', fontsize=7.5,
                     color=INK)
        else:
            ax2.text(0.5, 0.5, 'NVT production: constant volume', transform=ax2.transAxes, ha='center',
                     va='center', color=MUTED)
            ax2.set_yticks([])
            ax2.grid(False)
    for ax in axes[:, 0]:
        lo = 0.0
        for k, (b, s) in enumerate(zip(bounds, EQ_STAGES)):
            if k % 2 == 0:
                ax.axvspan(lo, b, color='#f3f3f0', zorder=0, lw=0)
            lo = b
            ax.axvline(b, color=MUTED, lw=0.6, ls=':')
    lo = 0.0
    for b, s in zip(bounds, ['1', '2', '3']):
        axes[0, 0].text((lo + b) / 2, 1.02, s, transform=axes[0, 0].get_xaxis_transform(), ha='center',
                        va='bottom', fontsize=7.5, color=MUTED)
        lo = b
    start = os.path.join(run, 'nvt_start.txt')
    if os.path.exists(start):
        ts = float(open(start).read().split('at ')[1].split(' ps')[0])
        x = (bounds[1] * 1000.0 + ts) / 1000.0
        for ax in axes[:, 0]:
            ax.axvline(x, color=C2, lw=1.0)
        axes[-1, 0].annotate('prod. start frame', (x, 0.05), xycoords=('data', 'axes fraction'),
                             xytext=(-4, 0), textcoords='offset points', ha='right', fontsize=7.5, color=INK)
    axes[-1, 0].set_xlabel('equilibration time [ns]\n1 NVT restr. 0.1 ns · 2 NPT restr. 0.5 ns · 3 NPT free 2 ns')
    axes[-1, 1].set_xlabel('production time [ns]  (NVT, 300 K)')
    axes[0, 0].set_title('Equilibration', loc='left', fontsize=10, pad=16)
    axes[0, 1].set_title('Production', loc='left', fontsize=10, pad=16)
    fig.suptitle(f'OAH–{guest_of(run)}, {name} start: energy time series (thin: raw; thick: running mean '
                 f'50 ps equil. / 1 ns prod.)', fontsize=10.5, x=0.01, ha='left')
    fig.tight_layout()
    path = os.path.join(out, f'equil_{name}.png')
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def prod_cvs(run, stride):
    cache = os.path.join(run, 'cvs_prod_xtc.txt')
    xtc = os.path.join(run, 'prod.xtc')
    if not os.path.exists(cache) or os.path.getmtime(cache) < os.path.getmtime(xtc):
        X, names = oa_orderp.evaluate(os.path.join(run, 'conf.gro'), [xtc], os.path.join(run, 'conf_template.pdb'),
                                      stride=stride, names=True)
        np.savetxt(cache, X, header='time_ps ' + ' '.join(names), fmt='%.5g')
    names = open(cache).readline().split()[1:]
    a = np.loadtxt(cache)
    return {n: a[:, i] for i, n in enumerate(names)}


def plot_cvs(runs, out, stride):
    rows = [('d_site', [('d_site', None)], r'$d_{site}$ = $\lambda$ [nm]'),
            ('n_contact', [('n_contact', None)], 'guest–host contacts'),
            ('water', [('n_deep', 'n_deep'), ('n_bowl', 'n_bowl')], 'waters in cavity'),
            ('orient', [('cos_br', None)], r'cos$\theta_{Br}$ (G4) / cos$\theta_{head}$ (G5)'),
            ('host_rmsd', [('host_rmsd', None)], 'host RMSD [nm]'),
            ('rim', [('rim_d1', 'rim_d1'), ('rim_d2', 'rim_d2')], 'portal diameter [nm]')]
    fig, axes = plt.subplots(len(rows), len(runs), figsize=(5.2 * len(runs), 10), sharex=True, squeeze=False)
    stats = {}
    for j, (run, name) in enumerate(runs):
        cv = prod_cvs(run, stride)
        t = cv['time_ps'] / 1000.0
        dt = np.median(np.diff(cv['time_ps']))
        w = 500.0 / dt                                   # 0.5 ns running mean
        stats[name] = cv
        for i, (key, series, ylab) in enumerate(rows):
            ax = axes[i, j]
            if key == 'orient' and 'cos_br' not in cv:
                series = [('cos_head', None)]
            for k, (n, lab) in enumerate(series):
                trace(ax, t, cv[n], w, color=(C1, C2)[k], label=lab)
            if key == 'd_site':
                LAM_A, LAM_B = LAM[guest_of(run)]
                ax.axhline(LAM_A, color=INK, lw=0.8, ls='--')
                ax.text(t[-1], LAM_A, r' $\lambda_A$', va='center', fontsize=8, color=INK, clip_on=False)
                if cv['d_site'].max() > 0.6 * LAM_B:
                    ax.axhline(LAM_B, color=INK, lw=0.8, ls='--')
                    ax.text(t[-1], LAM_B, r' $\lambda_B$', va='center', fontsize=8, color=INK, clip_on=False)
            if len(series) > 1:
                ax.legend(loc='upper left', fontsize=7.5, ncol=2)
            if j == 0:
                ax.set_ylabel(ylab)
        axes[0, j].set_title(f'{name} start', loc='left', fontsize=10)
        axes[-1, j].set_xlabel('production time [ns]')
    fig.suptitle(f'OAH–{"/".join(sorted({guest_of(r) for r, _ in runs}))} production CVs (every {dt:g} ps; thick: 0.5 ns running mean)', fontsize=10.5,
                 x=0.01, ha='left')
    fig.tight_layout()
    tag = '' if [n for _, n in runs] == ['bound', 'unbound'] else '_' + '_'.join(n for _, n in runs)
    path = os.path.join(out, f'cvs_prod{tag}.png')
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--out', default=os.path.join(HERE, 'figures'))
    ap.add_argument('--stride', type=int, default=2, help='xtc frame stride for the CVs (prod xtc: 5 ps)')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runs = [(r, os.path.basename(os.path.normpath(r))) for r in a.runs]
    for r, n in runs:
        print(plot_energies(r, n, a.out))
    path, stats = plot_cvs(runs, a.out, a.stride)
    runs_ = [(n, r) for r, n in runs]
    print(path)
    for n, cv in stats.items():
        d = cv['d_site']
        q = np.percentile(d, [50, 90, 99, 99.5, 99.9])
        print(f'{n}: d_site p50/90/99/99.5/99.9 = ' + ' / '.join(f'{x:.3f}' for x in q) +
              f'  max {d.max():.3f}  frac>lambda_A {np.mean(d > LAM[guest_of(dict(runs_)[n])][0]):.4f}  '
              f'n_deep>0.5 {np.mean(cv["n_deep"] > 0.5):.3f}  n_contact min {cv["n_contact"].min():.1f}  '
              f'host_rmsd max {cv["host_rmsd"].max():.3f}')


if __name__ == '__main__':
    main()

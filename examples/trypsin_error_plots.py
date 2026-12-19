"""Plots of an `inft error_analysis_staple <dir> ... --wham` analysis of a StapleTIS run (trypsin-benzamidine).

    python trypsin_error_plots.py <analysis dir> [--tag 500] [--nskip 9000] [--out DIR] [--xmin 0.3] [--ymax-pad 1.3]
                                  [--ps-per-time 1]

<analysis dir> holds the files of the analysis: pcross_runav.txt, rate_runav.txt, wham_pcross_runav.txt,
wham_rate_runav.txt, wham_pcurve_<tag>.txt, wham_profile_<tag>.txt and the *_block_errors_<tag>.txt files.

Writes (default out: <analysis dir>/plots):
  pcross_profile.png       final P_cross at each interface, MSM and RPE (log), with the continuous RPE curve
  pcross_runav_linear.png  running P_cross(lambda_B), MSM and RPE, linear scale, +-1 relative error band
  rate_runav_linear.png    running rate (1 / MFPT_AB), MSM and RPE, linear scale
  flux_runav.png           running flux out of A
  fes_committor.png        RPE free energy F(lambda) and committor q(lambda) along lambda with errors

Errors: the "Avg rel error" row of the block-error files (mean over block lengths) is used as relative error of the
last estimate, scaled by sqrt(N_final / N) back in time. The x axis is accepted paths, `--nskip` added back.
The rate is 1 / MFPT_AB because the Rate column of the runav files is printed with 10 decimals and rounds to zero.
Time unit: the one of the flux in infretis_data (frames x timestep as given to the analysis), times `--ps-per-time`.
"""
import argparse
import os
import re

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

C_MSM, C_RPE, INK2, GRID = '#2a78d6', '#e8a317', '#52514e', '#e6e5e1'


_NUM = re.compile(r'[-+]?\d+\.\d{10}|[-+]?nan|[-+]?inf')


def read_runav(path):
    """Header and array of a runav file. Huge values print without a space between columns (%.10f), so every
    number is taken as an integer part, a point and exactly 10 decimals."""
    with open(path) as f:
        head = f.readline().split()
        rows = []
        for line in f:
            m = line.split(None, 1)
            if not m:
                continue
            vals = [float(v) for v in _NUM.findall(m[1] if len(m) > 1 else '')]
            rows.append([float(m[0])] + vals)
    n = len(head)
    rows = [r for r in rows if len(r) == n]
    return head, np.array(rows)


def avg_rel_error(path):
    with open(path) as f:
        for line in f:
            if line.startswith('# Avg rel error'):
                return np.array(line.split('error')[1].split(), dtype=float)
    raise ValueError(f'no Avg rel error row in {path}')


def best_estimate(path):
    with open(path) as f:
        for line in f:
            if line.startswith('# Best estimate'):
                return np.array(line.split('estimate')[1].split(), dtype=float)
    raise ValueError(f'no Best estimate row in {path}')


def interfaces_from_toml(path):
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib
    with open(path, 'rb') as f:
        return np.array(tomllib.load(f)['simulation']['interfaces'], dtype=float)


def clip_top(xs, ys, bands, xmin, pad):
    top = 0.0
    for x, y, b in zip(xs, ys, bands):
        ok = np.isfinite(y) & (x >= xmin * x[-1])
        if ok.any():
            top = max(top, float(np.nanmax((y * (1 + b))[ok])))
    return pad * top


def line_with_band(ax, x, y, rel, color, label):
    ok = np.isfinite(y) & (y > 0)
    band = rel * np.sqrt(x[-1] / x)
    ax.plot(x[ok], y[ok], color=color, lw=1.5, label=f'{label} (final {y[ok][-1]:.3g}, rel. err. {rel:.2f})')
    ax.fill_between(x[ok], (y / (1 + band))[ok], (y * (1 + band))[ok], color=color, alpha=0.15, lw=0)
    return band


def finish(fig, ax, path, title, xlabel, ylabel):
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    ax.grid(color=GRID, lw=0.5)
    ax.legend(fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.16), frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print('wrote', path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dir')
    ap.add_argument('--tag', default='500')
    ap.add_argument('--nskip', type=int, default=9000)
    ap.add_argument('--out')
    ap.add_argument('--xmin', type=float, default=0.3, help='start-up fraction ignored for the y limit')
    ap.add_argument('--ymax-pad', type=float, default=1.3)
    ap.add_argument('--ps-per-time', type=float, default=1.0, help='multiply the time unit of the analysis to ps')
    ap.add_argument('--frame-ps', type=float, default=0.1, help='ps per frame (timestep x subcycles) for the s^-1 rate')
    ap.add_argument('--msm-yscale', choices=['log', 'linear'], default='log', help='y scale of msm_pcross_rate_runav.png')
    ap.add_argument('--center-pad', type=float, default=1.15, help='y top = this x the max of the later curve')
    ap.add_argument('--title', default='trypsin-benzamidine StapleTIS')
    a = ap.parse_args()
    d, t = a.dir, a.tag
    out = a.out or os.path.join(d, 'plots')
    os.makedirs(out, exist_ok=True)
    P = lambda n: os.path.join(d, n)

    hp, pc = read_runav(P('pcross_runav.txt'))
    hw, pw = read_runav(P('wham_pcross_runav.txt'))
    hr, rt = read_runav(P('rate_runav.txt'))
    hrw, rw = read_runav(P('wham_rate_runav.txt'))
    xp, xw, xr, xrw = (a.nskip + z[:, 0] for z in (pc, pw, rt, rw))
    n_int = pc.shape[1] - 1
    toml = P('infretis.toml')
    lam = interfaces_from_toml(toml)[:n_int] if os.path.isfile(toml) else np.arange(n_int, dtype=float)
    rel_pc = avg_rel_error(P(f'pcross_block_errors_{t}.txt'))
    rel_pw = avg_rel_error(P(f'wham_pcross_block_errors_{t}.txt'))
    rel_r = avg_rel_error(P(f'rate_block_errors_{t}.txt'))
    rel_rw = avg_rel_error(P(f'wham_rate_block_errors_{t}.txt'))
    fin_pc, fin_pw = pc[-1, 1:], pw[-1, 1:]

    # 1. profile
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw=dict(width_ratios=[1.2, 1]))
    ok = fin_pc > 1e-9      # the files print 10 decimals: smaller values are quantised
    ax.errorbar(lam[ok], fin_pc[ok], yerr=(fin_pc * rel_pc)[ok], fmt='o-', ms=3.5, color=C_MSM, lw=1, capsize=2,
                label='MSM (iSTAR)')
    ok = fin_pw > 1e-9
    ax.errorbar(lam[ok] + 0.01 * (lam[-1] - lam[0]) / n_int, fin_pw[ok], yerr=(fin_pw * rel_pw)[ok], fmt='s-', ms=3,
                color=C_RPE, lw=1, capsize=2, label='RPE (WHAM over hop classes)')
    ax.set_yscale('log')
    ax.set(xlabel='interface lambda', ylabel='P_cross(lambda_k | lambda_0)', title='crossing probability at the interfaces')
    ax.grid(color=GRID, lw=0.5)
    ax.legend(fontsize=8)
    cur = np.genfromtxt(P(f'wham_pcurve_{t}.txt'))
    lc, pa, ra = cur[:, 0], cur[:, 1], cur[:, 2]
    ok = pa > 0
    ax2.plot(lc[ok], pa[ok], color=C_RPE, lw=1.5, label='continuous P_A(lambda) (RPE)')
    ax2.fill_between(lc[ok], (pa / (1 + ra))[ok], (pa * (1 + ra))[ok], color=C_RPE, alpha=0.2, lw=0)
    ax2.set_yscale('log')
    ax2.set(xlabel='lambda', ylabel='P_A(lambda)', title='continuous P_A with relative error band')
    ax2.grid(color=GRID, lw=0.5)
    ax2.legend(fontsize=8)
    fig.suptitle(f'{a.title}: crossing probability profile ({int(xp[-1])} accepted paths)', y=1.0)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'pcross_profile.png'), dpi=150)
    plt.close(fig)
    print('wrote', os.path.join(out, 'pcross_profile.png'))

    # 2. running P_cross(lambda_B), from the MFPT and the flux (see below)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    xs, ys, bs = [], [], []
    # P_cross(lambda_B) is ~1e-12 and the runav files print 10 decimals, so it is rebuilt as 1 / (MFPT_AB x flux)
    for x, z, h, rel, c, lab in ((xr, rt, hr, rel_r[hr.index('Rate') - 1], C_MSM, 'MSM (iSTAR)'),
                                 (xrw, rw, hrw, rel_rw[hrw.index('Rate') - 1], C_RPE, 'RPE')):
        with np.errstate(divide='ignore', invalid='ignore'):
            y = 1.0 / (z[:, h.index('MFPT_AB')] * z[:, h.index('Flux')])
        bs.append(line_with_band(ax, x, y, rel, c, lab))
        xs.append(x); ys.append(y)
    ax.set_ylim(0, clip_top(xs, ys, bs, a.xmin, a.ymax_pad))
    ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
    finish(fig, ax, os.path.join(out, 'pcross_runav_linear.png'), f'{a.title}: running P_cross(lambda_B), linear scale',
           'accepted paths', f'P_cross(lambda_{n_int - 1})')

    # 3. running rate = 1 / MFPT_AB
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    xs, ys, bs = [], [], []
    for x, z, h, rel, c, lab in ((xr, rt, hr, rel_r[hr.index('Rate') - 1], C_MSM, 'MSM (iSTAR)'),
                                 (xrw, rw, hrw, rel_rw[hrw.index('Rate') - 1], C_RPE, 'RPE')):
        with np.errstate(divide='ignore', invalid='ignore'):
            y = 1.0 / (z[:, h.index('MFPT_AB')] * a.ps_per_time)
        bs.append(line_with_band(ax, x, y, rel, c, lab))
        xs.append(x); ys.append(y)
    ax.set_ylim(0, clip_top(xs, ys, bs, a.xmin, a.ymax_pad))
    ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
    finish(fig, ax, os.path.join(out, 'rate_runav_linear.png'), f'{a.title}: running rate 1/MFPT_AB, linear scale',
           'accepted paths', 'rate per time unit' if a.ps_per_time == 1 else 'rate per ps')

    # 3b. MSM only: P_cross(lambda_B) and rate in s^-1, one figure, y range widened so the curve sits near the middle
    with np.errstate(divide='ignore', invalid='ignore'):
        mfpt = rt[:, hr.index('MFPT_AB')]
        p_b = 1.0 / (mfpt * rt[:, hr.index('Flux')])
        k_s = 1.0 / (mfpt * a.frame_ps * 1e-12)          # MFPT is in frames
    fig, axs = plt.subplots(2, 1, figsize=(7.5, 7.2), sharex=True)
    for ax_, y, rel, lab, ylab in ((axs[0], p_b, rel_r[hr.index('Rate') - 1], 'MSM (iSTAR)', f'P_cross(lambda_{n_int - 1})'),
                                   (axs[1], k_s, rel_r[hr.index('Rate') - 1], 'MSM (iSTAR)', 'rate (s$^{-1}$)')):
        band = line_with_band(ax_, xr, y, rel, C_MSM, lab)
        if a.msm_yscale == 'log':
            later = np.isfinite(y) & (y > 0) & (xr >= a.xmin * xr[-1])
            ax_.set_yscale('log')
            ax_.set_ylim(y[later].min() / 2, y[later].max() * (1 + band[later][np.argmax(y[later])]) * 2)
        else:
            ax_.set_ylim(0, clip_top([xr], [y], [band], a.xmin, a.center_pad))
            if ylab.startswith('P_'):
                ax_.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
        ax_.set_ylabel(ylab)
        ax_.grid(color=GRID, lw=0.5)
        ax_.legend(fontsize=8, loc='upper left', frameon=False)
    axs[0].set_title(f'{a.title}: running P_cross and rate, MSM only, {a.msm_yscale} scale\n(rate = 1/MFPT_AB, {a.frame_ps:g} ps per frame)', fontsize=9)
    axs[1].set_xlabel('accepted paths')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'msm_pcross_rate_runav.png'), dpi=150)
    plt.close(fig)
    print('wrote', os.path.join(out, 'msm_pcross_rate_runav.png'))

    # 4. flux
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for x, z, h, rel, c, lab in ((xr, rt, hr, rel_r[hr.index('Flux') - 1], C_MSM, 'MSM (iSTAR)'),
                                 (xrw, rw, hrw, rel_rw[hrw.index('Flux') - 1], C_RPE, 'RPE')):
        line_with_band(ax, x, z[:, h.index('Flux')] / a.ps_per_time, rel, c, lab)
    ax.set_ylim(bottom=0)
    finish(fig, ax, os.path.join(out, 'flux_runav.png'), f'{a.title}: running flux out of A', 'accepted paths',
           'flux per time unit' if a.ps_per_time == 1 else 'flux per ps')

    # 5. free energy and committor
    prof = np.genfromtxt(P(f'wham_profile_{t}.txt'))
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    ax.errorbar(prof[:, 0], prof[:, 1], yerr=prof[:, 2], fmt='o-', ms=3, color=C_RPE, lw=1, capsize=2)
    ax.set(xlabel='lambda', ylabel='F_A(lambda) (kT)', title='A-conditional free energy (RPE)')
    ax.grid(color=GRID, lw=0.5)
    ok = prof[:, 3] > 0
    ax2.errorbar(prof[ok, 0], prof[ok, 3], yerr=prof[ok, 4], fmt='o-', ms=3, color=C_RPE, lw=1, capsize=2)
    ax2.set_yscale('log')
    ax2.set(xlabel='lambda', ylabel='committor_A(lambda)', title='A-conditional committor (RPE), log scale')
    ax2.grid(color=GRID, lw=0.5)
    fig.suptitle(f'{a.title}: RPE free energy and committor along lambda', y=1.0)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'fes_committor.png'), dpi=150)
    plt.close(fig)
    print('wrote', os.path.join(out, 'fes_committor.png'))


if __name__ == '__main__':
    main()

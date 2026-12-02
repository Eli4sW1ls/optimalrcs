"""Analysis figures of the c-Src / dasatinib equilibration + production run.

    ~/anaconda3/envs/test/bin/python plot_trajectory.py [runs/equil1] [--out figures]

Needs in the run directory: em.gro (minimized crystal = reference), prod.gro, npt/relax/prod.xtc, the whole-molecule
files for the RMSF (gmx trjconv -pbc mol -center: prod_protlig.xtc + protlig.gro [Protein_LIG], em_whole.gro) and
the CV tables
written by `src_orderp.py eval ... --ref em.gro`:
    cvs_npt_refxtal.txt  cvs_relax_refxtal.txt  cvs_prod_refxtal.txt
Trajectory-derived arrays (bridging-water distances, RMSF) are cached in <run>/traj_analysis.npz.

Figures (PNG, 200 dpi):
    src_timeseries.png    CVs over 1 ns restrained NPT + 2 ns free NPT + 20 ns production (time 0 = production start)
    src_water_bridge.png  the T338 bridging water, CV distributions with crystal values and lambda_A, autocorrelations
    src_rmsf.png          per-residue C-alpha RMSF and mean deviation from the crystal, regions and built loops marked
"""
import argparse
import os

import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
# categorical slots (fixed order) + text/grid tokens
C = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
INK, INK2, MUTED, GRID, SURF = '#0b0b0b', '#52514e', '#8a8984', '#e4e3df', '#fcfcfb'
STAGES = [('npt', 'restrained NPT', -3.0, 0.010), ('relax', 'free NPT', -2.0, 0.010), ('prod', 'production', 0.0, 0.010)]
CRYSTAL = dict(d=0.290, d_T338=0.309, d_M341_N=None, d_M341_O=None)      # 3G5D chain B, nm (d from the report)
LAMBDA_A = 0.36
BUILT = [(277, 279), (299, 301), (411, 423)]
REGIONS = [('P-loop', 273, 281), ('αC', 304, 318), ('hinge', 338, 344), ('A-loop', 404, 432)]
WATER_RESID = 13824            # the bridging water found in the analysis (gmx solvate placed it next to T338)

plt.rcParams.update({
    'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.spines.top': False,
    'axes.spines.right': False, 'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF,
    'legend.frameon': False, 'axes.titlesize': 9.5, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
    'lines.linewidth': 1.4})


def load_cvs(run):
    parts = []
    for name, _, t0, _ in STAGES:
        f = os.path.join(run, f'cvs_{name}_refxtal.txt')
        names = open(f).readline().split()[1:]
        a = np.loadtxt(f)
        t = t0 + a[:, 0] / 1000.0
        if name != 'prod':
            t = t0 + (a[:, 0] - a[0, 0]) / 1000.0
        parts.append((name, t, {n: a[:, i] for i, n in enumerate(names)}))
    t = np.concatenate([p[1] for p in parts])
    cv = {n: np.concatenate([p[2][n] for p in parts]) for n in parts[0][2]}
    stage = np.concatenate([[p[0]] * len(p[1]) for p in parts])
    return t, cv, stage


def traj_arrays(run):
    cache = os.path.join(run, 'traj_analysis.npz')
    if os.path.exists(cache):
        return dict(np.load(cache))
    import MDAnalysis as mda
    from MDAnalysis.analysis import align
    from MDAnalysis.lib.distances import distance_array
    out = {}
    # bridging water distances over all stages
    tt, dog, dn2, dmin_og, nbridge = [], [], [], [], []
    for name, _, t0, dt in STAGES:
        u = mda.Universe(os.path.join(run, 'prod.gro'), os.path.join(run, f'{name}.xtc'))
        og = u.select_atoms('resname THR and resid 338 and name OG1')
        n2 = u.select_atoms('resname LIG and name N2')
        w = u.select_atoms(f'resname SOL and resid {WATER_RESID} and name OW')
        ow = u.select_atoms('resname SOL and name OW')
        for i, ts in enumerate(u.trajectory):
            tt.append(t0 + i * dt)
            a = distance_array(og.positions, ow.positions, box=ts.dimensions)[0] / 10
            b = distance_array(n2.positions, ow.positions, box=ts.dimensions)[0] / 10
            dog.append(a[ow.indices == w.indices[0]][0])
            dn2.append(b[ow.indices == w.indices[0]][0])
            dmin_og.append(a.min())
            nbridge.append(int(((a < 0.35) & (b < 0.35)).sum()))
    out.update(t_w=np.array(tt), d_og_w=np.array(dog), d_n2_w=np.array(dn2), dmin_og=np.array(dmin_og),
               n_bridge=np.array(nbridge))
    # RMSF + mean deviation from the crystal (production, core-CA fit on em.gro)
    # whole molecules needed: prod_protlig.xtc / protlig.gro / em_whole.gro from gmx trjconv -pbc mol -center
    ref = mda.Universe(os.path.join(run, 'em_whole.gro'))
    u = mda.Universe(os.path.join(run, 'protlig.gro'), os.path.join(run, 'prod_protlig.xtc'))
    noncore = '(resid 258:266 or resid 273:281 or resid 296:318 or resid 404:432 or resid 520:533)'
    core = f'protein and name CA and not {noncore}'
    ca, ca_ref = u.select_atoms('protein and name CA'), ref.select_atoms('protein and name CA')
    xyz = []
    for ts in u.trajectory:
        align.alignto(u, ref, select=core, weights=None)
        xyz.append(ca.positions.copy())
    xyz = np.array(xyz) / 10
    mean = xyz.mean(0)
    out['resid'] = ca.resids
    out['rmsf'] = np.sqrt(((xyz - mean) ** 2).sum(-1).mean(0))
    out['dev'] = np.linalg.norm(mean - ca_ref.positions / 10, axis=1)
    np.savez(cache, **out)
    return out


def shade_stages(ax, label=False):
    ax.axvspan(-3, -2, color='#f0efec', lw=0, zorder=0)
    ax.axvspan(-2, 0, color='#f6f5f2', lw=0, zorder=0)
    ax.axvline(0, color=MUTED, lw=0.8, zorder=1)
    if label:
        y = ax.get_ylim()[0]
        for x, s in [(-2.5, 'restr.'), (-1.0, 'free'), (0.15, 'production →')]:
            ax.text(x, y, s, ha='center' if x < 0 else 'left', va='bottom', color=INK2, fontsize=7.5)


def run_mean(x, n):
    k = np.ones(n) / n
    return np.convolve(np.pad(x, (n // 2, n - 1 - n // 2), mode='edge'), k, mode='valid')


def series(ax, t, y, color, label, n=21, raw=True):
    if raw:
        ax.plot(t, y, color=color, lw=0.5, alpha=0.30)
    ax.plot(t, run_mean(y, n), color=color, lw=1.6, label=label)


def end_label(ax, t, y, color, text, n=21, dy=0.0):
    ax.annotate(text, (t[-1], run_mean(y, n)[-1] + dy), xytext=(4, 0), textcoords='offset points',
                color=INK, fontsize=8, va='center')


def fig_timeseries(t, cv, out):
    fig, axs = plt.subplots(5, 1, figsize=(7.2, 9.6), sharex=True, constrained_layout=True)
    # a  binding / hinge
    ax = axs[0]
    for y, c, lab in [(cv['d'], C[0], '$d$ (hinge M341 N,O – lig N,N1)'), (cv['d_M341_N'], C[1], 'M341 N – lig N1'),
                      (cv['d_M341_O'], C[2], 'M341 O – lig N')]:
        series(ax, t, y, c, lab)
    ax.axhline(LAMBDA_A, color=INK2, lw=0.9, ls=(0, (4, 3)))
    ax.text(-2.95, LAMBDA_A + 0.004, f'$\\lambda_A$ = {LAMBDA_A}', color=INK2, fontsize=8, va='bottom')
    ax.set_ylabel('distance (nm)')
    ax.set_title('a  Ligand position and hinge H-bonds')
    ax.legend(loc='upper right', ncol=3, fontsize=7.5)
    ax.set_ylim(0.25, 0.47)
    # b  gatekeeper and E339
    ax = axs[1]
    series(ax, t, cv['d_T338'], C[0], 'T338 OG1 – lig N2')
    series(ax, t, cv['d_E339'], C[1], 'E339 O – ligand (min)')
    ax.axhline(CRYSTAL['d_T338'], color=C[0], lw=0.9, ls=(0, (1, 2)))
    ax.text(-2.95, CRYSTAL['d_T338'] - 0.006, 'crystal T338–N2', color=INK2, fontsize=8, va='top')
    ax.set_ylabel('distance (nm)')
    ax.set_title('b  Gatekeeper T338 H-bond (Tiwary state 2→3) and E339 contact')
    ax.legend(loc='upper right', ncol=2, fontsize=7.5)
    # c  waters
    ax = axs[2]
    series(ax, t, cv['w_T338'], C[0], 'waters at T338 OG1 ($w_{T338}$)')
    series(ax, t, cv['w_KE'], C[1], 'waters at K295–E310 ($w_{KE}$)')
    ax.set_ylabel('water count')
    ax.set_title('c  Site waters')
    ax.legend(loc='upper right', ncol=2, fontsize=7.5)
    # d  salt bridge + aC
    ax = axs[3]
    series(ax, t, cv['d_KE'], C[0], 'K295 NZ – E310 (salt bridge)')
    ax.set_ylabel('distance (nm)')
    ax.set_title('d  K295–E310 salt bridge (Tiwary state 1→2)')
    ax.legend(loc='upper right', fontsize=7.5)
    # e  RMSDs vs crystal
    ax = axs[4]
    for y, c, lab in [(cv['lig_rmsd'], C[0], 'ligand'), (cv['rmsd_aC'], C[1], 'αC'),
                      (cv['rmsd_Ploop'], C[2], 'P-loop'), (cv['rmsd_Aloop'], C[3], 'A-loop (13 of 29 res. built)')]:
        series(ax, t, y, c, lab, n=51)
    ax.set_ylabel('RMSD vs crystal (nm)')
    ax.set_title('e  RMSD vs crystal after core-Cα fit')
    ax.legend(loc='upper left', ncol=4, fontsize=7.5)
    ax.set_xlabel('time (ns), 0 = start of production')
    for i, ax in enumerate(axs):
        shade_stages(ax, label=(i == 0))
    axs[-1].set_xlim(-3, 20)
    fig.suptitle('c-Src–dasatinib bound basin (amber99sb-ildn / GAFF2 / TIP3P); thin = raw, thick = running mean',
                 fontsize=9.5, color=INK, x=0.01, ha='left')
    fig.savefig(os.path.join(out, 'src_timeseries.png'), dpi=200)
    plt.close(fig)


def acf(x, nmax):
    x = x - x.mean()
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    a = np.fft.irfft(f * np.conj(f))[:n] / (np.arange(n, 0, -1))
    return a[:nmax] / a[0]


def fig_water(t, cv, stage, tw, out):
    fig = plt.figure(figsize=(7.2, 6.4), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1])
    # a  the bridging water
    ax = fig.add_subplot(gs[0, :])
    series(ax, tw['t_w'], tw['d_og_w'], C[0], f'water {WATER_RESID} – T338 OG1', n=11)
    series(ax, tw['t_w'], tw['d_n2_w'], C[1], f'water {WATER_RESID} – lig N2', n=11)
    ax.axhline(0.35, color=INK2, lw=0.9, ls=(0, (4, 3)))
    ax.text(19.9, 0.36, 'H-bond cutoff 0.35 nm', color=INK2, fontsize=8, ha='right', va='bottom')
    prod = tw['t_w'] >= 0
    occ = ((tw['d_og_w'] < 0.35) & (tw['d_n2_w'] < 0.35))[prod].mean()
    ax.text(10, 0.62, f'bridges OG1 and N2 in {occ:.0%} of production frames; never exchanges',
            color=INK, fontsize=8.5, ha='center')
    ax.set_ylim(0.2, 0.7)
    ax.set_xlim(-3, 20)
    shade_stages(ax, label=True)
    ax.set_ylabel('distance (nm)')
    ax.set_xlabel('time (ns), 0 = start of production')
    ax.set_title('a  A water enters the gatekeeper H-bond during the free relax and stays')
    ax.legend(loc='upper left', ncol=2, fontsize=7.5)
    p = stage == 'prod'
    # b  d histogram
    ax = fig.add_subplot(gs[1, 0])
    ax.hist(cv['d'][p], bins=np.arange(0.26, 0.42, 0.005), color=C[0], edgecolor=SURF, linewidth=0.6)
    ax.axvline(LAMBDA_A, color=INK2, lw=0.9, ls=(0, (4, 3)))
    ax.text(LAMBDA_A + 0.003, ax.get_ylim()[1] * 0.9, f'$\\lambda_A$\n{LAMBDA_A}', color=INK2, fontsize=8, va='top')
    ax.axvline(CRYSTAL['d'], color=INK, lw=0.9, ls=(0, (1, 2)))
    ax.text(CRYSTAL['d'] - 0.003, ax.get_ylim()[1] * 0.97, 'crystal', color=INK2, fontsize=8, ha='right', va='top',
            rotation=90)
    ax.set_xlabel('$d$ (nm)')
    ax.set_ylabel('frames')
    ax.set_title('b  $d$, production')
    # c  d_T338 histogram
    ax = fig.add_subplot(gs[1, 1])
    ax.hist(cv['d_T338'][p], bins=np.arange(0.28, 0.56, 0.01), color=C[0], edgecolor=SURF, linewidth=0.6)
    ax.axvline(CRYSTAL['d_T338'], color=INK, lw=0.9, ls=(0, (1, 2)))
    ax.text(CRYSTAL['d_T338'] + 0.004, ax.get_ylim()[1] * 0.92, 'crystal', color=INK2, fontsize=8, va='top')
    ax.set_xlabel('T338 OG1 – lig N2 (nm)')
    ax.set_title('c  one broad peak')
    # d  autocorrelation
    ax = fig.add_subplot(gs[1, 2])
    lag = np.arange(400) * 0.010
    for n, c, lab in [('d_T338', C[0], 'T338–N2'), ('d_KE', C[1], 'K295–E310'),
                      ('rmsd_Ploop', C[2], 'P-loop'), ('rmsd_Aloop', C[3], 'A-loop')]:
        ax.plot(lag, acf(cv[n][p], 400), color=c, label=lab)
    ax.axhline(np.exp(-1), color=INK2, lw=0.8, ls=(0, (4, 3)))
    ax.text(3.95, np.exp(-1) + 0.02, '1/e', color=INK2, fontsize=8, ha='right')
    ax.set_xlabel('lag (ns)')
    ax.set_ylabel('autocorrelation')
    ax.set_ylim(-0.3, 1.0)
    ax.set_title('d  correlation times')
    ax.legend(loc='upper right', fontsize=7.5)
    fig.savefig(os.path.join(out, 'src_water_bridge.png'), dpi=200)
    plt.close(fig)


def fig_rmsf(tw, out):
    r, rmsf, dev = tw['resid'], tw['rmsf'], tw['dev']
    fig, axs = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True, constrained_layout=True)
    for ax, y, lab in [(axs[0], rmsf, 'Cα RMSF (nm)'), (axs[1], dev, 'mean Cα deviation\nfrom crystal (nm)')]:
        for a, b in BUILT:
            ax.axvspan(a - 0.5, b + 0.5, color=C[3], alpha=0.22, lw=0, zorder=0)
        ax.plot(r, y, color=C[0], lw=1.3)
        ax.set_ylabel(lab)
        ax.set_ylim(0, y.max() * 1.3)
    ax = axs[0]
    for name, a, b in REGIONS:
        ax.annotate('', (a, ax.get_ylim()[1] * 0.97), (b, ax.get_ylim()[1] * 0.97),
                    arrowprops=dict(arrowstyle='-', color=INK2, lw=1.2))
        ax.text((a + b) / 2, ax.get_ylim()[1] * 0.99, name, ha='center', va='bottom', color=INK, fontsize=8)
    for res, name in [(295, 'K295'), (310, 'E310'), (338, 'T338'), (404, 'DFG')]:
        i = np.flatnonzero(r == res)[0]
        axs[1].annotate(name, (res, dev[i]), xytext=(0, 10), textcoords='offset points', ha='center',
                        fontsize=7.5, color=INK, arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.6))
    axs[0].set_title('a  Fluctuations over 20 ns production (core-Cα fit)', pad=14)
    axs[1].set_title('b  Mean structure vs minimized crystal')
    axs[1].text(0.995, 0.96, 'shaded: loops built by pdbfixer', transform=axs[1].transAxes, ha='right', va='top',
                fontsize=8, color=INK2)
    axs[1].set_xlabel('residue (chicken c-Src numbering)')
    axs[1].set_xlim(r[0] - 1, r[-1] + 1)
    fig.savefig(os.path.join(out, 'src_rmsf.png'), dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run', nargs='?', default=os.path.join(HERE, 'runs', 'equil1'))
    ap.add_argument('--out', default=os.path.join(HERE, 'figures'))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t, cv, stage = load_cvs(a.run)
    tw = traj_arrays(a.run)
    fig_timeseries(t, cv, a.out)
    fig_water(t, cv, stage, tw, a.out)
    fig_rmsf(tw, a.out)
    print('wrote', ', '.join(sorted(f for f in os.listdir(a.out) if f.startswith('src_'))))


if __name__ == '__main__':
    main()

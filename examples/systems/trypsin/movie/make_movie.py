"""Movie of one trypsin-benzamidine path: VMD scene (left) + CV panel (right), one common playback speed.

    python make_movie.py 5662 --label "reactive, fast"
    python make_movie.py 5662 --test 6                  # 6 stills only (out/5662/test_*.png), to check the view
    python make_movie.py 5662 --renderer TachyonInternal  # CPU Tachyon; --renderer Tachyon uses the external binary

Inputs in data/ (see README.md): conf.gro, OP_npneq.py, infretis.toml, <path>_s20.xtc (every 20th frame of the
exported path = 2 ps, protein centred, molecules whole) and <path>_cv.txt (time + the first 21 order.txt columns).

Speed: every movie plays at --ps-per-s simulated ps per video second, so a slow path takes longer on screen. The
CV panel uses one time axis (--tmax-ns) for all movies, so the path lengths can be compared at a glance.
Smoothing: the VMD representations average the coordinates over +-SMOOTH strided frames (scene.tcl), the panel
curves are running means over --cv-window ps.
"""
import argparse
import os
import subprocess
import sys
import tomllib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
DT_ROW = 0.1           # ps between order.txt rows (subcycles 50 x 2 fs)
STRIDE = 20            # rows per frame of <path>_s20.xtc

# colours shared with scene.tcl
INK, INK2, MUTED, FUTURE, GRID = '#0b0b0b', '#52514e', '#8a8984', '#dcdad4', '#ebe9e4'
SURFACE = '#ffffff'
BLUE, AQUA, ORANGE, GREEN, VIOLET = '#2a78d6', '#1baf7a', '#eb6834', '#008300', '#6250d6'


def selections():
    """Atom and residue indices for scene.tcl, from OP_npneq (chymotrypsin numbering)."""
    sys.path.insert(0, DATA)
    import MDAnalysis as mda
    import OP_npneq as op
    cvs = op.TrypsinCVs(conf=os.path.join(DATA, 'conf.gro'))
    u = mda.Universe(os.path.join(DATA, 'conf.gro'))
    lk = op.trypsin_lookup(u)
    def atoms(labs, sel='all'):
        # atom indices (VMD merges 184A/184 and 188A/188 into one `residue`, so residue numbers cannot be used)
        return ' '.join(str(i) for lab in labs for i in op.residue(lk, lab).atoms.select_atoms(sel).indices)
    side = 'not name N C O H HN HA and not name H* or name CA'
    return dict(
        core=' '.join(map(str, cvs.chain_ca[cvs.core_idx])),
        benheavy=' '.join(map(str, cvs.lig[cvs.heavy])),
        amN=' '.join(map(str, cvs.lig[cvs.amN])),
        od=' '.join(map(str, cvs.od189)),
        cg=str(cvs.cg189),
        L1=atoms(['187', '188A', '188', '189', '190', '191', '192', '193', '194']),
        L2=atoms(['215', '216', '217', '219', '220', '221A', '221']),
        keyatoms=atoms(['189', '190', '195', '57', '192'], side),
        glyatoms=atoms(['219'], 'name N CA C O'),
        aspside=atoms(['189'], 'name CB CG OD1 OD2'),
    )


def schedule(n_loaded, ps_per_s, fps):
    """Molecule frame (1-based: frame 0 is conf.gro) for every video frame."""
    step = ps_per_s / fps / (STRIDE * DT_ROW)
    k = np.arange(int(np.floor((n_loaded - 1) / step)) + 1)
    # from molecule frame 2: the smoothing windows must not reach frame 0 (conf.gro, a different water arrangement)
    return np.clip(1 + np.round(k * step).astype(int), 2, n_loaded)


def run_vmd(a, frames, outdir, sel, exitframe):
    framefile = os.path.join(outdir, 'frames.txt')
    np.savetxt(framefile, frames, fmt='%d', newline=' ')
    ext = 'png' if a.renderer in ('Tachyon',) else 'ppm' if a.renderer != 'snapshot' else 'tga'
    p = dict(gro=os.path.join(DATA, 'conf.gro'), xtc=os.path.join(DATA, f'{a.path}_s20.xtc'), outdir=outdir,
             framefile=framefile, renderer=a.renderer, W=a.size, H=a.size, ext=ext, smooth=a.smooth,
             smooth_prot=a.smooth_prot, viewfile=a.view, exitframe=exitframe, zoom=a.zoom, cut=a.cut,
             pocket_r=a.pocket[0], pocket_bot=a.pocket[1], pocket_top=a.pocket[2], **sel)
    # parameters + scene in one file, run as an -e script (not sourced: see the header of scene.tcl)
    script = os.path.join(outdir, 'run.tcl')
    with open(script, 'w') as fh:
        for k, v in p.items():
            fh.write(f'set {k} {{{v}}}\n')
        fh.write(open(os.path.join(HERE, 'scene.tcl')).read())
    disp = [] if a.renderer == 'snapshot' else ['-dispdev', 'text']
    with open(os.path.join(outdir, 'vmd.log'), 'w') as log:
        proc = subprocess.Popen(['vmd', *disp, '-size', str(a.size), str(a.size), '-e', script],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=outdir)
        for line in proc.stdout:
            log.write(line)
            if line.startswith('MOVIE)') or 'ERROR' in line:
                print(line.rstrip(), flush=True)
        proc.wait()
    return ext


def running_mean(x, n):
    if n <= 1:
        return x
    c = np.cumsum(np.insert(x, 0, 0.0))
    out = (c[n:] - c[:-n]) / n
    pad = n // 2
    return np.concatenate([np.full(pad, out[0]), out, np.full(n - 1 - pad, out[-1])])


def panel_frames(a, frames, lam_a, lam_b):
    """Yield one RGB array per video frame: header, clock and four CV traces (past solid, future pale)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cv = np.loadtxt(os.path.join(DATA, f'{a.path}_cv.txt'))
    t = cv[:, 0] * DT_ROW / 1000.0                    # ns
    n = max(1, int(round(a.cv_window / DT_ROW)))
    series = [
        ('lam', r'$\lambda$ (Å)', [('ligand – pocket distance', cv[:, 1], INK)]),
        ('salt', 'amidine N – Asp189 O (Å)', [('salt bridge', cv[:, 8], GREEN)]),
        ('wat', 'waters', [('S1 site', cv[:, 10], BLUE), ('bridging', cv[:, 12], AQUA)]),
        ('tilt', r'cos $\theta_{\rm tilt}$', [('amidine points into S1', cv[:, 9], VIOLET)]),
    ]
    sub = max(1, len(t) // 3000)                      # points drawn per curve
    ts = t[::sub]

    W, H, dpi = a.panel_width, a.size, 100
    plt.rcParams.update({'font.size': 13, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK2,
                         'xtick.color': MUTED, 'ytick.color': MUTED, 'font.family': 'DejaVu Sans'})
    fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi, facecolor=SURFACE)
    fig.text(0.07, 0.965, f'path {a.path}', fontsize=24, weight='bold', color=INK, va='top')
    fig.text(0.07, 0.925, f'{a.label}  ·  {t[-1]:.2f} ns', fontsize=15, color=INK2, va='top')
    clock = fig.text(0.07, 0.875, '', fontsize=30, color=INK, va='top', family='DejaVu Sans Mono')
    fig.text(0.93, 0.872, f'1 s of video = {a.ps_per_s:g} ps', fontsize=12, color=MUTED, va='top', ha='right')
    status = fig.text(0.93, 0.845, '', fontsize=13, color=INK2, va='top', ha='right')

    axes = fig.subplots(4, 1, sharex=True, gridspec_kw=dict(left=0.14, right=0.80, top=0.80, bottom=0.15, hspace=0.18))
    past, dots = [], []
    for ax, (key, ylabel, curves) in zip(axes, series):
        ax.set_facecolor(SURFACE)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.grid(color=GRID, lw=0.8)
        ax.set_ylabel(ylabel, fontsize=12)
        for name, y, col in curves:
            ys = running_mean(y, n)[::sub]
            ax.plot(ts, ys, color=FUTURE, lw=1.5, zorder=1)
            ln, = ax.plot([], [], color=col, lw=2.0, zorder=3)
            dot, = ax.plot([], [], 'o', ms=8, color=col, mec=SURFACE, mew=2, zorder=4)
            past.append((ln, ys))
            dots.append(dot)
            if len(curves) > 1 or key in ('salt', 'tilt', 'lam'):
                ax.text(1.02, ys[-1] if key != 'wat' else (0.80 if name == 'S1 site' else 0.55), name,
                        transform=ax.get_yaxis_transform() if key != 'wat' else ax.transAxes,
                        fontsize=11, color=INK2, va='center', clip_on=False)
        if key == 'lam':
            for v, lab in ((lam_a, 'A  bound'), (lam_b, 'B  unbound')):
                ax.axhline(v, color=MUTED, lw=1, ls='--', zorder=2)
                ax.text(1.02, v, lab, transform=ax.get_yaxis_transform(), ha='left', va='center',
                        fontsize=11, color=INK2)
            ax.set_ylim(0, lam_b + 1.5)
            ax.texts[0].set_visible(False)            # the curve name is in the y label already
        if key == 'salt':
            ax.axhspan(0, 3.5, color=GREEN, alpha=0.08, lw=0)
            ax.set_ylim(2, min(25, max(8, np.nanmax(cv[:, 8]) * 1.05)))
            ax.texts[0].set_position((1.02, 3.0)); ax.texts[0].set_text('salt bridge\n< 3.5 Å')
        if key == 'wat':
            ax.set_ylim(0, max(4, np.nanmax(running_mean(cv[:, 10], n)) * 1.15))
            for txt, col in zip(ax.texts, (BLUE, AQUA)):
                txt.set_color(INK2)
                txt.set_x(1.05)
                ax.plot([1.025], [txt.get_position()[1]], 's', ms=9, color=col, transform=ax.transAxes, clip_on=False)
        if key == 'tilt':
            ax.set_ylim(-1.05, 1.05)
            ax.texts[0].set_position((1.02, 1.0)); ax.texts[0].set_text('amidine\ninto S1')
    # key to the 3D view
    key = [(ORANGE, 'benzamidine'), (GREEN, 'salt bridge amidine – Asp189'),
           ('#555555', 'H-bonds of ligand / Asp189'), (BLUE, 'waters in the S1 pocket'),
           (AQUA, 'waters bridging amidine – Asp189'),
           ('#e3c28f', 'loop 187–194 (Asp189)'), ('#bdb3e6', 'loop 215–221 (Trp215–Gly216)')]
    for i, (col, txt) in enumerate(key):
        x, y = 0.07 + 0.46 * (i % 2), 0.075 - 0.022 * (i // 2)
        fig.patches.append(matplotlib.patches.Rectangle((x, y - 0.006), 0.018, 0.012, color=col,
                                                        transform=fig.transFigure, figure=fig))
        fig.text(x + 0.026, y, txt, fontsize=10.5, color=INK2, va='center')
    axes[-1].set_xlim(0, a.tmax_ns)
    axes[-1].set_xlabel('path time (ns)', fontsize=12)

    for f in frames:
        row = min(len(t) - 1, (f - 1) * STRIDE)
        tn = t[row]
        m = int(np.searchsorted(ts, tn, side='right'))
        for (ln, ys), dot in zip(past, dots):
            ln.set_data(ts[:m], ys[:m])
            dot.set_data([tn], [ys[max(m - 1, 0)]])
        clock.set_text(f't = {tn * 1000:7.0f} ps')
        lam = cv[row, 1]
        status.set_text('in B (unbound)' if lam >= lam_b else 'in A (bound)' if lam <= lam_a else '')
        fig.canvas.draw()
        yield np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('path')
    ap.add_argument('--label', default='')
    ap.add_argument('--ps-per-s', type=float, default=150.0, help='simulated ps per video second (all movies)')
    ap.add_argument('--fps', type=int, default=25)
    ap.add_argument('--tmax-ns', type=float, default=7.8, help='time axis of the CV panel (all movies)')
    ap.add_argument('--renderer', default='TachyonLOptiXInternal',
                    help='TachyonLOptiXInternal (GPU), TachyonInternal (CPU), Tachyon (external binary), snapshot')
    ap.add_argument('--size', type=int, default=1080, help='height (= width of the 3D view) in px')
    ap.add_argument('--panel-width', type=int, default=840)
    ap.add_argument('--smooth', type=int, default=4,
                    help='VMD smoothing window (strided frames each side): ligand, side chains, contact lines')
    ap.add_argument('--smooth-prot', type=int, default=8, help='VMD smoothing window: cartoon and surface')
    ap.add_argument('--cv-window', type=float, default=10.0, help='running mean of the CV curves (ps)')
    ap.add_argument('--zoom', type=float, default=0.10)
    ap.add_argument('--cut', type=float, default=2.0, help='cut-away: protein more than CUT A in front of the pocket axis')
    ap.add_argument('--pocket', type=float, nargs=3, default=(4.0, 4.5, 2.0), metavar=('R', 'BOT', 'TOP'),
                    help='S1 pocket waters: within R of the pocket axis, BOT below to TOP above the site point (A)')
    ap.add_argument('--view', default=os.path.join(HERE, 'view.tcl'), help='camera file (built on first use)')
    ap.add_argument('--hold', type=float, nargs=2, default=(1.0, 2.0), help='freeze at start / end (s)')
    ap.add_argument('--test', type=int, default=0, help='render only this many stills (PNG) to check the scene')
    a = ap.parse_args()

    cv = np.loadtxt(os.path.join(DATA, f'{a.path}_cv.txt'), usecols=(0, 1))
    n_loaded = (len(cv) - 1) // STRIDE + 1
    frames = schedule(n_loaded, a.ps_per_s, a.fps)
    exitframe = 1 + int(np.argmax(cv[::STRIDE, 1]))
    inter = tomllib.load(open(os.path.join(DATA, 'infretis.toml'), 'rb'))['simulation']['interfaces']
    if a.test:
        frames = frames[np.linspace(0, len(frames) - 1, a.test).astype(int)]
    print(f'path {a.path}: {len(cv)} rows, {n_loaded} strided frames -> {len(frames)} video frames '
          f'({len(frames) / a.fps:.1f} s + holds {a.hold[0]:g}/{a.hold[1]:g} s)')

    outdir = os.path.join(HERE, 'out', a.path, 'test' if a.test else 'vmd')
    os.makedirs(outdir, exist_ok=True)
    for old in os.listdir(outdir):
        if old.startswith('f_'):
            os.remove(os.path.join(outdir, old))
    ext = run_vmd(a, frames, outdir, selections(), exitframe)
    n_done = len([x for x in os.listdir(outdir) if x.startswith('f_')])
    if n_done != len(frames):
        sys.exit(f'VMD wrote {n_done} of {len(frames)} frames, see {outdir}/vmd.log')

    W = a.size + a.panel_width
    if a.test:
        from PIL import Image
        for k, img in enumerate(panel_frames(a, frames, inter[0], inter[-1])):
            left = Image.open(os.path.join(outdir, f'f_{k:05d}.{ext}')).convert('RGB')
            dx = (left.width - a.size) // 2
            left = left.crop((dx, 0, dx + a.size, a.size))
            both = Image.new('RGB', (W, a.size), 'white')
            both.paste(left, (0, 0)); both.paste(Image.fromarray(img), (a.size, 0))
            both.save(os.path.join(outdir, f'test_{k:02d}.png'))
        print(f'stills in {outdir}')
        return

    movie = os.path.join(HERE, f'path_{a.path}.mp4')
    hold0, hold1 = a.hold
    cmd = ['ffmpeg', '-y', '-loglevel', 'error',
           '-framerate', str(a.fps), '-i', os.path.join(outdir, f'f_%05d.{ext}'),
           '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{a.panel_width}x{a.size}', '-framerate', str(a.fps), '-i', '-',
           '-filter_complex',
           f'[0:v]crop={a.size}:{a.size}[l];[l][1:v]hstack=inputs=2,'
           f'tpad=start_mode=clone:start_duration={hold0}:stop_mode=clone:stop_duration={hold1},format=yuv420p[v]',
           '-map', '[v]', '-c:v', 'libx264', '-preset', 'slow', '-crf', '18', '-movflags', '+faststart', movie]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for img in panel_frames(a, frames, inter[0], inter[-1]):
        ff.stdin.write(np.ascontiguousarray(img).tobytes())
    ff.stdin.close()
    ff.wait()
    print(f'wrote {movie}')


if __name__ == '__main__':
    main()

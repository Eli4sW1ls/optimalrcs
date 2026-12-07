"""Movie of one OAH-G5 path: VMD scene (left) + CV panel (right), one common playback speed for all movies.

    python make_movie.py 866 --label "reactive, fast"
    python make_movie.py 866 --test 6                         # 6 stills only (out/866/test/test_*.png)
    python make_movie.py 866 --renderer TachyonLOptiXInternal  # ray traced (GPU, AO + shadows); see README.md

Input: the exported path <run>/<path>.xtc (every frame of the path, 0.1 ps, path order: xtc frame k = order.txt row
k) and <run>/load/<path>/order.txt (the oa_orderp CVs), with <run>/../gromacs_input/{conf.gro,conf_template.pdb}.

Preparation (cached in data/, redone with --prep): every --stride-th frame is read, the host made whole, every other
molecule put at its minimum image next to the host, and the frame fitted onto the host template (oa_orderp's host
frame: origin v1 = the cavity bottom point, z = host axis), then turned about the axis so that the guest leaves to
the right (screen x).  Written: data/<path>_s<stride>.gro/.xtc (host frame, A) and data/<path>_s<stride>_sel.tcl with
the per-frame selections (cavity waters, guest-host contacts, Na+ near the host, ammonium-carboxylate contacts),
each smoothed by a majority vote over +-2 frames so that they don't flicker.

Speed: every movie plays at --ps-per-s simulated ps per video second (default 80: path 1015, 4.46 ns, takes 56 s).
The CV panel uses one time axis (--tmax-ns) for all movies.  Smoothing: VMD averages the coordinates of each
representation over +-SMOOTH strided frames (scene.tcl); the panel curves are running means over --cv-window ps.
"""
import argparse
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OA = os.path.dirname(HERE)
DATA = os.path.join(HERE, 'data')
sys.path.insert(0, OA)
import oa_orderp as op  # noqa: E402

DT_ROW = 0.1                     # ps between order.txt rows / xtc frames (subcycles 50 x 2 fs)
RUN = os.path.join(OA, 'runs', 'g5_tis', 'old_infinit_lamA007')   # the lambda_A = 0.07 run (paths 866 941 1015)

# colours shared with scene.tcl
INK, INK2, MUTED, FUTURE, GRID, SURFACE = '#0b0b0b', '#52514e', '#8a8984', '#dcdad4', '#ebe9e4', '#ffffff'
ORANGE, NAVY = '#eb6834', '#1f3a93'                     # guest carbons, ammonium N
BLUE, AQUA, PALE = '#2a78d6', '#1baf7a', '#9cc3ef'      # deep-cavity, interface, other bowl waters
GOLD, GREEN, PURPLE = '#e0a100', '#008300', '#8e44ad'   # host atoms in contact, N - carboxylate, Na+
INKGRAY = '#555555'


# ------------------------------------------------------------------------------------------------ preparation
def loaded_rows(n_rows, stride, tail):
    """xtc frames (= order.txt rows) that are loaded: every stride-th, the last one, and all of the last `tail`
    (the slow-motion ending)"""
    r = set(range(0, n_rows, stride)) | {n_rows - 1} | set(range(max(0, n_rows - tail), n_rows))
    return np.array(sorted(r))


def majority(mask, w):
    """mask (n_frames, n_items) bool -> True where the item is selected in more than half of the frames f-w..f+w."""
    c = np.cumsum(np.vstack([np.zeros((1, mask.shape[1])), mask]), axis=0)
    n = len(mask)
    lo = np.clip(np.arange(n) - w, 0, n)
    hi = np.clip(np.arange(n) + w + 1, 0, n)
    return (c[hi] - c[lo]) * 2 > (hi - lo)[:, None]


def moving_avg(x, w):
    """moving average along axis 0, window +-w (shrinks at the ends), x (n, ...)"""
    c = np.cumsum(np.concatenate([np.zeros((1,) + x.shape[1:]), x]), axis=0)
    n = len(x)
    lo = np.clip(np.arange(n) - w, 0, n)
    hi = np.clip(np.arange(n) + w + 1, 0, n)
    return (c[hi] - c[lo]) / (hi - lo).reshape((-1,) + (1,) * (x.ndim - 1))


def sym_avg(x, w):
    """centred moving average, window +-min(w, distance to the nearer end): the end values stay exact"""
    c = np.cumsum(np.insert(np.asarray(x, float), 0, 0.0))
    n = len(x)
    i = np.arange(n)
    h = np.minimum(w, np.minimum(i, n - 1 - i))
    return (c[i + h + 1] - c[i - h]) / (2 * h + 1)


def prepare(a, base):
    """Host-frame strided trajectory + per-frame selections; returns nothing, writes data/<base>.*"""
    import MDAnalysis as mda
    gi = os.path.join(os.path.dirname(a.run.rstrip('/')), 'gromacs_input')
    conf, tmpl = os.path.join(gi, 'conf.gro'), os.path.join(gi, 'conf_template.pdb')
    calc = op.OACalc(conf, tmpl)
    g, nm = calc.g, calc.n_mol
    u = mda.Universe(conf, os.path.join(a.run, f'{a.path}.xtc'))
    names = np.array([x.strip() for x in u.atoms.names])
    resn = np.array([x.strip() for x in u.atoms.resnames])
    i_ow = calc.i_ow
    i_na = calc.i_na
    v1 = np.array([op.V_XY[0], op.V_XY[1], op.V_Z[0]])
    frames = loaded_rows(len(u.trajectory), a.stride, a.tail_rows)
    X = np.empty((len(frames), u.atoms.n_atoms, 3), np.float32)
    print(f'preparing {a.path}: {len(frames)} of {len(u.trajectory)} frames (every {a.stride}, all of the last '
          f'{a.tail_rows})', flush=True)
    for k, f in enumerate(frames):
        ts = u.trajectory[int(f)]
        pos = u.atoms.positions.astype(np.float64) / 10.0
        H = op.box_matrix(np.r_[ts.dimensions[:3] / 10.0, ts.dimensions[3:]])
        dims = op.mda_dims(H) if calc.use_mda else None
        host, hc, lig = calc._frame(pos, H, dims)
        new = pos.copy()
        new[:nm] = lig
        new[calc.host] = host
        # waters: O at the minimum image of the host centre, H next to their O; ions at the minimum image
        o = pos[i_ow]
        o_new = hc + op.min_image(o - hc, H, dims)
        new[i_ow] = o_new
        for dh in (1, 2):
            new[i_ow + dh] = o_new + op.min_image(pos[i_ow + dh] - o, H, dims)
        if len(i_na):
            new[i_na] = hc + op.min_image(pos[i_na] - hc, H, dims)
        _, _, to_t, _ = calc._fit(host)
        X[k] = to_t(new) - v1
        if k % 500 == 0:
            print(f'  {k} / {len(frames)}', flush=True)
    # turn about the host axis: the guest leaves to the right (+x) where it last crosses d_site = 1.0 nm
    # (A -> A paths: where it first crosses it on the way out)
    gc = X[:, g['lig_c']].mean(1)
    dsite = np.linalg.norm(gc - np.array([0, 0, g['site_z']]), axis=1)
    if dsite[-1] >= 1.0:          # leaves: last crossing
        k_exit = int(np.flatnonzero(dsite < 1.0).max()) + 1 if (dsite < 1.0).any() else len(X) - 1
    elif (dsite >= 1.0).any():    # returns (A -> A): first crossing on the way out
        k_exit = int(np.flatnonzero(dsite >= 1.0).min())
    else:                         # never gets to 1 nm: farthest frame
        k_exit = int(dsite.argmax())
    k_exit = min(k_exit, len(X) - 1)
    phi = np.arctan2(gc[k_exit, 1], gc[k_exit, 0])
    c, s = np.cos(-phi), np.sin(-phi)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float32)
    X = X @ Rz.T
    gc = gc @ Rz.T
    print(f'  exit at strided frame {k_exit} (d_site 1.0 nm), turned by {np.degrees(-phi):.0f} deg about the axis')

    # ---- per-frame selections (host frame, nm), majority-smoothed over +-2 frames
    o = X[:, i_ow]
    rho, z = np.hypot(o[..., 0], o[..., 1]), o[..., 2]
    deep = (rho < op.CAV_DEEP[0]) & (z > op.CAV_DEEP[1]) & (z < op.CAV_DEEP[2])
    bowl = (rho < op.CAV_BOWL[0]) & (z > op.CAV_BOWL[1]) & (z < op.CAV_BOWL[2])
    inside = (rho < op.CAV_GAP[0]) & (z > op.CAV_GAP[1]) & (z < op.CAV_GAP[2])
    lh = X[:, calc.lig_heavy]
    near = np.zeros_like(inside)
    for k in range(len(X)):                                      # water O within R_GAP of a guest heavy atom
        cand = np.flatnonzero(inside[k])
        if len(cand):
            d = np.linalg.norm(o[k, cand][:, None] - lh[k][None], axis=-1).min(1)
            near[k, cand] = d < op.R_GAP
    gap = inside & near
    hh = X[:, calc.host_heavy]
    contact = np.zeros((len(X), len(calc.host_heavy)), bool)
    for k in range(len(X)):
        contact[k] = (np.linalg.norm(hh[k][:, None] - lh[k][None], axis=-1) < op.R_CONTACT).any(1)
    rimC = X[:, calc.rim]                                         # Na+ at the 4 rim carboxylates (as n_na_rim)
    na_near = (np.linalg.norm(X[:, i_na][:, :, None] - rimC[:, None], axis=-1).min(2) < a.na_range
               if len(i_na) else np.zeros((len(X), 0), bool))
    W = 2
    deep, gap, bowl = majority(deep, W), majority(gap, W), majority(bowl, W)
    gap &= ~deep
    bowl &= ~(deep | gap)
    contact, na_near = majority(contact, W), majority(na_near, W)
    # ammonium N - host carboxylate: carboxyl C within R_N_RIM of N (smoothed positions, as drawn); dash N -> the
    # nearer O of that carboxylate
    host_names = names[calc.host]
    hO = [i for i in calc.host if names[i].startswith('O')]
    carbO = []
    for cidx in calc.carb:
        d = np.linalg.norm(X[0, hO] - X[0, cidx], axis=1)
        carbO.append([hO[j] for j in np.argsort(d)[:2]])
    Xn = moving_avg(X[:, g['n']].astype(np.float64), a.smooth)
    XC = moving_avg(X[:, calc.carb].astype(np.float64), a.smooth)
    XO = moving_avg(X[:, np.array(carbO).ravel()].astype(np.float64), a.smooth).reshape(len(X), len(calc.carb), 2, 3)
    sb_on = majority(np.linalg.norm(XC - Xn[:, None], axis=-1) < op.R_N_RIM, W)

    tag = os.path.join(DATA, base)
    with mda.Writer(tag + '.xtc', u.atoms.n_atoms) as wtr:
        for k in range(len(X)):
            u.atoms.positions = X[k] * 10.0
            u.dimensions = [80, 80, 80, 90, 90, 90]                 # nominal: everything is already imaged
            wtr.write(u.atoms)
    u.atoms.positions = X[0] * 10.0
    u.atoms.write(tag + '.gro')
    with open(tag + '_sel.tcl', 'w') as fh:
        fh.write(f'# per-frame selections for {a.path} (0-based strided frames), written by make_movie.py\n')
        fh.write(f'set NSEL {len(X)}\n')
        tail0 = int(np.searchsorted(frames, len(u.trajectory) - a.tail_rows)) if a.tail_rows else len(X)
        fh.write(f'set TAIL0 {tail0}\n')                            # first loaded frame of the slow-motion ending
        # view: guest centre range (0.5-99.5 %) and the host, in the screen plane (x, z), 3 A margin
        gxz = moving_avg(gc.astype(np.float64), a.smooth)[:, [0, 2]] * 10
        hxz = X[0, calc.host][:, [0, 2]] * 10
        lo = np.minimum(np.percentile(gxz, 0.5, axis=0) - 6, hxz.min(0)) - 3
        hi = np.maximum(np.percentile(gxz, 99.5, axis=0) + 6, hxz.max(0)) + 3
        fh.write(f'set VIEW {{{(lo[0] + hi[0]) / 2:.2f} {(lo[1] + hi[1]) / 2:.2f} {max(hi - lo):.2f}}}\n')
        fh.write(f'set GUEST_HEAVY {{{" ".join(map(str, calc.lig_heavy))}}}\nset GUEST_N {g["n"]}\n')
        fh.write(f'set HOST_FIRST {calc.host[0]}\nset HOST_LAST {calc.host[-1]}\n')
        fh.write(f'set RIM_O {{{" ".join(str(i) for c in carbO for i in c)}}}\n')
        idx = lambda base_idx, m: ' '.join(str(j) for i in np.flatnonzero(m) for j in base_idx[i])
        wat = [(i, i + 1, i + 2) for i in i_ow]
        for k in range(len(X)):
            fh.write(f'set S(deep,{k}) {{{idx(wat, deep[k])}}}\n')
            fh.write(f'set S(gap,{k}) {{{idx(wat, gap[k])}}}\n')
            fh.write(f'set S(bowl,{k}) {{{idx(wat, bowl[k])}}}\n')
            fh.write(f'set S(contact,{k}) {{{" ".join(str(j) for j in calc.host_heavy[contact[k]])}}}\n')
            fh.write(f'set S(na,{k}) {{{" ".join(str(j) for j in i_na[na_near[k]])}}}\n')
            segs = []
            for c in np.flatnonzero(sb_on[k]):
                oo = XO[k, c][np.argmin(np.linalg.norm(XO[k, c] - Xn[k], axis=1))]
                segs.append('{%s %s}' % (' '.join('%.3f' % v for v in Xn[k] * 10), ' '.join('%.3f' % v for v in oo * 10)))
            fh.write(f'set S(sb,{k}) {{{" ".join(segs)}}}\n')
    print(f'  wrote {tag}.gro/.xtc/_sel.tcl  (mean per frame: deep {deep.sum(1).mean():.2f}, interface '
          f'{gap.sum(1).mean():.2f}, bowl {bowl.sum(1).mean():.2f}, contacts {contact.sum(1).mean():.1f}, '
          f'Na+ {na_near.sum(1).mean():.2f})')


# --------------------------------------------------------------------------------------------------- render
def schedule(rows, ps_per_s, fps, tail_start, slow):
    """loaded frame (0-based) for every video frame: ps_per_s simulated ps per video second, slow times slower from
    row tail_start on; the last frame is always shown"""
    t_rows = rows * DT_ROW
    t, out = 0.0, []
    while t < t_rows[-1]:
        out.append(int(np.argmin(np.abs(t_rows - t))))
        t += ps_per_s / fps / (slow if t >= tail_start * DT_ROW else 1.0)
    out.append(len(rows) - 1)
    return np.array(out)


def run_vmd(a, base, frames, outdir):
    framefile = os.path.join(outdir, 'frames.txt')
    np.savetxt(framefile, frames, fmt='%d', newline=' ')
    ext = 'png' if a.renderer == 'Tachyon' else 'tga' if a.renderer == 'snapshot' else 'ppm'
    tag = os.path.join(DATA, base)
    p = dict(gro=tag + '.gro', xtc=tag + '.xtc', selfile=tag + '_sel.tcl', outdir=outdir, framefile=framefile,
             renderer=a.renderer, W=a.size, H=a.size, ext=ext, smooth=a.smooth, cut=a.cut,
             span=a.span or '', center_x=a.center[0] if a.center else '', center_z=a.center[1] if a.center else '')
    script = os.path.join(outdir, 'run.tcl')
    with open(script, 'w') as fh:
        for k, v in p.items():
            fh.write(f'set {k} {{{v}}}\n')
        fh.write(open(os.path.join(HERE, 'scene.tcl')).read())
    disp = [] if a.renderer == 'snapshot' else ['-dispdev', 'text']   # snapshot: on-screen window (GLSL, see scene.tcl)
    with open(os.path.join(outdir, 'vmd.log'), 'w') as log:
        proc = subprocess.Popen(['vmd', *disp, '-size', str(a.size), str(a.size), '-e', script],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=outdir)
        for line in proc.stdout:
            log.write(line)
            if line.startswith('MOVIE)') or 'ERROR' in line:
                print(line.rstrip(), flush=True)
        proc.wait()
    return ext


def panel_frames(a, frames, rows, lam_a, lam_b):
    """One RGB array per video frame: header, clock, speed and five CV traces (past solid, future pale)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cv = np.loadtxt(os.path.join(a.run, 'load', a.path, 'order.txt'))
    names = op.cv_names('G5')
    col = lambda n: cv[:, 1 + names.index(n)]
    t = cv[:, 0] * DT_ROW / 1000.0                    # ns
    n = max(1, int(round(a.cv_window / DT_ROW)))
    series = [
        ('lam', r'$\lambda = d_{\rm site}$ (nm)', [('guest – site', col('lambda'), INK)]),
        ('wat', 'waters in host', [('deep cavity', col('n_deep'), BLUE), ('at interface', col('n_gap'), AQUA),
                                   ('all in bowl', col('n_bowl'), PALE)]),
        ('con', 'contacts', [('contacts', col('n_contact'), GOLD)]),
        ('dist', 'from N$^+$ (nm)', [('carboxyl C', col('d_n_coo'), GREEN), ('Na$^+$', col('d_na'), PURPLE)]),
        ('ori', r'cos $\theta_{\rm head}$', [('head up', col('cos_head'), NAVY)]),
    ]
    sub = max(1, len(t) // 3000)
    isub = np.unique(np.r_[np.arange(0, len(t), sub), np.arange(min(a.tail_start, len(t) - 1), len(t))])
    ts = t[isub]
    W, H, dpi = a.panel_width, a.size, 100
    plt.rcParams.update({'font.size': 13, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK2,
                         'xtick.color': MUTED, 'ytick.color': MUTED, 'font.family': 'DejaVu Sans'})
    fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi, facecolor=SURFACE)
    fig.text(0.07, 0.968, f'OAH–G5  ·  path {a.path}', fontsize=23, weight='bold', color=INK, va='top')
    fig.text(0.07, 0.930, f'{a.label}  ·  {t[-1]:.2f} ns', fontsize=15, color=INK2, va='top')
    clock = fig.text(0.07, 0.885, '', fontsize=30, color=INK, va='top', family='DejaVu Sans Mono')
    speed = fig.text(0.93, 0.884, '', fontsize=13, color=INK2, va='top', ha='right')
    status = fig.text(0.93, 0.856, '', fontsize=13, color=INK2, va='top', ha='right')
    # speed bar: fills with the elapsed share of the path
    bar_ax = fig.add_axes([0.07, 0.833, 0.86, 0.008])
    bar_ax.set_xlim(0, a.tmax_ns); bar_ax.set_ylim(0, 1); bar_ax.axis('off')
    bar_ax.barh(0.5, t[-1], height=1, color=FUTURE, lw=0)
    bar = bar_ax.barh(0.5, 0, height=1, color=INK, lw=0)[0]

    axes = fig.subplots(len(series), 1, sharex=True,
                        gridspec_kw=dict(left=0.14, right=0.78, top=0.80, bottom=0.17, hspace=0.20))
    past, dots = [], []
    for ax, (key, ylabel, curves) in zip(axes, series):
        ax.set_facecolor(SURFACE)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.grid(color=GRID, lw=0.8)
        ax.set_ylabel(ylabel, fontsize=11.5)
        yy = []
        for j, (name, y, c) in enumerate(curves):
            ys = sym_avg(y, n // 2)[isub]             # window shrinks at the path ends (no smeared ending)
            yy.append(ys)
            ax.plot(ts, ys, color=FUTURE, lw=1.4, zorder=1)
            ln, = ax.plot([], [], color=c, lw=2.0, zorder=3)
            dot, = ax.plot([], [], 'o', ms=7, color=c, mec=SURFACE, mew=1.5, zorder=4)
            past.append((ln, ys))
            dots.append(dot)
            if len(curves) > 1:                       # legend entries right of the axis
                yl = 0.85 - 0.30 * j
                ax.plot([1.03], [yl], 's', ms=9, color=c, transform=ax.transAxes, clip_on=False)
                ax.text(1.06, yl, name, transform=ax.transAxes, fontsize=10.5, color=INK2, va='center')
        if key == 'lam':
            for v, lab in ((lam_a, 'A  bound'), (lam_b, 'B  unbound')):
                ax.axhline(v, color=MUTED, lw=1, ls='--', zorder=2)
                ax.text(1.02, v, lab, transform=ax.get_yaxis_transform(), ha='left', va='center',
                        fontsize=10.5, color=INK2)
            ax.set_ylim(0, lam_b * 1.12)
        if key == 'wat':
            ax.set_ylim(0, max(2.5, max(np.nanmax(v) for v in yy) * 1.1))
        if key == 'con':
            ax.set_ylim(0, max(np.nanmax(yy[0]) * 1.08, 10))
        if key == 'dist':
            ax.axhspan(0, op.R_N_RIM, color=GREEN, alpha=0.08, lw=0)
            ax.set_ylim(0.3, 1.6)
            ax.text(0.01, 0.06, f'N–carboxyl contact < {op.R_N_RIM} nm', transform=ax.transAxes, fontsize=9.5,
                    color=GREEN)
        if key == 'ori':
            ax.set_ylim(-1.05, 1.05)
    key = [(ORANGE, 'guest G5 (N$^+$ navy)'), (GOLD, 'host atoms touching the guest'),
           (BLUE, 'waters deep in the cavity'), (AQUA, 'waters at the guest–host interface'),
           (PALE, 'other waters in the bowl'), (GREEN, 'N$^+$ – host carboxylate contact'),
           (PURPLE, 'Na$^+$ at the rim carboxylates'), ('#c9c6bd', 'host (front half: ghost surface)')]
    for i, (c, txt) in enumerate(key):
        x, y = 0.07 + 0.46 * (i % 2), 0.090 - 0.022 * (i // 2)
        fig.patches.append(matplotlib.patches.Rectangle((x, y - 0.006), 0.018, 0.012, color=c,
                                                        transform=fig.transFigure, figure=fig))
        fig.text(x + 0.026, y, txt, fontsize=10, color=INK2, va='center')
    axes[-1].set_xlim(0, a.tmax_ns)
    axes[-1].set_xlabel('path time (ns)', fontsize=12)

    for f in frames:
        row = min(len(t) - 1, int(rows[f]))
        tn = t[row]
        m = int(np.searchsorted(ts, tn, side='right'))
        for (ln, ys), dot in zip(past, dots):
            ln.set_data(ts[:m], ys[:m])
            dot.set_data([tn], [ys[max(m - 1, 0)]])
        clock.set_text(f't = {tn * 1000:6.1f} ps')
        if row >= a.tail_start:
            speed.set_text(f'slow motion ×{a.slow:g}:  1 s of video = {a.ps_per_s / a.slow:g} ps')
            speed.set_color('#c0392b'); speed.set_weight('bold')
        else:
            speed.set_text(f'1 s of video = {a.ps_per_s:g} ps')
            speed.set_color(INK2); speed.set_weight('normal')
        bar.set_width(tn)
        lam = cv[row, 1]
        status.set_text('in B (unbound)' if lam >= lam_b else 'in A (bound)' if lam <= lam_a else '')
        fig.canvas.draw()
        yield np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('path')
    ap.add_argument('--label', default='')
    ap.add_argument('--run', default=RUN, help='infinit folder with <path>.xtc and load/<path>/order.txt')
    ap.add_argument('--stride', type=int, default=16, help='xtc frames per loaded frame (16 = 1.6 ps)')
    ap.add_argument('--prep', action='store_true', help='redo the preparation even if data/ has it')
    ap.add_argument('--ps-per-s', type=float, default=80.0, help='simulated ps per video second (all movies)')
    ap.add_argument('--fps', type=int, default=25)
    ap.add_argument('--max-s', type=float, default=60.0, help='refuse movies longer than this (s, with holds)')
    ap.add_argument('--tmax-ns', type=float, default=4.5, help='time axis of the CV panel (all movies)')
    ap.add_argument('--renderer', default='snapshot',
                    help='snapshot (OpenGL window, GLSL, ~0.1 s/frame), TachyonLOptiXInternal (GPU ray tracing, AO + shadows, '
                         '~1.2 s/frame at 1080), '
                         'TachyonInternal (CPU), Tachyon (external binary)')
    ap.add_argument('--size', type=int, default=1000, help='height (= width of the 3D view) in px; snapshot: must fit '
                    'on the screen (1000 on a 1920x1080 display), the ray tracers take any size')
    ap.add_argument('--panel-width', type=int, default=840)
    ap.add_argument('--smooth', type=int, default=4, help='coordinate smoothing, strided frames each side '
                    '(guest, host, ions, contact dashes; waters get 1)')
    ap.add_argument('--cv-window', type=float, default=10.0, help='running mean of the CV curves (ps)')
    ap.add_argument('--na-range', type=float, default=0.6, help='Na+ shown within this of a rim carboxyl C (nm)')
    ap.add_argument('--span', type=float, default=None, help='visible width/height (A); default: fitted to the '
                    'guest range of the path (VIEW in data/<path>_s<stride>_sel.tcl)')
    ap.add_argument('--center', type=float, nargs=2, default=None, metavar=('X', 'Z'),
                    help='view centre in the host frame (A): x towards the exit, z up the axis from v1; default: fitted')
    ap.add_argument('--cut', type=float, default=0.5, help='host atoms more than CUT A in front of the axis plane '
                    'are shown only as the ghost surface')
    ap.add_argument('--tail-ps', type=float, default=None, help='slow-motion ending: load every frame of the last '
                    'TAIL ps and play it --slow times slower (default: 10 ps if the path ends in A, else 0)')
    ap.add_argument('--slow', type=float, default=10.0, help='slow-motion factor of the ending')
    ap.add_argument('--hold', type=float, nargs=2, default=(1.0, 2.0), help='freeze at start / end (s)')
    ap.add_argument('--test', type=int, default=0, help='render only this many stills (PNG) to check the scene')
    ap.add_argument('--prep-only', action='store_true', help='only write data/ (host-frame trajectory, selections)')
    a = ap.parse_args()

    os.makedirs(DATA, exist_ok=True)
    import tomllib
    inter = tomllib.load(open(os.path.join(a.run, 'infretis.toml'), 'rb'))['simulation']['interfaces']
    cv = np.loadtxt(os.path.join(a.run, 'load', a.path, 'order.txt'))
    n_rows = len(cv)
    if a.tail_ps is None:
        a.tail_ps = 10.0 if cv[-1, 1] <= inter[0] else 0.0
    a.tail_rows = int(round(a.tail_ps / DT_ROW))
    a.tail_start = n_rows - a.tail_rows if a.tail_rows else n_rows
    rows = loaded_rows(n_rows, a.stride, a.tail_rows)
    base = f'{a.path}_s{a.stride}' + (f'_t{a.tail_rows}' if a.tail_rows else '')
    if a.prep or not os.path.exists(os.path.join(DATA, base + '_sel.tcl')):
        prepare(a, base)
    if a.prep_only:
        return
    frames = schedule(rows, a.ps_per_s, a.fps, a.tail_start, a.slow)
    dur = len(frames) / a.fps + sum(a.hold)
    print(f'path {a.path}: {n_rows} rows, {len(rows)} loaded frames (last {a.tail_ps:g} ps all, x{a.slow:g} slower) '
          f'-> {len(frames)} video frames '
          f'({len(frames) / a.fps:.1f} s + holds {a.hold[0]:g}/{a.hold[1]:g} s = {dur:.1f} s)')
    if dur > a.max_s and not a.test:
        sys.exit(f'{dur:.1f} s > --max-s {a.max_s:g}: raise --ps-per-s')
    if a.test:
        frames = frames[np.linspace(0, len(frames) - 1, a.test).astype(int)]

    outdir = os.path.join(HERE, 'out', a.path, 'test' if a.test else 'vmd')
    os.makedirs(outdir, exist_ok=True)
    for old in os.listdir(outdir):
        if old.startswith('f_'):
            os.remove(os.path.join(outdir, old))
    ext = run_vmd(a, base, frames, outdir)
    n_done = len([x for x in os.listdir(outdir) if x.startswith('f_')])
    if n_done != len(frames):
        sys.exit(f'VMD wrote {n_done} of {len(frames)} frames, see {outdir}/vmd.log')

    W = a.size + a.panel_width
    if a.test:
        from PIL import Image
        for k, img in enumerate(panel_frames(a, frames, rows, inter[0], inter[-1])):
            left = Image.open(os.path.join(outdir, f'f_{k:05d}.{ext}')).convert('RGB')
            dx, dy = (left.width - a.size) // 2, (left.height - a.size) // 2
            left = left.crop((dx, dy, dx + a.size, dy + a.size))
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
           f'[0:v]crop={a.size}:{a.size}[l];'
           f'[l][1:v]hstack=inputs=2,'
           f'tpad=start_mode=clone:start_duration={hold0}:stop_mode=clone:stop_duration={hold1},format=yuv420p[v]',
           '-map', '[v]', '-c:v', 'libx264', '-preset', 'slow', '-crf', '18', '-movflags', '+faststart', movie]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for img in panel_frames(a, frames, rows, inter[0], inter[-1]):
        ff.stdin.write(np.ascontiguousarray(img).tobytes())
    ff.stdin.close()
    ff.wait()
    print(f'wrote {movie}')


if __name__ == '__main__':
    main()

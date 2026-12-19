"""Movie of the bound-basin equilibration (protein + dasatinib, no solvent), with the exit direction as an arrow.

    python movie_equil.py prep    [run dir (runs/opls_build)] [stride (2)]   # test env (MDAnalysis)
    pymol -cq movie_render.py -- [run dir]                                  # PyMOL: one PNG per frame
    python movie_equil.py compose [run dir] [out (figures/src_equil_movie.mp4)]

prep
  - protein heavy atoms + LIG from prod.gro / prod.xtc (no tpr needed): the chain is made whole by walking the CA
    chain with minimum-image steps, every atom is placed by minimum image to its residue's CA, and the ligand by
    minimum image to the pocket;
  - fitted on the kinase core (CA of 266-272, 282-400, 433-510: without the P-loop, A-loop, C-terminal tail and
    N-terminus, which move the most);
  - rotated into a fixed view: y = C-lobe -> N-lobe, x = the exit direction (projected), z = towards the viewer;
  - exit direction: rays from the ligand centre over 4000 directions; a ray is open when no protein heavy atom lies
    within 2.2 A of it over 3-35 A. The arrow is the mean open direction over 11 frames (every 10 ns). This is the
    geometric opening of the ATP cleft (the solvent front, where the piperazine points), i.e. where the ligand has to
    leave from state 5 on. It is not a computed unbinding path (README "One λ for the whole unbinding").
  Writes <run>/movie/traj.pdb (multi-model), movie/meta.json (arrow, labels, per-frame time / lambda / d_KE).
compose
  Adds the time counter and a strip of lambda and d_KE (K295-E310 salt bridge) with a cursor, then ffmpeg -> mp4.
"""
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CORE = '266-272 282-400 433-510'
REGIONS = {'P-loop': (273, 281), 'αC helix': (304, 318), 'hinge': (338, 344), 'A-loop': (404, 432),
           'C-terminal tail': (516, 533)}


def fib_sphere(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.c_[np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)]


def kabsch(P, Q):
    """Rotation R and translation so that (P - p0) @ R + q0 fits Q."""
    p0, q0 = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - p0).T @ (Q - q0))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt, p0, q0


def prep(run, stride):
    import MDAnalysis as mda
    from MDAnalysis.lib.distances import minimize_vectors
    u = mda.Universe(f'{run}/prod.gro', f'{run}/prod.xtc')
    sel = u.select_atoms('(protein and not name H*) or (resname LIG and not name H*)')
    prot = sel.select_atoms('protein')
    lig = sel.select_atoms('resname LIG')
    ca = prot.select_atoms('name CA')
    ca_of_res = {r: i for i, r in enumerate(ca.resids)}
    res_ix = np.array([ca_of_res[r] for r in prot.resids])
    core = np.isin(ca.resids, np.concatenate([np.arange(int(a), int(b) + 1) for a, b in
                                              (s.split('-') for s in CORE.split())]))
    pocket = prot.select_atoms('name CA and resid 273 295 310 338 341 393 404')
    pk_ix = np.array([list(ca.resids).index(r) for r in pocket.resids])

    def whole(box):
        c = ca.positions
        d = minimize_vectors(np.diff(c, axis=0), box)
        c = np.vstack([c[:1], c[0] + np.cumsum(d, 0)])
        p = c[res_ix] + minimize_vectors(prot.positions - ca.positions[res_ix], box)
        pc = c[pk_ix].mean(0)
        l0 = pc + minimize_vectors(lig.positions[:1] - pc, box)
        lp = l0 + minimize_vectors(lig.positions - lig.positions[:1], box)
        return np.vstack([p, lp]), c

    frames, cas, t = [], [], []
    for ts in u.trajectory[::stride]:
        x, c = whole(ts.dimensions)
        frames.append(x)
        cas.append(c)
        t.append(ts.time / 1000.0)
    frames, cas, t = np.array(frames), np.array(cas), np.array(t)
    ref = cas[0][core]
    for k in range(len(frames)):
        R, p0, q0 = kabsch(cas[k][core], ref)
        frames[k] = (frames[k] - p0) @ R + q0
        cas[k] = (cas[k] - p0) @ R + q0
    nP = len(prot)
    resid_all = np.r_[prot.resids, lig.resids]

    # exit direction: open rays from the ligand centre
    dirs = fib_sphere(4000)
    opens = []
    for k in np.linspace(0, len(frames) - 1, 11).astype(int):
        P, L = frames[k][:nP], frames[k][nP:]
        c0 = L.mean(0)
        v = P - c0
        tt = v @ dirs.T                                     # (atoms, dirs)
        d2 = (v ** 2).sum(1)[:, None] - tt ** 2
        blocked = ((tt > 3) & (tt < 35) & (d2 < 2.2 ** 2)).any(0)
        opens.append(dirs[~blocked])
    op = np.vstack(opens)
    exit_dir = op.mean(0)
    spread = np.degrees(np.arccos(np.clip(op @ (exit_dir / np.linalg.norm(exit_dir)), -1, 1)))
    exit_dir /= np.linalg.norm(exit_dir)
    print(f'open directions: {len(op)} of {11 * len(dirs)} rays; |mean| resultant over the 11 frames; '
          f'angle to the mean: median {np.median(spread):.0f} deg, p90 {np.percentile(spread, 90):.0f} deg')
    lig_axis = None
    names = list(lig.names)
    if 'CL' in names and 'O1' in names:
        L0 = frames[0][nP:]
        lig_axis = L0[names.index('O1')] - L0[names.index('CL')]
        lig_axis /= np.linalg.norm(lig_axis)
        print(f'angle between exit direction and the ligand axis CL->O1 (piperazine end): '
              f'{np.degrees(np.arccos(exit_dir @ lig_axis)):.0f} deg')

    # view: y = C-lobe -> N-lobe, x = exit direction projected, z = x cross y (towards the viewer)
    n = cas[0][(ca.resids >= 258) & (ca.resids <= 337)].mean(0)
    cl = cas[0][(ca.resids >= 345) & (ca.resids <= 533)].mean(0)
    y = (n - cl) / np.linalg.norm(n - cl)
    x = exit_dir - exit_dir.dot(y) * y
    x /= np.linalg.norm(x)
    z = np.cross(x, y)
    Rv = np.array([x, y, z])
    o = frames[0][nP:].mean(0)
    frames = (frames - o) @ Rv.T
    cas = (cas - o) @ Rv.T
    e = Rv @ exit_dir
    print(f'exit direction in the view: x {e[0]:.2f} y {e[1]:.2f} z {e[2]:.2f} (z > 0: towards the viewer)')

    os.makedirs(f'{run}/movie', exist_ok=True)
    names_all = np.r_[prot.names, lig.names]
    resn_all = np.r_[prot.resnames, lig.resnames]
    elem = [nm[0] if nm[:2] not in ('CL',) else 'Cl' for nm in names_all]
    with open(f'{run}/movie/traj.pdb', 'w') as f:
        for k, X in enumerate(frames):
            f.write(f'MODEL     {k + 1:4d}\n')
            for i, (a, r, ri, el, p) in enumerate(zip(names_all, resn_all, resid_all, elem, X)):
                rec = 'HETATM' if r == 'LIG' else 'ATOM  '
                ch = 'L' if r == 'LIG' else 'A'
                rn = {'HISE': 'HIS', 'HISH': 'HIS', 'HISD': 'HIS'}.get(r, r)
                f.write(f'{rec}{i + 1:5d} {a:<4s} {rn:>3s} {ch}{ri:4d}    {p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}'
                        f'  1.00  0.00          {el:>2s}\n')
            f.write('ENDMDL\n')

    cv = np.loadtxt(f'{run}/cvs_prod.txt')
    h = open(f'{run}/cvs_prod.txt').readline().split()[1:]
    tc = cv[:, 0] / 1000.0
    lam = np.interp(t, tc, cv[:, h.index('lam_global')])
    dke = np.interp(t, tc, cv[:, h.index('d_KE')])
    labels = {}
    for nm, (a, b) in REGIONS.items():
        m = (ca.resids >= a) & (ca.resids <= b)
        labels[nm] = cas[0][m].mean(0).tolist()
    labels['N-lobe'] = cas[0][(ca.resids >= 258) & (ca.resids <= 300)].mean(0).tolist()
    labels['C-lobe'] = cas[0][(ca.resids >= 440) & (ca.resids <= 500)].mean(0).tolist()
    meta = dict(exit=e.tolist(), lig0=frames[0][nP:].mean(0).tolist(), labels=labels, t=t.tolist(),
                lam=lam.tolist(), d_KE=dke.tolist(), cv_t=tc.tolist(), cv_lam=cv[:, h.index('lam_global')].tolist(),
                cv_dke=cv[:, h.index('d_KE')].tolist(), nframes=len(frames))
    json.dump(meta, open(f'{run}/movie/meta.json', 'w'))
    print(f'wrote {run}/movie/traj.pdb ({len(frames)} frames, {len(names_all)} atoms) and meta.json')


def compose(run, out, fps=25):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image, ImageDraw, ImageFont
    meta = json.load(open(f'{run}/movie/meta.json'))
    frames = sorted(f for f in os.listdir(f'{run}/movie/png') if f.endswith('.png'))
    step = max(1, round(len(meta['t']) / len(frames)))   # movie_render STEP: every step-th state was rendered
    im0 = Image.open(f'{run}/movie/png/{frames[0]}')
    W, H = im0.size
    SH = int(H * 0.26)                                   # strip height
    dpi = 100
    fig, axs = plt.subplots(1, 2, figsize=(W / dpi, SH / dpi), dpi=dpi)
    tc, lam, dke = map(np.array, (meta['cv_t'], meta['cv_lam'], meta['cv_dke']))
    for ax, y, lab, col, ref in [(axs[0], lam, 'global λ', '#2a78d6', 1.0), (axs[1], dke, 'd_KE  K295–E310 (nm)',
                                                                             '#eb6834', 0.40)]:
        ax.plot(tc, y, color=col, lw=1.0)
        ax.axhline(ref, color='#52514e', lw=0.8, ls='--')
        ax.set_xlim(0, tc[-1])
        ax.set_xlabel('t (ns)', fontsize=10)
        ax.set_ylabel(lab, fontsize=10)
        ax.tick_params(labelsize=9)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    axs[0].text(0.99, 0.95, 'state 2 (salt bridge open) ≈ 1', transform=axs[0].transAxes, ha='right', va='top',
                fontsize=8, color='#52514e')
    axs[1].text(0.99, 0.95, 'open > 0.40 nm', transform=axs[1].transAxes, ha='right', va='top', fontsize=8,
                color='#52514e')
    fig.tight_layout(pad=0.6)
    fig.canvas.draw()
    strip = Image.frombuffer('RGBA', fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert('RGB')
    # axes pixel extents for the cursor
    ext = [ax.get_window_extent() for ax in axs]
    plt.close(fig)
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', int(H * 0.035))
        small = ImageFont.truetype('DejaVuSans.ttf', int(H * 0.022))
    except OSError:
        font = small = ImageFont.load_default()
    os.makedirs(f'{run}/movie/composed', exist_ok=True)
    for k, fn in enumerate(frames):
        im = Image.open(f'{run}/movie/png/{fn}').convert('RGB')
        canvas = Image.new('RGB', (W, H + SH), 'white')
        canvas.paste(im, (0, 0))
        canvas.paste(strip, (0, H))
        d = ImageDraw.Draw(canvas)
        t = meta['t'][min(k * step, len(meta['t']) - 1)]
        for e in ext:
            xx = e.x0 + (e.x1 - e.x0) * t / tc[-1]
            d.line([(xx, H + SH - e.y1), (xx, H + SH - e.y0)], fill='#1a1a19', width=2)
        d.text((int(W * 0.02), int(H * 0.03)), f't = {t:5.1f} ns', fill='#1a1a19', font=font)
        d.text((int(W * 0.02), int(H * 0.085)), f'c-Src–dasatinib, bound basin: {tc[-1]:.0f} ns unbiased NPT MD', fill='#52514e',
               font=small)
        d.text((int(W * 0.02), int(H * 0.12)), 'OPLS-AA/L + TIP4P, 300 K; protein + ligand shown, 1 ns running mean',
               fill='#52514e', font=small)
        canvas.save(f'{run}/movie/composed/{k:05d}.png')
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(fps), '-i',
                    f'{run}/movie/composed/%05d.png', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-c:v', 'libx264',
                    '-pix_fmt', 'yuv420p', '-crf', '20', out], check=True)
    print(f'wrote {out} ({len(frames)} frames, {len(frames) / fps:.0f} s)')


if __name__ == '__main__':
    mode = sys.argv[1]
    run = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, 'runs', 'opls_build')
    if mode == 'prep':
        prep(run, int(sys.argv[3]) if len(sys.argv) > 3 else 2)
    elif mode == 'compose':
        compose(run, sys.argv[3] if len(sys.argv) > 3 else os.path.join(HERE, 'figures', 'src_equil_movie.mp4'))

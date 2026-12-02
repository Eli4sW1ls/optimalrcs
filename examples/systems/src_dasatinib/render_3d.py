"""Labelled 3D images of the prepared c-Src / dasatinib system (PyMOL, headless ray tracing).

    pymol -cq render_3d.py -- [runs/equil1] [figures]

Uses the whole-molecule snapshot of the last production frame, written with
    gmx trjconv -s prod.tpr -f prod.gro -pbc mol -center -ur compact -o prod_whole.gro   (centre: Protein, out: System)
Writes:
    src_3d_overview.png  kinase domain: lobes, alphaC, P-loop, hinge, A-loop, loops built by pdbfixer, dasatinib
    src_3d_pocket.png    binding site: K295-E310 salt bridge, gatekeeper T338 + bridging water, hinge H-bonds, CV d
    src_3d_box.png       the simulation box: solvated protein, ions (front half of the box cut away)
Views are set by rotating the coordinates, so model x/y = screen right/up and +z = towards the viewer; labels are
pseudoatoms placed in screen coordinates (orthoscopic camera) in front of the structure, with leader lines.
"""
import os
import sys

import numpy as np
from pymol import cmd

_f = globals().get('__script__') or __file__          # under 'pymol -cq', __file__ is PyMOL's own module
HERE = os.path.dirname(os.path.abspath(_f)) if 'dist-packages' not in _f else os.getcwd()
args = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
RUN = args[0] if args else os.path.join(HERE, 'runs', 'equil1')
OUT = args[1] if len(args) > 1 else os.path.join(HERE, 'figures')
os.makedirs(OUT, exist_ok=True)
WATER_RESID = 13824
GRO = os.path.join(RUN, 'prod_whole.gro')

PAL = dict(blue='0x2a78d6', orange='0xeb6834', aqua='0x1baf7a', yellow='0xeda100', magenta='0xe87ba4',
           green='0x008300', violet='0x6250d6', red='0xe34948', nlobe='0xb9cfe8', clobe='0xd9d8d3', ink='0x1a1a19',
           ink2='0x52514e', ligC='0x3a3a38', water='0x9ec5f4', resC='0x9a9994')
BUILT = [(277, 279), (299, 301), (411, 423)]


def com(sel):
    return np.array(cmd.get_coords(sel)).mean(0)


def rot(axis, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    if axis == 'x':
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def setup():
    cmd.reinitialize()
    cmd.bg_color('white')
    for k, v in PAL.items():
        cmd.set_color(k, [int(v[2:4], 16) / 255, int(v[4:6], 16) / 255, int(v[6:8], 16) / 255])
    for k, v in dict(orthoscopic=1, ray_opaque_background=1, antialias=2, ray_trace_mode=1, ray_trace_gain=0.04,
                     ray_shadows=0, ambient=0.4, specular=0.1, cartoon_fancy_helices=1, stick_radius=0.18,
                     label_font_id=7, dash_gap=0.25, dash_radius=0.07, depth_cue=0).items():
        cmd.set(k, v)
    cmd.set('label_color', 'ink')
    cmd.set('dash_color', 'ink')
    cmd.set('label_bg_color', 'white')
    cmd.set('label_bg_transparency', 0.15)
    _NLAB[0] = 0


def load(mode, extra=None, keep_h_water=True, origin='sys and resn LIG'):
    """Load the snapshot and rotate it: overview/box = cleft view, pocket = ligand axis horizontal."""
    cmd.load(GRO, 'sys')
    cmd.remove('sys and hydro' + (f' and not (resn SOL and resi {WATER_RESID})' if keep_h_water else ''))
    n = com('sys and polymer and name CA and resi 258-337')
    c = com('sys and polymer and name CA and resi 345-533')
    y = (n - c) / np.linalg.norm(n - c)
    lig_axis = com('sys and resn LIG and name O1') - com('sys and resn LIG and name CL')
    if mode == 'pocket':
        x = lig_axis - lig_axis.dot(y) * y
        x /= np.linalg.norm(x)
        z = np.cross(x, y)
    else:
        z = lig_axis - lig_axis.dot(y) * y
        z /= np.linalg.norm(z)
        x = np.cross(y, z)
    R = np.array([x, y, z])
    if extra is not None:
        R = extra @ R
    o = com(origin)
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = -R @ o
    cmd.transform_selection('sys', M.flatten().tolist(), homogenous=1)


_NLAB = [0]


def label(xyz, text, size, color='ink', anchor=None, frac=0.82, end=None):
    """Label at screen position xyz (z in front); optional leader line from anchor to end (default: frac of the
    way to the label)."""
    _NLAB[0] += 1
    name = f'lab{_NLAB[0]}'
    cmd.pseudoatom(name, pos=[float(v) for v in xyz], label=text)
    cmd.hide('everything', name)
    cmd.show('labels', name)
    cmd.set('label_size', size, name)
    cmd.set('label_color', color, name)
    if anchor is not None:
        a = np.asarray(anchor, float)
        e = np.asarray(end, float) if end is not None else a + frac * (np.asarray(xyz, float) - a)
        cmd.pseudoatom(name + 'a', pos=a.tolist())
        cmd.pseudoatom(name + 'e', pos=e.tolist())
        cmd.hide('everything', name + 'a or ' + name + 'e')
        cmd.distance(name + 'd', name + 'a', name + 'e')
        cmd.hide('labels', name + 'd')
        cmd.set('dash_gap', 0.0, name + 'd')
        cmd.set('dash_radius', 0.06, name + 'd')
        cmd.set('dash_color', 'ink2', name + 'd')


def callouts(items, x_left, x_right, z, size, min_dy, x_split):
    """Two label columns at x_left / x_right; each label at its anchor's height, pushed apart by min_dy.
    items: (anchor xyz, text, color[, side]) -- side 'L'/'R' overrides the split at x_split."""
    cols = {'L': [], 'R': []}
    for it in items:
        side = it[3] if len(it) > 3 else ('L' if it[0][0] < x_split else 'R')
        cols[side].append(it)
    for side, its in cols.items():
        its.sort(key=lambda it: -it[0][1])
        ys = []
        for it in its:
            y = it[0][1]
            if ys and y > ys[-1] - min_dy:
                y = ys[-1] - min_dy
            ys.append(y)
        for it, y in zip(its, ys):
            a, text, color = np.asarray(it[0], float), it[1], it[2]
            half = 0.30 * len(text) * abs(size)
            x = x_left if side == 'L' else x_right
            tx = x - half - 0.5 if side == 'L' else x + half + 0.5
            label([tx, y, z], text, size, color=color, anchor=a, end=[x, y, z])


def callout_rows(items, y_split, gap, z, size, pad=1.0):
    """Two label rows, above and below y_split; labels spread along x in anchor order, no overlap."""
    rows = {'T': [it for it in items if it[0][1] >= y_split], 'B': [it for it in items if it[0][1] < y_split]}
    for side, its in rows.items():
        if not its:
            continue
        its.sort(key=lambda it: it[0][0])
        ys = [it[0][1] for it in its]
        y = (max(ys) + gap) if side == 'T' else (min(ys) - gap)
        half = [0.28 * len(it[1]) * abs(size) for it in its]
        xs = [it[0][0] for it in its]
        for i in range(1, len(xs)):                       # push right until no overlap
            xs[i] = max(xs[i], xs[i - 1] + half[i - 1] + half[i] + pad)
        shift = (np.mean([it[0][0] for it in its]) - np.mean(xs))   # re-centre the row on its anchors
        for it, x in zip(its, xs):
            label([x + shift, y, z], it[1], size, color=it[2], anchor=np.asarray(it[0], float),
                  end=[x + shift, y - 0.35 * abs(size) if side == 'T' else y + 0.45 * abs(size), z])


def finish(fname, sel, w, h, buffer, slab=None):
    cmd.reset()
    cmd.zoom(sel, buffer)
    if slab is None:
        cmd.clip('slab', 400)
    else:
        cmd.clip('slab', slab[0], slab[1])
    cmd.ray(w, h)
    cmd.png(os.path.join(OUT, fname), dpi=300)
    print('wrote', fname)


def overview():
    setup()
    load('pocket', extra=rot('x', 15))
    cmd.create('prot', 'sys and polymer')
    cmd.create('lig', 'sys and resn LIG')
    cmd.delete('sys')
    cmd.hide('everything')
    cmd.dss('prot')
    cmd.show('cartoon', 'prot')
    cmd.color('nlobe', 'prot and resi 258-337')
    cmd.color('clobe', 'prot and resi 338-533')
    regions = [('P-loop', 273, 281, 'aqua'), ('αC helix', 304, 318, 'orange'), ('hinge', 338, 344, 'yellow'),
               ('A-loop', 404, 432, 'violet')]
    for _, a, b, col in regions:
        cmd.color(col, f'prot and resi {a}-{b}')
    for a, b in BUILT:
        cmd.color('red', f'prot and resi {a}-{b}')
    cmd.show('sticks', 'lig')
    cmd.show('spheres', 'lig')
    cmd.set('sphere_scale', 0.25, 'lig')
    cmd.set('stick_radius', 0.2, 'lig')
    cmd.color('ligC', 'lig and elem C')
    cmd.util.cnc('lig')
    ca = np.array(cmd.get_coords('prot and name CA'))
    cen = ca.mean(0)
    front = ca[:, 2].max() + 15

    def anc(sel):
        p = np.array(cmd.get_coords(sel))
        a = p.mean(0)
        a[2] = p[:, 2].max() + 1
        return a
    items = [(anc('prot and name CA and resi 258-266+282-295'), 'N-lobe', 'ink'),
             (anc('prot and name CA and resi 440-500'), 'C-lobe', 'ink'),
             (anc('prot and name CA and resi 273-276+280-281'), 'P-loop', 'aqua'),
             (anc('prot and name CA and resi 306-316'), 'αC helix', 'orange'),
             (anc('prot and name CA and resi 339-343'), 'hinge', 'yellow'),
             (anc('prot and name CA and resi 404-410+424-432'), 'A-loop', 'violet'),
             (anc('lig'), 'dasatinib', 'ink')]
    for a, b in BUILT:
        items.append((anc(f'prot and name CA and resi {a}-{b}'), f'built {a}–{b}', 'red'))
    callouts(items, ca[:, 0].min() - 4, ca[:, 0].max() + 4, front, -3.0, 5.0, cen[0])
    label([cen[0], ca[:, 1].max() + 9, front], 'c-Src kinase domain + dasatinib (last production frame)', -3.0,
          color='ink2')
    finish('src_3d_overview.png', 'prot or lab*', 2400, 1800, 1)


def pocket():
    setup()
    load('pocket', extra=rot('x', 20))
    res = '295+310+338+339+341+404+405'
    cmd.create('prot', 'sys and polymer')
    cmd.create('lig', 'sys and resn LIG')
    cmd.create('wat', f'sys and resn SOL and resi {WATER_RESID}')
    cmd.delete('sys')
    cmd.hide('everything')
    cmd.dss('prot')
    cmd.show('cartoon', 'prot')
    cmd.set('cartoon_transparency', 0.75)
    cmd.color('clobe', 'prot')
    cmd.color('nlobe', 'prot and resi 258-337')
    cmd.color('orange', 'prot and resi 304-318')
    cmd.color('yellow', 'prot and resi 338-344')
    side = f'prot and resi {res} and not name N+C+O'
    cmd.show('sticks', side + ' or (prot and resi 341 and name N+O+CA+C) or (prot and resi 339 and name O+C+CA)')
    cmd.set('cartoon_side_chain_helper', 0)
    cmd.color('resC', f'prot and resi {res} and elem C')
    cmd.util.cnc(f'prot and resi {res}')
    cmd.show('sticks', 'lig')
    cmd.set('stick_radius', 0.22, 'lig')
    cmd.color('ligC', 'lig and elem C')
    cmd.util.cnc('lig')
    cmd.show('spheres', 'wat and name OW')
    cmd.set('sphere_scale', 0.32, 'wat')
    cmd.show('sticks', 'wat')
    cmd.color('blue', 'wat and name OW')
    cmd.color('white', 'wat and hydro')
    pairs = [('prot and resi 338 and name OG1', 'lig and name N2'),
             ('wat and name OW', 'prot and resi 338 and name OG1'), ('wat and name OW', 'lig and name N2'),
             ('prot and resi 341 and name N', 'lig and name N1'), ('prot and resi 341 and name O', 'lig and name N')]
    ke = min((cmd.get_distance('prot and resi 295 and name NZ', f'prot and resi 310 and name {o}'), o)
             for o in ('OE1', 'OE2'))[1]
    pairs.append(('prot and resi 295 and name NZ', f'prot and resi 310 and name {ke}'))
    for a, b in pairs:
        cmd.distance('hb', a, b)
    cmd.hide('labels', 'hb')
    cmd.set('dash_color', 'ink', 'hb')
    # CV d = |COM(M341 N,O) - COM(lig N,N1)|
    cmd.pseudoatom('cA', selection='prot and resi 341 and name N+O')
    cmd.pseudoatom('cB', selection='lig and name N+N1')
    cmd.hide('everything', 'cA or cB')
    cmd.show('spheres', 'cA or cB')
    cmd.set('sphere_scale', 0.18, 'cA or cB')
    cmd.color('magenta', 'cA or cB')
    cmd.distance('dcv', 'cA', 'cB')
    cmd.hide('labels', 'dcv')
    cmd.set('dash_color', 'magenta', 'dcv')
    cmd.set('dash_radius', 0.10, 'dcv')
    cmd.set('dash_gap', 0.0, 'dcv')
    view = f'lig or wat or (prot and resi {res} and not name N+C+O)'
    mn, mx = np.array(cmd.get_extent(view))
    lc = com('lig')
    front = lc[2] + 10            # inside the clipping slab (+-13 A around the ligand)
    items = [('prot and resi 295 and name NZ', 'K295', 'ink'), ('prot and resi 310 and name CD', 'E310 (αC)', 'ink'),
             ('prot and resi 338 and name OG1', 'T338 (gatekeeper)', 'ink'),
             ('prot and resi 339 and name O', 'E339 O', 'ink'), ('prot and resi 341 and name SD', 'M341 (hinge)', 'ink'),
             ('prot and resi 404 and name CG', 'D404', 'ink'), ('prot and resi 405 and name CZ', 'F405 (DFG)', 'ink'),
             ('wat and name OW', 'bridging water', 'blue'), ('lig and name CL', 'dasatinib', 'ink'),
             ('cA or cB', 'CV d', 'magenta')]
    callout_rows([(com(sel), text, col) for sel, text, col in items], lc[1], 3.0, front, -0.95)
    finish('src_3d_pocket.png', view + ' or lab*', 2000, 1300, 1.5, slab=(26, 'lig'))


def box():
    setup()
    load('box', keep_h_water=False, origin='sys and polymer')
    with open(GRO) as fh:
        fh.readline()
        n_atoms = int(fh.readline())
    cmd.create('prot', 'sys and polymer')
    cmd.create('lig', 'sys and resn LIG')
    cmd.create('wat', 'sys and resn SOL and name OW')
    cmd.create('na', 'sys and resn NA')
    cmd.create('cl', 'sys and resn CL')
    n_wat, n_na, n_cl = cmd.count_atoms('wat'), cmd.count_atoms('na'), cmd.count_atoms('cl')
    full_mn, full_mx = np.array(cmd.get_extent('wat'))
    cmd.delete('sys')
    # cut away the half of the box in front of the protein centre (along the box frame before the tilt)
    cmd.remove('wat and z > 0')
    cmd.remove('(na or cl) and z > 0')
    # then tilt everything so the cut face is seen at an angle
    M = np.eye(4)
    M[:3, :3] = rot('x', 20) @ rot('y', -25)
    for obj in ('prot', 'lig', 'wat', 'na', 'cl'):
        cmd.transform_selection(obj, M.flatten().tolist(), homogenous=1)
    full_mn, full_mx = np.array(cmd.get_extent('all'))
    cmd.hide('everything')
    cmd.dss('prot')
    cmd.show('cartoon', 'prot')
    cmd.color('nlobe', 'prot and resi 258-337')
    cmd.color('clobe', 'prot and resi 338-533')
    cmd.color('orange', 'prot and resi 304-318')
    cmd.color('violet', 'prot and resi 404-432')
    cmd.show('spheres', 'lig')
    cmd.color('ligC', 'lig and elem C')
    cmd.util.cnc('lig')
    cmd.show('spheres', 'wat')
    cmd.set('sphere_scale', 0.22, 'wat')
    cmd.color('0xcde2fb', 'wat')
    cmd.show('spheres', 'na or cl')
    cmd.set('sphere_scale', 0.55, 'na or cl')
    cmd.color('yellow', 'na')
    cmd.color('green', 'cl')
    mn, mx = np.array(cmd.get_extent('wat'))
    front = full_mx[2] + 10
    pc, lc = com('prot'), com('lig')
    label([pc[0], mx[1] + 7, front], f'{n_atoms:,} atoms, truncated dodecahedron; front half of the water cut away',
          -3.4, color='ink2')
    label([mn[0] + 6, pc[1] + 14, front], 'c-Src kinase domain', -3.4, anchor=com('prot and name CA and resi 258-300'))
    label([mx[0] - 4, lc[1] + 12, front], 'dasatinib', -3.4, anchor=lc)
    w = np.array(cmd.get_coords('wat'))
    wa = w[np.argmin(w[:, 0] + w[:, 1])]
    label([mn[0] + 10, mn[1] - 4, front], f'TIP3P water ({n_wat:,})', -3.4, color='blue', anchor=wa)
    ions = np.array(cmd.get_coords('na'))
    ia = ions[np.argmax(ions[:, 0] - ions[:, 1])]
    label([mx[0] - 8, mn[1] - 4, front], f'Na⁺ {n_na} (yellow) / Cl⁻ {n_cl} (green), 0.15 M', -3.4, anchor=ia)
    finish('src_3d_box.png', 'wat or lab*', 2000, 1800, 1)


overview()
pocket()
box()

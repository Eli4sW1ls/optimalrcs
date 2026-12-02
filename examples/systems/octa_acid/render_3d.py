"""Labelled 3D images of the octa-acid host-guest system (PyMOL, headless ray tracing).

    pymol -cq render_3d.py -- [runs] [figures]

Needs <runs>/bound/conf.gro + conf_template.pdb (built by build_system.py), <runs>/unbound/conf.gro, and for the box
image <runs>/bound/npt_whole.gro (gmx trjconv -pbc mol -center -ur compact, centre Host, output System).  Writes:
    oa_3d_bound.png    OAH host (front half cut away) with G4 in the published bound pose; axis points v1..v8, d_z
    oa_3d_unbound.png  the unbound start (published u.gro): guest in solution, bowl filled with water
    oa_3d_box.png      the solvated bound system (rhombic dodecahedron), front half of the water cut away
Coordinates are put in the host template frame (host axis = screen up), as used by oa_orderp.py.
"""
import os
import sys

import numpy as np
from pymol import cmd

_f = globals().get('__script__') or __file__          # under 'pymol -cq', __file__ is PyMOL's own module
HERE = os.path.dirname(os.path.abspath(_f)) if 'dist-packages' not in _f else os.getcwd()
args = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
RUNS = args[0] if args else os.path.join(HERE, 'runs')
OUT = args[1] if len(args) > 1 else os.path.join(HERE, 'figures')
os.makedirs(OUT, exist_ok=True)
TEMPLATE = os.path.join(RUNS, 'bound', 'conf_template.pdb')
V_XY, V_Z = np.array([20.136, 20.136]), 20.0 + 2.5 * np.arange(8)          # Angstrom, template frame
PAL = dict(blue='0x2a78d6', orange='0xeb6834', aqua='0x1baf7a', yellow='0xeda100', magenta='0xe87ba4',
           violet='0x6250d6', red='0xe34948', ink='0x1a1a19', ink2='0x52514e', hostC='0xb9b8b2', guestC='0x3a3a38',
           water='0x9ec5f4', brown='0x8c3b1e')


def setup():
    cmd.reinitialize()
    cmd.bg_color('white')
    for k, v in PAL.items():
        cmd.set_color(k, [int(v[2:4], 16) / 255, int(v[4:6], 16) / 255, int(v[6:8], 16) / 255])
    for k, v in dict(orthoscopic=1, ray_opaque_background=1, antialias=2, ray_trace_mode=1, ray_trace_gain=0.04,
                     ray_shadows=0, ambient=0.4, specular=0.1, label_font_id=7, depth_cue=0, stick_radius=0.16,
                     sphere_scale=0.25, transparency_mode=1).items():
        cmd.set(k, v)
    cmd.set('label_color', 'ink')
    cmd.set('label_bg_color', 'white')
    cmd.set('label_bg_transparency', 0.15)
    _N[0] = 0


_N = [0]


def label(xyz, text, size, anchor=None, color='ink', side='R'):
    _N[0] += 1
    name = f'lab{_N[0]}'
    half = 0.19 * len(text) * abs(size)
    tx = xyz[0] + (half + 0.6 if side == 'R' else -half - 0.6) if anchor is not None else xyz[0]
    cmd.pseudoatom(name, pos=[float(tx), float(xyz[1]), float(xyz[2])], label=text)
    cmd.hide('everything', name)
    cmd.show('labels', name)
    cmd.set('label_size', size, name)
    cmd.set('label_color', color, name)
    if anchor is not None:
        cmd.pseudoatom(name + 'a', pos=[float(v) for v in anchor])
        cmd.pseudoatom(name + 'e', pos=[float(xyz[0]), float(xyz[1]), float(xyz[2])])
        cmd.hide('everything', name + 'a or ' + name + 'e')
        cmd.distance(name + 'd', name + 'a', name + 'e')
        cmd.hide('labels', name + 'd')
        cmd.set('dash_gap', 0.0, name + 'd')
        cmd.set('dash_radius', 0.05, name + 'd')
        cmd.set('dash_color', 'ink2', name + 'd')


def where(sel, cond, by_res=False):
    """Selection string of the atoms of sel whose coordinates satisfy cond(xyz) -> bool array (optionally whole
    residues).  PyMOL selections have no coordinate algebra, so this is done in numpy."""
    m = cmd.get_model(sel)
    if not m.atom:
        return 'none'
    xyz = np.array([a.coord for a in m.atom])
    ok = cond(xyz)
    if by_res:
        res = sorted({m.atom[i].resi for i in np.flatnonzero(ok)}, key=int)
        return f'({sel.split(" and ")[0]} and resi ' + '+'.join(res) + ')' if res else 'none'
    ids = [str(m.atom[i].id) for i in np.flatnonzero(ok)]
    return f'({sel.split(" and ")[0]} and id ' + '+'.join(ids) + ')' if ids else 'none'


def template_transform(obj):
    """Fit the 40 template host atoms onto conf_template.pdb, then shift so that v1 is the origin and rotate
    template z -> screen y (host axis up), template x -> screen x."""
    idx, txyz = [], []
    for line in open(TEMPLATE):
        if line.startswith(('ATOM', 'HETATM')):
            idx.append(int(line[6:11]))
            txyz.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    txyz = np.array(txyz)
    P = np.array([cmd.get_coords(f'{obj} and id {i}')[0] for i in idx])
    Pc, Qc = P.mean(0), txyz.mean(0)
    U, _, Vt = np.linalg.svd((P - Pc).T @ (txyz - Qc))
    R = U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    S = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)      # template (x, y, z) -> screen (x, z, -y)
    v1 = np.array([V_XY[0], V_XY[1], V_Z[0]])
    # x_screen = S ((x - Pc) R + Qc - v1)  ->  4x4 with rotation S R^T (row-vector form transposed)
    M = np.eye(4)
    M[:3, :3] = S @ R.T
    M[:3, 3] = S @ (Qc - v1 - Pc @ R)
    cmd.transform_selection(obj, M.flatten().tolist(), homogenous=1)


def style_complex(obj, cut=True):
    cmd.alter(f'{obj} and resn MOL and name Br*', 'elem="Br"')     # .gro has no elements; 'Br1' is guessed as B
    cmd.create('host', f'{obj} and resn CLP')
    cmd.create('guest', f'{obj} and resn MOL')
    cmd.hide('everything')
    cmd.show('sticks', 'host')
    cmd.color('hostC', 'host and elem C')
    cmd.color('red', 'host and elem O')
    cmd.color('white', 'host and elem H')
    if cut:
        cmd.remove(where('host', lambda x: x[:, 2] > 1.2))      # cut away the front half of the bowl
    cmd.show('sticks', 'guest')
    cmd.show('spheres', 'guest')
    cmd.set('sphere_scale', 0.28, 'guest')
    cmd.set('stick_radius', 0.2, 'guest')
    cmd.color('guestC', 'guest and elem C')
    cmd.color('red', 'guest and elem O')
    cmd.color('white', 'guest and elem H')
    cmd.color('brown', 'guest and elem Br')
    cmd.set('sphere_scale', 0.45, 'guest and elem Br')


def axis_points():
    for i, z in enumerate(V_Z - V_Z[0]):
        cmd.pseudoatom(f'v{i + 1}', pos=[0.0, float(z), 0.0])
    cmd.hide('everything', 'v*')
    cmd.show('spheres', 'v*')
    cmd.set('sphere_scale', 0.32, 'v*')
    cmd.color('aqua', 'v*')
    cmd.pseudoatom('ax0', pos=[0.0, -3.0, 0.0])
    cmd.pseudoatom('ax1', pos=[0.0, 20.0, 0.0])
    cmd.hide('everything', 'ax0 or ax1')
    cmd.distance('axis', 'ax0', 'ax1')
    cmd.hide('labels', 'axis')
    cmd.set('dash_color', 'aqua', 'axis')
    cmd.set('dash_gap', 0.35, 'axis')
    cmd.set('dash_radius', 0.06, 'axis')


def finish(fname, sel, w, h, buffer):
    cmd.reset()
    cmd.zoom(sel, buffer)
    cmd.clip('slab', 300)
    cmd.ray(w, h)
    path = os.path.join(OUT, fname)
    cmd.png(path, dpi=300)
    autocrop(path)
    print('wrote', fname)


def autocrop(path, margin=40):
    """Trim the white border PyMOL's spherical zoom leaves around the content."""
    try:
        from PIL import Image, ImageChops
    except ImportError:
        return
    im = Image.open(path).convert('RGB')
    bbox = ImageChops.difference(im, Image.new('RGB', im.size, (255, 255, 255))).getbbox()
    if bbox:
        x0, y0, x1, y1 = bbox
        im.crop((max(0, x0 - margin), max(0, y0 - margin), min(im.width, x1 + margin),
                 min(im.height, y1 + margin))).save(path, dpi=(300, 300))


def bound():
    setup()
    cmd.load(os.path.join(RUNS, 'bound', 'conf.gro'), 'sys')
    cmd.remove('sys and resn WAT+Na*')
    template_transform('sys')
    style_complex('sys')
    axis_points()
    g = np.array(cmd.get_coords('guest'))
    lc = np.array(cmd.get_coords('guest and id 1-11')).mean(0)
    cmd.pseudoatom('gc', pos=lc.tolist())
    cmd.hide('everything', 'gc')
    cmd.show('spheres', 'gc')
    cmd.set('sphere_scale', 0.3, 'gc')
    cmd.color('magenta', 'gc')
    cmd.pseudoatom('gz', pos=[0.0, float(lc[1]), 0.0])
    cmd.hide('everything', 'gz')
    cmd.distance('dz', 'v1', 'gz')
    cmd.hide('labels', 'dz')
    cmd.set('dash_color', 'magenta', 'dz')
    cmd.set('dash_gap', 0.0, 'dz')
    cmd.set('dash_radius', 0.09, 'dz')
    h = np.array(cmd.get_coords('host'))
    xr, xl, front = h[:, 0].max() + 1.5, h[:, 0].min() - 1.5, 30
    br = cmd.get_coords('guest and elem Br')[0]
    coo = np.array(cmd.get_coords('guest and name O1+O2')).mean(0)
    rim = h[np.argmax(h[:, 1] - 0.3 * np.abs(h[:, 0]))]
    carbox = np.array(cmd.get_coords('host and elem O'))
    co = carbox[np.argmax(carbox[:, 0] - 0.5 * carbox[:, 1])]
    deep = [0.0, -0.5, 0.0]
    items_r = [(coo, 'guest carboxylate (−1)', 'ink'), (br, 'Br', 'brown'),
               (lc, 'guest carbon centre', 'magenta'), (co, 'host carboxylates (8 × COO⁻, −8)', 'ink')]
    ys = [13.0, 9.5, 6.0, -7.0]
    for (a, t, c), y in zip(items_r, ys):
        label([xr, y, front], t, -1.9, anchor=[a[0], a[1], front - 2], color=c)
    items_l = [([0, 17.5, 0], 'v1 … v8: water-count points\n(published CVs, 0.25 nm apart)', 'aqua'),
               ([0, 3.0, 0], 'd_z (λ): height of the guest\ncentre above v1', 'magenta'),
               (deep, 'deep cavity (dry in B0, one water in B1)', 'ink')]
    for (a, t, c), y in zip(items_l, [17.5, 3.0, -3.0]):
        label([xl, y, front], t.split('\n')[0], -1.9, anchor=[a[0], a[1], front - 2], color=c, side='L')
        if '\n' in t:
            label([xl - 0.19 * len(t.split('\n')[0]) * 1.9 - 0.6, y - 2.2, front], t.split('\n')[1], -1.9, color=c)
    label([0, 21.5, front], 'portal (open to the solvent)', -1.9)
    label([0, -9.5, front], 'OAH (octa-acid) host, front half cut away + guest G4 = 4-bromoadamantane-1-carboxylate'
          ' (published bound pose, GAFF/RESP)', -1.5, color='ink2')
    finish('oa_3d_bound.png', 'host or guest or v* or lab*', 2400, 1800, 1)


def unbound():
    setup()
    cmd.load(os.path.join(RUNS, 'unbound', 'conf.gro'), 'sys')
    template_transform('sys')
    hostz = np.array(cmd.get_coords('sys and resn CLP'))
    cmd.remove('sys and resn Na*')
    cmd.create('wat', where('sys and resn WAT and name O',
                            lambda x: (x[:, 0] ** 2 + x[:, 2] ** 2 < 4.5 ** 2) & (x[:, 1] > -2.5) & (x[:, 1] < 6.2),
                            by_res=True))
    cmd.select('near', 'byres (sys and resn WAT within 4 of (sys and resn MOL))')
    cmd.create('watg', 'near')
    style_complex('sys')
    cmd.show('sticks', 'wat or watg')
    cmd.show('spheres', '(wat or watg) and name O')
    cmd.set('sphere_scale', 0.22, 'wat or watg')
    cmd.color('blue', '(wat or watg) and name O')
    cmd.color('white', '(wat or watg) and hydro')
    axis_points()
    h = np.array(cmd.get_coords('host'))
    g = np.array(cmd.get_coords('guest')).mean(0)
    w = np.array(cmd.get_coords('wat and name O'))
    xr, front = max(h[:, 0].max(), g[0]) + 3, 40
    label([xr, g[1] + 2, front], 'guest G4 in solution (published u.gro)', -1.9, anchor=[g[0], g[1], front - 2])
    if len(w):
        label([xr, w[:, 1].mean() - 2, front], f'{len(w)} waters in the host bowl', -1.9, color='blue',
              anchor=[w[0, 0], w[0, 1], front - 2])
    label([0, min(h[:, 1].min(), g[1]) - 4, front], 'unbound start: the empty bowl is filled with water', -1.6,
          color='ink2')
    finish('oa_3d_unbound.png', 'host or guest or lab* or wat', 2400, 1800, 1.5)


def box():
    setup()
    gro = os.path.join(RUNS, 'bound', 'npt_whole.gro')
    cmd.load(gro, 'sys')
    n_atoms = int(open(gro).read().splitlines()[1])
    template_transform('sys')
    cmd.remove('sys and hydro')
    hc = np.array(cmd.get_coords('sys and resn CLP')).mean(0)
    cmd.create('wat', where('sys and resn WAT', lambda x: x[:, 2] < hc[2]))
    cmd.create('na', 'sys and resn Na*')
    n_wat = cmd.count_atoms('sys and resn WAT')
    style_complex('sys', cut=False)
    cmd.show('spheres', 'host')
    cmd.set('sphere_scale', 1.0, 'host')
    cmd.set('sphere_scale', 1.0, 'guest')
    cmd.show('spheres', 'wat')
    cmd.set('sphere_scale', 0.3, 'wat')
    cmd.color('0xcde2fb', 'wat')
    cmd.show('spheres', 'na')
    cmd.set('sphere_scale', 0.6, 'na')
    cmd.color('violet', 'na')
    M = np.eye(4)
    M[:3, :3] = np.array([[1, 0, 0], [0, np.cos(0.35), -np.sin(0.35)], [0, np.sin(0.35), np.cos(0.35)]])
    for o in ('host', 'guest', 'wat', 'na'):
        cmd.transform_selection(o, M.flatten().tolist(), homogenous=1)
    a = np.array(cmd.get_coords('wat'))
    front = a[:, 2].max() + 30
    na = np.array(cmd.get_coords('na'))
    i = np.argmax(na[:, 0])
    label([0, a[:, 1].max() + 4, front], f'{n_atoms:,} atoms: OAH + G4, {n_wat:,} TIP3P waters, '
          f'{cmd.count_atoms("na")} Na⁺ (rhombic dodecahedron, 1.6 nm clearance; back half of the water shown)',
          -3.4, color='ink2')
    label([a[:, 0].max() + 3, na[i, 1], front], 'Na⁺', -3.4, anchor=[na[i, 0], na[i, 1], front - 2], color='violet')
    hc = np.array(cmd.get_coords('host')).mean(0)
    label([a[:, 0].max() + 3, hc[1] + 6, front], 'host + guest', -3.4, anchor=[hc[0], hc[1], front - 2])
    finish('oa_3d_box.png', 'wat or lab*', 2400, 2000, 1)


bound()
unbound()
box()

"""Labelled 3D images of the hydrophobic cavity + C60 system (PyMOL, headless ray tracing).

    pymol -cq render_3d.py -- [runs/free1] [figures]

Needs <run>/em.gro (or conf.gro) and <run>/geometry.json from build.py / run_equil.sh.  Writes:
    cavity_3d_section.png  slab through the pocket axis (x horizontal, z up): wall, cavity atoms, C60, water, vacuum
    cavity_3d_oblique.png  the wall surface from above at an angle: pocket, cavity-atom shell, C60 (water hidden)
"""
import json
import os
import sys

import numpy as np
from pymol import cmd

_f = globals().get('__script__') or __file__          # under 'pymol -cq', __file__ is PyMOL's own module
HERE = os.path.dirname(os.path.abspath(_f)) if 'dist-packages' not in _f else os.getcwd()
args = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
RUN = args[0] if args else os.path.join(HERE, 'runs', 'free1')
OUT = args[1] if len(args) > 1 else os.path.join(HERE, 'figures')
os.makedirs(OUT, exist_ok=True)
GRO = next(os.path.join(RUN, f) for f in ('em.gro', 'conf.gro') if os.path.exists(os.path.join(RUN, f)))
GEO = json.load(open(os.path.join(RUN, 'geometry.json')))
PAL = dict(blue='0x2a78d6', orange='0xeb6834', ink='0x1a1a19', ink2='0x52514e', wall='0xc9c8c3', lig='0x3a3a38',
           water='0x86b6ef')


def setup():
    cmd.reinitialize()
    cmd.bg_color('white')
    for k, v in PAL.items():
        cmd.set_color(k, [int(v[2:4], 16) / 255, int(v[4:6], 16) / 255, int(v[6:8], 16) / 255])
    for k, v in dict(orthoscopic=1, ray_opaque_background=1, antialias=2, ray_trace_mode=1, ray_trace_gain=0.03,
                     ray_shadows=0, ambient=0.45, specular=0.1, label_font_id=7, depth_cue=0,
                     stick_radius=0.12).items():
        cmd.set(k, v)
    cmd.set('label_color', 'ink')
    cmd.set('label_bg_color', 'white')
    cmd.set('label_bg_transparency', 0.15)
    _N[0] = 0


_N = [0]


def label(xyz, text, size, anchor=None):
    _N[0] += 1
    name = f'lab{_N[0]}'
    cmd.pseudoatom(name, pos=[float(v) for v in xyz], label=text)
    cmd.hide('everything', name)
    cmd.show('labels', name)
    cmd.set('label_size', size, name)
    if anchor is not None:
        half = 0.19 * len(text) * abs(size)
        end = [xyz[0] - half - 0.8, xyz[1], xyz[2]]
        cmd.pseudoatom(name + 'a', pos=[float(v) for v in anchor])
        cmd.pseudoatom(name + 'e', pos=end)
        cmd.hide('everything', name + 'a or ' + name + 'e')
        cmd.distance(name + 'd', name + 'a', name + 'e')
        cmd.hide('labels', name + 'd')
        cmd.set('dash_gap', 0.0, name + 'd')
        cmd.set('dash_radius', 0.12, name + 'd')
        cmd.set('dash_color', 'ink2', name + 'd')


def load(R):
    """Load, centre on the pocket centre and rotate with R (rows = screen x, y, z in model coordinates)."""
    cmd.load(GRO, 'sys')
    c = np.array(GEO['pocket_centre']) * 10.0
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = -R @ c
    cmd.transform_selection('sys', M.flatten().tolist(), homogenous=1)
    cmd.remove('sys and resn SOL and name MW')


def style():
    cmd.hide('everything')
    cmd.show('spheres', 'resn WAL+CAV')
    cmd.set('sphere_scale', 0.5, 'resn WAL+CAV')
    cmd.color('wall', 'resn WAL')
    cmd.color('orange', 'resn CAV')
    cmd.show('spheres', 'resn C60')
    cmd.set('sphere_scale', 0.55, 'resn C60')
    cmd.show('sticks', 'resn C60')
    cmd.color('lig', 'resn C60')


def finish(fname, sel, w, h, buffer):
    cmd.reset()
    cmd.zoom(sel, buffer)
    cmd.clip('slab', 500)
    cmd.ray(w, h)
    cmd.png(os.path.join(OUT, fname), dpi=300)
    print('wrote', fname)


def section():
    setup()
    # screen x = model x, screen y = model z, towards viewer = -model y
    load(np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float))
    R = GEO['pocket_radius'] * 10
    cmd.remove('(resn WAL+CAV) and (z > 2.2 or z < -2.2)')          # 0.44 nm thick slab of the wall
    cmd.remove('resn SOL and not byres (resn SOL and name OW and z < 3.5 and z > -3.5)')
    style()
    cmd.show('spheres', 'resn SOL and name OW')
    cmd.set('sphere_scale', 0.3, 'resn SOL')
    cmd.show('sticks', 'resn SOL')
    cmd.color('water', 'resn SOL and name OW')
    cmd.color('white', 'resn SOL and hydro')
    a = np.array(cmd.get_coords('all'))
    wat = np.array(cmd.get_coords('resn SOL and name OW'))
    surf = np.percentile(wat[:, 1], 99.5)
    xmax = a[:, 0].max()
    with open(GRO) as fh:
        lines = fh.readlines()
    Lz = float(lines[-1].split()[2]) * 10 - GEO['pocket_centre'][2] * 10      # box top above the pocket centre
    front = 30
    lx = xmax + 6
    lig = com('resn C60')
    cav = np.array(cmd.get_coords('resn CAV'))
    cav_a = cav[np.argmax(cav[:, 0] - abs(cav[:, 1] + 6))]
    wal = np.array(cmd.get_coords('resn WAL'))
    wal_a = wal[np.argmax(wal[:, 0] - abs(wal[:, 1] + 12))]
    items = [
        ([0, Lz - 6, 0], 'vacuum gap (3 nm) above a free liquid–vapour surface: NVT, no barostat', None),
        ([xmax - 3, surf, 0], 'water surface', [xmax - 3, surf, 0]),
        ([xmax - 3, (surf + 0) / 2, 0], f'TIP4P water slab ({GEO["n_sol"]:,} molecules)', [xmax - 3, surf / 2, 0]),
        (lig, f'C60 (rigid cage, R = {GEO["cage_radius"]:.2f} nm)', lig),
        ([R * 0.7, -R * 0.7, 0], f'pocket: hemisphere R = {GEO["pocket_radius"]:.1f} nm', [R * 0.72, -R * 0.69, 0]),
        (cav_a, f'cavity atoms CAV ({GEO["n_cav"]:,}; attract C60)', cav_a),
        (wal_a, f'frozen LJ wall WAL ({GEO["n_wal"]:,}; repel C60 only)', wal_a),
    ]
    for pos, text, anc in items:
        if anc is None:
            label([0, pos[1], front], text, -3.4)
        else:
            label([lx + 0.19 * len(text) * 2.6 + 1, pos[1], front], text, -3.4, anchor=[anc[0], anc[1], front - 5])
    label([0, a[:, 1].min() - 5, front], 'slab through the pocket axis (0.44 nm of wall, 0.7 nm of water), '
          'periodic in x and y; minimized structure before the water fill', -3.0)
    cmd.pseudoatom('top', pos=[0, Lz, 0])
    cmd.hide('everything', 'top')
    finish('cavity_3d_section.png', 'all', 2400, 2000, 2)


def com(sel):
    return np.array(cmd.get_coords(sel)).mean(0)


def oblique():
    setup()
    # look down on the wall at 55 deg: rotate about x so the surface normal (model z) tilts towards the viewer
    R = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)      # side view (z up) ...
    t = np.radians(50)                                            # ... tilted so the top surface faces the camera
    Rx = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
    load(Rx @ R)
    cmd.remove('resn SOL')
    style()
    lig = com('resn C60')
    cav = np.array(cmd.get_coords('resn CAV'))
    wal = np.array(cmd.get_coords('resn WAL'))
    a = np.array(cmd.get_coords('resn WAL+CAV'))
    front = a[:, 2].max() + 20
    xmax = a[:, 0].max()
    cav_a = cav[np.argmax(cav[:, 2] + 0.3 * cav[:, 0])]
    wal_a = wal[np.argmax(wal[:, 2] + 0.5 * wal[:, 0] - 0.2 * abs(wal[:, 1]))]
    lx = xmax + 4
    for anc, text in [(lig, 'C60 in the pocket'), (cav_a, 'cavity atoms (CAV) around the pocket'),
                      (wal_a, 'wall top surface (WAL)')]:
        label([lx + 0.19 * len(text) * 2.6 + 1, anc[1], front], text, -3.4, anchor=[anc[0], anc[1], front - 5])
    label([0, a[:, 1].max() + 8, front], f'wall {GEO["box"][0]:.1f} × {GEO["box"][1]:.1f} nm (one periodic image), '
          f'HCP lattice {GEO["lattice"]:.2f} nm; water hidden', -3.0)
    finish('cavity_3d_oblique.png', 'all', 2400, 1800, 2)


section()
oblique()

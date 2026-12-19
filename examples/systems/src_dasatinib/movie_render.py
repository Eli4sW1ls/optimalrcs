"""PyMOL frames for movie_equil.py (run 'movie_equil.py prep' first).

    pymol -cq movie_render.py -- [run dir (runs/opls_build)] [first last (all)] [width height (1280 800)]

Reads <run>/movie/traj.pdb + meta.json, writes <run>/movie/png/NNNNN.png. Cartoon coloured as in render_3d.py
(N-lobe / C-lobe, P-loop, αC, hinge, A-loop), the C-terminal tail marked, dasatinib in sticks, the K295-E310 salt
bridge side chains with a dashed line, and the exit direction as an arrow from the ligand. Coordinates are already in
the view frame (x = exit direction, y = N-lobe up), so the camera is the reset view.
"""
import json
import os
import sys

import numpy as np
from pymol import cgo, cmd

_f = globals().get('__script__') or __file__
HERE = os.path.dirname(os.path.abspath(_f)) if 'dist-packages' not in _f else os.getcwd()
args = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]   # pymol may drop the '--'
args = [a for a in args if not a.endswith('movie_render.py')]
RUN = args[0] if args else os.path.join(HERE, 'runs', 'opls_build')
FIRST, LAST = (int(args[1]), int(args[2])) if len(args) > 2 else (1, 0)
W, H = (int(args[3]), int(args[4])) if len(args) > 4 else (1280, 800)
M = f'{RUN}/movie'
TRAJ = os.environ.get('TRAJ', f'{M}/traj.pdb')        # TRAJ=.../traj1.pdb: first frame only, for layout tests
YROT = float(os.environ.get('YROT', 24))              # turn about the vertical: ligand axis and arrow both ~in plane
meta = json.load(open(f'{M}/meta.json'))
os.makedirs(f'{M}/png', exist_ok=True)

PAL = dict(blue='0x2a78d6', orange='0xeb6834', aqua='0x1baf7a', yellow='0xeda100', magenta='0xe87ba4',
           violet='0x6250d6', red='0xe34948', nlobe='0xb9cfe8', clobe='0xd9d8d3', ink='0x1a1a19', ink2='0x52514e',
           ligC='0x3a3a38', tail='0x8f8e89')
cmd.reinitialize()
cmd.bg_color('white')
for k, v in PAL.items():
    cmd.set_color(k, [int(v[2:4], 16) / 255, int(v[4:6], 16) / 255, int(v[6:8], 16) / 255])
for k, v in dict(orthoscopic=1, ray_opaque_background=1, antialias=2, ray_trace_mode=1, ray_trace_gain=0.04,
                 ray_shadows=0, ambient=0.45, specular=0.1, cartoon_fancy_helices=1, stick_radius=0.2,
                 label_font_id=7, dash_gap=0.25, dash_radius=0.08, depth_cue=0, static_singletons=1,
                 cartoon_transparency=0.0, label_outline_color='white').items():
    cmd.set(k, v)
cmd.set('label_color', 'ink')
cmd.set('dash_color', 'ink')

cmd.load(TRAJ, 'sys', multiplex=0, discrete=0)
n = cmd.count_states('sys')
if n > 5:
    cmd.smooth('sys', 1, 5)               # 5-frame window (1 ns at stride 2): removes thermal jitter, keeps drifts
b = np.radians(YROT)
RY = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
T = np.eye(4)
T[:3, :3] = RY
cmd.transform_selection('sys', T.flatten().tolist(), state=0, homogenous=1)
cmd.create('prot', 'sys and polymer', 0, 0)
cmd.create('lig', 'sys and resn LIG', 0, 0)
cmd.delete('sys')
cmd.hide('everything')
cmd.dss('prot', state=1)
cmd.show('cartoon', 'prot')
cmd.color('nlobe', 'prot and resi 258-337')
cmd.color('clobe', 'prot and resi 338-533')
for a, b, col in [(273, 281, 'aqua'), (304, 318, 'orange'), (338, 344, 'yellow'), (404, 432, 'violet'),
                  (516, 533, 'tail')]:
    cmd.color(col, f'prot and resi {a}-{b}')
cmd.show('sticks', 'prot and resi 295+310 and not name N+C+O')
cmd.color('blue', 'prot and resi 295 and name NZ')
cmd.color('red', 'prot and resi 310 and name OE1+OE2')
cmd.show('sticks', 'lig')
cmd.show('spheres', 'lig')
cmd.set('sphere_scale', 0.28, 'lig')
cmd.set('stick_radius', 0.3, 'lig')
cmd.set('cartoon_transparency', 0.3, 'prot and resi 258-337 and not resi 273-281+304-318')
cmd.color('ligC', 'lig and elem C')
cmd.util.cnc('lig')
cmd.color('0x1baf7a', 'lig and elem Cl')
cmd.distance('saltbridge', 'prot and resi 295 and name NZ', 'prot and resi 310 and name CD', state=0)
cmd.hide('labels', 'saltbridge')
cmd.color('ink2', 'saltbridge')

# exit arrow (fixed: the mean open direction of the cleft over the run, see movie_equil.py)
e = RY @ np.array(meta['exit'])
c0 = RY @ np.array(meta['lig0'])
p0, p1, p2 = c0 + 9 * e, c0 + 24 * e, c0 + 30 * e
red = [0.89, 0.29, 0.28]
cmd.load_cgo([cgo.CYLINDER, *p0, *p1, 0.9, *red, *red,
              cgo.CONE, *p1, *p2, 2.2, 0.0, *red, *red, 1.0, 0.0], 'arrow')

# labels in two columns beside the protein (left: αC side, right: hinge/exit side), leader lines to the anchors
ca = np.array(cmd.get_coords('prot and name CA', 1))
front = ca[:, 2].max() + 10
XL, XR = ca[:, 0].min() - 3, ca[:, 0].max() + 3
lines = []


def place(name, xyz, text, size=-2.6, color='ink'):
    cmd.pseudoatom(name, pos=[float(v) for v in xyz], label=text)
    cmd.hide('everything', name)
    cmd.show('labels', name)
    cmd.set('label_size', size, name)
    cmd.set('label_color', color, name)


def anchor(sel):
    p = np.array(cmd.get_coords(sel, 1))
    return p.mean(0)


def column(items, x, side, gap=4.2):
    """items: (name, selection, text, color); labels at screen x, sorted by anchor height, at least gap apart."""
    rows = sorted([(anchor(sel)[1], nm, sel, txt, col) for nm, sel, txt, col in items], reverse=True)
    y_prev = None
    for y, nm, sel, txt, col in rows:
        y = y if y_prev is None else min(y, y_prev - gap)
        y_prev = y
        a = anchor(sel)
        # pymol labels are centred on the pseudoatom: shift by half the text width (~0.55 A per char at size 2.6)
        half = 0.62 * len(txt)
        place(nm, [x + (half if side > 0 else -half), y, front], txt, color=col)
        lines.extend([cgo.VERTEX, a[0], a[1], a[2] + 1, cgo.VERTEX, x - side * 0.6, y, front - 0.5])


column([('l_a', 'prot and name CA and resi 306-316', 'αC helix', '0xc4501f'),
        ('l_sb', 'prot and resi 310 and name CD', 'K295–E310 salt bridge', 'ink2'),
        ('l_al', 'prot and name CA and resi 404-410+424-432', 'A-loop', 'violet'),
        ('l_t', 'prot and name CA and resi 520-533', 'C-terminal tail (no SH2 domain)', 'ink2')], XL, -1)
# right side: the arrow runs through the middle, so the labels stack above it
yl = anchor('lig')[1]
for nm, sel, txt, col, y in [('l_lig', 'lig', 'dasatinib', 'ink', yl + 13.5),
                             ('l_p', 'prot and name CA and resi 273-276', 'P-loop', '0x158a61', yl + 9),
                             ('l_h', 'prot and name CA and resi 339-343', 'hinge', '0xb07800', yl + 4.5)]:
    a_ = anchor(sel)
    place(nm, [XR + 0.62 * len(txt), y, front], txt, color=col)
    lines.extend([cgo.VERTEX, a_[0], a_[1], a_[2] + 1, cgo.VERTEX, XR - 0.6, y, front - 0.5])
place('l_n', [ca[:, 0].mean(), ca[:, 1].max() + 4, front], 'N-lobe', size=-3.0)
place('l_c', [ca[:, 0].mean(), ca[:, 1].min() - 4, front], 'C-lobe', size=-3.0)
place('l_exit', [p2[0] + 1, p2[1] - 5, front], 'exit: solvent front of the cleft', color='red')
place('l_exit2', [p2[0] + 1, p2[1] - 8.2, front], '(geometric opening, schematic)', size=-2.1, color='ink2')
cmd.load_cgo([cgo.LINEWIDTH, 1.5, cgo.BEGIN, cgo.LINES, cgo.COLOR, 0.6, 0.6, 0.58, *lines, cgo.END], 'leaders')

cmd.reset()
cmd.pseudoatom('z_tip', pos=[float(v) for v in p2])
cmd.hide('everything', 'z_tip')
cmd.zoom('prot or l_* or z_tip', 4)
cmd.clip('slab', 400)
v = list(cmd.get_view())
cmd.set_view(v)
last = LAST or n
STEP = int(os.environ.get('STEP', 1))
for s in range(FIRST, last + 1, STEP):
    cmd.frame(s)
    cmd.ray(W, H)
    cmd.png(f'{M}/png/{(s - FIRST) // STEP:05d}.png', dpi=150)
print(f'rendered states {FIRST}-{last} of {n} -> {M}/png')

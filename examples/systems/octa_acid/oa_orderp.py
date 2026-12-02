"""Order parameter + CV pool for octa-acid host-guest unbinding (OAH/OAMe with SAMPL5 guest G4).
numpy, plus MDAnalysis (optional) for the minimum image.

Reproduces the descriptors of Rizzi et al., Nat. Commun. 12, 93 (2021) and Debnath & Parrinello, arXiv:2111.07300
(PLUMED input in source/<system>/plumed.dat) without PLUMED or MDAnalysis, and adds raw coordinates and extra CVs:
  * every frame is fitted (rotation + translation) onto the host template conf_template.pdb (40 host atoms).  In the
    template frame the host axis is z through x = y = 2.0136 nm and the cavity reference point v1 is at z = 2.0 nm;
  * virtual points v1..v8 on the axis at z = 2.00, 2.25, ..., 3.75 nm (template frame);
  * all heights below are "above v1" along the host axis (z_v1); host heavy atoms span z_v1 = -0.58 .. 0.62 nm
    (rim at ~0.6 nm); the bound guest centre sits at z_v1 ~ 0.53 (published pose, dry cavity B0) to 0.61 nm.

Column 0 is the order parameter lambda (choose with lam=...):
  lam = 'd_site' (default): distance of the guest carbon centre from the bound site (axis point at z_v1 = SITE_Z).
        Bound ~0.05-0.15 nm; it grows in every direction, so a guest beside the host's outer wall is NOT in state A.
  lam = 'd_z'   : the published cyl.z.  Only valid with a funnel restraint: without one, a guest next to the outer
        wall has a small d_z and would count as bound.

CV_NAMES (column: name, definition, unit)
  0  lambda     d_site or d_z (see above)                                                            [nm]
  1  d_z        guest carbon centre (atoms 1-11) height above v1 (published cyl.z)                  [nm]
  2  rho        distance of the guest centre from the host axis (published 'radius')                 [nm]
  3  d_site     |guest centre - (axis, z_v1 = SITE_Z)|                                               [nm]
  4  cos_coo    cos(host axis, cage centre -> carboxyl C11)                                           [-]
  5  cos_br     cos(host axis, cage centre -> Br)                                                     [-]
  6  cos_ang    published 'cosang': cos(host axis, atom 8 -> atom 6)                                  [-]
  7-10  L1..L4  water-O coordination of guest atoms 2, 3, 11, 14: rational r0 0.25 nm, n 6, m 10      [-]
  11-18 V1..V8  water-O coordination of v1..v8: rational r0 0.25 nm, n 2, m 6                          [-]
  19 n_deep     waters in the deep cavity under the guest: rho < 0.35, -0.25 < z_v1 < 0.30 (smooth)    [-]
  20 n_bowl     waters anywhere in the host bowl:          rho < 0.45, -0.25 < z_v1 < 0.62 (smooth)    [-]
  21 n_contact  guest heavy - host heavy atom pairs within 0.45 nm (smooth)                            [-]
  22 d_com      guest centre - host centre distance                                                    [nm]
  -- raw coordinates in the host frame (origin v1, z = host axis, x/y fixed by the template) --
  23 g_x, 24 g_y                guest carbon centre x, y (z = d_z)                                     [nm]
  25 br_x, 26 br_y, 27 br_z     Br                                                                     [nm]
  28 cc_x, 29 cc_y, 30 cc_z     carboxyl C11                                                           [nm]
  31 z_wdeep    height of the deepest water O inside the bowl cylinder (rho < 0.45); 0.8 if none     [nm]
  -- solvation, ions, host shape --
  32 n_hyd      waters with O within 0.50 nm of any guest heavy atom (smooth, each water once)        [-]
  33 n_hyd_coo  waters with O within 0.35 nm of a guest carboxylate O (H-bonded waters)               [-]
  34 d_na       distance carboxyl C11 - nearest Na+                                                   [nm]
  35 n_na_rim   Na+ within 0.60 nm of the 4 rim carboxyl C of the host (smooth)                       [-]
  36 rim_d1, 37 rim_d2  portal diameters: distances between opposite rim carboxyl C of the host       [nm]
  38 host_rmsd  RMSD of the 40 template atoms after the fit (host deformation)                        [nm]
Minimum images use MDAnalysis' minimize_vectors when MDAnalysis is installed (~2x faster per frame), else numpy.
Coordinations are truncated at 1.0 nm (the published NL_CUTOFF).  Atom numbers refer to the published atom order
(MOL 1-28 | CLP 29-212 | Na+ | WAT), which build_system.py keeps.  Distances use the exact minimum image for any
triclinic box (rhombic dodecahedron included).

CLI:  python oa_orderp.py eval conf.gro [traj.xtc|frames.gro ...] [--template conf_template.pdb] [--lam d_site]
                          [--stride N] [--out cvs.txt]
      Multi-frame .gro/.g96 files are read with numpy; .xtc/.trr need MDAnalysis.
"""
import argparse
import itertools
import os

import numpy as np

try:                                                  # C implementation, ~3x faster than the numpy fallback
    from MDAnalysis.lib.distances import minimize_vectors as _mda_minimize
    from MDAnalysis.lib.mdamath import triclinic_box as _mda_triclinic_box
except ImportError:                                   # pragma: no cover
    _mda_minimize = None

try:
    from infretis.classes.orderparameter import OrderParameter
except ImportError:                                   # pragma: no cover
    class OrderParameter:
        def __init__(self, description='', velocity=False):
            self.description, self.velocity_dependent = description, velocity

CV_NAMES = (['lambda', 'd_z', 'rho', 'd_site', 'cos_coo', 'cos_br', 'cos_ang']
            + [f'L{i}' for i in range(1, 5)] + [f'V{i}' for i in range(1, 9)]
            + ['n_deep', 'n_bowl', 'n_contact', 'd_com',
               'g_x', 'g_y', 'br_x', 'br_y', 'br_z', 'cc_x', 'cc_y', 'cc_z', 'z_wdeep',
               'n_hyd', 'n_hyd_coo', 'd_na', 'n_na_rim', 'rim_d1', 'rim_d2', 'host_rmsd'])
N_MOL, N_HOST = 28, 184
LIG_C = np.arange(0, 11)                 # guest carbons (published LIGC = atoms 1-11)
LIG_L = np.array([2, 3, 11, 14]) - 1     # published l1..l4
I_BR, I_CCOO, I_O = 13, 10, (11, 12)     # Br1 (atom 14), carboxyl C11 (atom 11), O1/O2 -- G4 topology
CAGE = np.arange(0, 10)                  # adamantane carbons C1-C10
ANG_A, ANG_B = 8 - 1, 6 - 1              # published ANGLE ATOMS=v3,v5,8,6
V_XY, V_Z = np.array([2.0136, 2.0136]), 2.0 + 0.25 * np.arange(8)
SITE_Z = 0.58                            # bound-site height above v1 (published pose 0.53, equilibrated ~0.60)
CAV_DEEP, CAV_BOWL, KAPPA = (0.35, -0.25, 0.30), (0.45, -0.25, 0.62), 30.0   # (rho_max, z_min, z_max) above v1
R_CONTACT, R_CUT, R_HYD, R_HYD_COO, R_NA_RIM = 0.45, 1.0, 0.50, 0.35, 0.60
_SHIFTS = np.array(list(itertools.product((-1, 0, 1), repeat=3)), float)


# ---------------------------------------------------------------------------------------------------- geometry ---
def box_matrix(box):
    """GROMACS / infretis box (nm) -> 3x3 matrix with the box vectors as rows.
    3 values: rectangular; 9 values: v1x v2y v3z v1y v1z v2x v2z v3x v3y (GROMACS order); 6 values: a b c al be ga."""
    b = np.asarray(box, float).ravel()
    if b.size == 3:
        return np.diag(b)
    if b.size == 9:
        return np.array([[b[0], b[3], b[4]], [b[5], b[1], b[6]], [b[7], b[8], b[2]]])
    if b.size == 6:
        a, bb, c = b[:3]
        al, be, ga = np.radians(b[3:])
        cx = c * np.cos(be)
        cy = c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
        return np.array([[a, 0, 0], [bb * np.cos(ga), bb * np.sin(ga), 0], [cx, cy, np.sqrt(c * c - cx * cx - cy * cy)]])
    raise ValueError(f'unrecognised box {box}')


def mda_dims(H):
    """Box matrix -> MDAnalysis dimensions [a, b, c, alpha, beta, gamma] (float32), or None without MDAnalysis."""
    if _mda_minimize is None:
        return None
    return np.asarray(_mda_triclinic_box(*H), np.float32)


def min_image(d, H, dims=None):
    """Exact minimum-image vectors for displacement vectors d (n, 3) in the box with row vectors H.
    With dims (from mda_dims) MDAnalysis' minimize_vectors is used (C, exact for triclinic boxes); otherwise numpy.
    The naive fractional wrap is already minimal when it is shorter than half the shortest lattice vector
    (any other image is then longer by the triangle inequality); only the remaining vectors get the 27-image search."""
    if dims is not None:
        return _mda_minimize(np.asarray(d, np.float64), dims)
    d = np.asarray(d, float)
    s = d @ np.linalg.inv(H)
    d0 = (s - np.round(s)) @ H
    L = _SHIFTS @ H
    half = 0.5 * np.sqrt((L[np.any(_SHIFTS != 0, axis=1)] ** 2).sum(1)).min()
    bad = (d0 ** 2).sum(-1) > half * half
    if bad.any():
        cand = d0[bad][:, None, :] + L                   # (n_bad, 27, 3)
        d0[bad] = cand[np.arange(len(cand)), np.argmin((cand ** 2).sum(-1), axis=1)]
    return d0


def pdist(A, B, H):
    return np.sqrt((min_image(A[:, None, :] - B[None, :, :], H) ** 2).sum(-1))


def _rational(r, r0, n, m, rcut=R_CUT):
    x = np.asarray(r, float) / r0
    out = np.zeros_like(x)
    ok = r < rcut
    near = ok & (np.abs(x - 1.0) < 1e-6)
    far = ok & ~near
    out[far] = (1 - x[far] ** n) / (1 - x[far] ** m)
    out[near] = n / m
    return out


def _sig(x):
    return 1.0 / (1.0 + np.exp(np.clip(KAPPA * x, -50, 50)))


def read_template(path):
    idx, xyz = [], []
    for line in open(path):
        if line.startswith(('ATOM', 'HETATM')):
            idx.append(int(line[6:11]) - 1)
            xyz.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return np.array(idx), np.array(xyz) / 10.0


def read_gro_frames(path):
    """Yield (time_ps, positions nm, box) for every frame of a (multi-frame) .gro file."""
    with open(path) as fh:
        while True:
            title = fh.readline()
            if not title:
                return
            n = int(fh.readline())
            lines = [fh.readline() for _ in range(n)]
            box = np.array(fh.readline().split(), float)
            xyz = np.array([[float(l[20:28]), float(l[28:36]), float(l[36:44])] for l in lines])
            t = float(title.split('t=')[1].split()[0]) if 't=' in title else 0.0
            yield t, xyz, box


def read_g96_frames(path):
    """Yield (time_ps, positions nm, box) from a .g96 file (POSITION or POSITIONRED blocks)."""
    t, xyz, box, block = 0.0, [], None, None
    for line in open(path):
        s = line.strip()
        if s in ('POSITION', 'POSITIONRED', 'BOX', 'TIMESTEP'):
            block, xyz = s, ([] if s.startswith('POSITION') else xyz)
            continue
        if s == 'END':
            if block == 'BOX' and xyz:
                yield t, np.array(xyz), box
            block = None
            continue
        if block == 'TIMESTEP':
            t = float(s.split()[1])
        elif block and block.startswith('POSITION'):
            f = line.split()
            xyz.append([float(v) for v in f[-3:]])
        elif block == 'BOX':
            box = np.array(s.split(), float)


# ------------------------------------------------------------------------------------------------------ CVs -----
class OACalc:
    def __init__(self, conf, template, lam='d_site', water_resname='WAT', water_oxygen='O', ion_resname='Na+',
                 use_mda=True):
        if lam not in ('d_site', 'd_z'):
            raise ValueError("lam must be 'd_site' or 'd_z'")
        self.lam = lam
        self.use_mda = use_mda and _mda_minimize is not None
        L = open(conf).read().splitlines()
        n = int(L[1])
        atoms = L[2:2 + n]
        res = [a[5:10].strip() for a in atoms]
        names = [a[10:15].strip() for a in atoms]
        assert res[:N_MOL] == ['MOL'] * N_MOL and res[N_MOL:N_MOL + N_HOST] == ['CLP'] * N_HOST, \
            'expected atom order MOL(28) | CLP(184) | ...'
        self.n_atoms = n
        self.i_ow = np.array([i for i in range(n) if res[i] == water_resname and names[i] == water_oxygen])
        self.i_na = np.array([i for i in range(n) if res[i] == ion_resname], int)
        self.lig_heavy = np.array([i for i in range(N_MOL) if not names[i].startswith('H')])
        self.host = np.arange(N_MOL, N_MOL + N_HOST)
        self.host_heavy = np.array([i for i in self.host if not names[i].startswith('H')])
        self.t_idx, self.t_xyz = read_template(template)
        self.t_c = self.t_xyz.mean(0)
        self.v_tmpl = np.array([[V_XY[0], V_XY[1], z] for z in V_Z])
        # host carboxyl carbons (C with two O at < 0.132 nm), split into rim (top) and bottom by the template frame
        xyz = np.array([[float(a[20:28]), float(a[28:36]), float(a[36:44])] for a in atoms])
        H = box_matrix(L[2 + n].split())
        host, *_ = self._frame(xyz, H)
        hn = [names[i] for i in self.host]
        hC = [k for k, s in enumerate(hn) if s.startswith('C')]
        hO = [k for k, s in enumerate(hn) if s.startswith('O')]
        dCO = np.linalg.norm(host[hC][:, None] - host[hO][None], axis=-1)
        carb = [hC[k] for k in np.flatnonzero((dCO < 0.132).sum(1) == 2)]
        assert len(carb) == 8, f'expected 8 host carboxyl carbons, found {len(carb)}'
        _, _, to_t, _ = self._fit(host)
        zc = to_t(host[carb])[:, 2] - V_Z[0]
        rim = [c for c, z in zip(carb, zc) if z > 0.0]
        assert len(rim) == 4, f'expected 4 rim carboxyl carbons, found {len(rim)}'
        r = host[rim]
        far = [int(np.argmax(np.linalg.norm(r - r[i], axis=1))) for i in range(4)]
        pairs = sorted({tuple(sorted((i, far[i]))) for i in range(4)})
        assert len(pairs) == 2, 'rim carboxyl carbons do not form two opposite pairs'
        self.rim = np.array(rim) + N_MOL                    # absolute atom indices
        self.rim_pairs = [(self.rim[i], self.rim[j]) for i, j in pairs]

    def _frame(self, pos, H, dims=None):
        """Host whole (two passes), guest at the minimum image of the host centre."""
        ref = pos[self.t_idx[0]]
        host = ref + min_image(pos[self.host] - ref, H, dims)
        ref = host[np.argmin(((host - host.mean(0)) ** 2).sum(1))]
        host = ref + min_image(host - ref, H, dims)
        hc = host.mean(0)
        lig = hc + min_image(pos[:N_MOL] - hc, H, dims)
        return host, hc, lig

    @staticmethod
    def _half(H):
        L = _SHIFTS @ H
        return 0.5 * np.sqrt((L[np.any(_SHIFTS != 0, axis=1)] ** 2).sum(1)).min()

    def _fit(self, host):
        P = host[self.t_idx - N_MOL]
        Pc = P.mean(0)
        U, _, Vt = np.linalg.svd((P - Pc).T @ (self.t_xyz - self.t_c))
        R = U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt
        to_t = lambda x: (x - Pc) @ R + self.t_c
        rmsd = float(np.sqrt(((to_t(P) - self.t_xyz) ** 2).sum(1).mean()))
        return R, Pc, to_t, rmsd

    def compute(self, pos, box):
        pos = np.asarray(pos, float)
        H = box_matrix(box)
        dims = mda_dims(H) if self.use_mda else None
        host, hc, lig = self._frame(pos, H, dims)
        R, Pc, to_t, host_rmsd = self._fit(host)
        v1 = np.array([V_XY[0], V_XY[1], V_Z[0]])
        lig_t = to_t(lig) - v1                              # host frame, origin v1
        lc = lig_t[LIG_C].mean(0)
        d_z, rho = float(lc[2]), float(np.hypot(lc[0], lc[1]))
        d_site = float(np.linalg.norm(lc - [0.0, 0.0, SITE_Z]))
        cage = lig_t[CAGE].mean(0)
        unit = lambda v: v / np.linalg.norm(v)
        cos_coo = float(unit(lig_t[I_CCOO] - cage)[2])
        cos_br = float(unit(lig_t[I_BR] - cage)[2])
        cos_ang = float(unit(lig_t[ANG_B] - lig_t[ANG_A])[2])
        # water distances.  Each water O is minimum-imaged once relative to a reference point: the middle of the
        # v1-v8 axis (all v points and the cavity within 0.9 nm of it) and the guest centre (all guest atoms within
        # ~0.5 nm).  With the 1.0 nm cutoffs every counted water is < 2 nm from its reference, below half the
        # shortest lattice vector (>= 2.0 nm for these boxes is checked), so plain distances are then exact.
        v_lab = (self.v_tmpl - self.t_c) @ R.T + Pc
        ow = pos[self.i_ow]
        vm = v_lab.mean(0)
        gcen = lig[LIG_C].mean(0)
        if self._half(H) < 2.0:
            raise ValueError('box too small for the single-image water distances (half the shortest lattice '
                             'vector < 2.0 nm)')
        wv = vm + min_image(ow - vm, H, dims)
        wv = wv[((wv - vm) ** 2).sum(1) < 2.0 ** 2]
        wg = gcen + min_image(ow - gcen, H, dims)
        wg = wg[((wg - gcen) ** 2).sum(1) < 1.6 ** 2]
        dv = np.linalg.norm(v_lab[:, None] - wv[None], axis=-1)
        V = _rational(dv, 0.25, 2, 6).sum(1)
        dg = np.linalg.norm(lig[:, None] - wg[None], axis=-1)        # all guest atoms x waters near the guest
        Lc = _rational(dg[LIG_L], 0.25, 6, 10).sum(1)
        n_hyd = float(_sig(dg[self.lig_heavy].min(0) - R_HYD).sum())
        n_hyd_coo = float(_sig(dg[list(I_O)].min(0) - R_HYD_COO).sum())
        # cavity waters in the host frame
        ow_t = to_t(wv) - v1
        r_ax, z_rel = np.hypot(ow_t[:, 0], ow_t[:, 1]), ow_t[:, 2]
        cav = lambda c: float((_sig(r_ax - c[0]) * _sig(c[1] - z_rel) * _sig(z_rel - c[2])).sum())
        n_deep, n_bowl = cav(CAV_DEEP), cav(CAV_BOWL)
        inb = (r_ax < CAV_BOWL[0]) & (z_rel > CAV_BOWL[1]) & (z_rel < 0.8)
        z_wdeep = float(z_rel[inb].min()) if inb.any() else 0.8
        # guest-host contacts, centre distance
        dc = np.linalg.norm(lig[self.lig_heavy][:, None] - host[self.host_heavy - N_MOL][None], axis=-1)
        n_contact = float(_sig(dc - R_CONTACT).sum())
        d_com = float(np.linalg.norm(lig[LIG_C].mean(0) - hc))
        # ions
        if len(self.i_na):
            pts = np.vstack([lig[I_CCOO], host[self.rim - N_MOL]])
            dna = np.sqrt((min_image((pts[:, None] - pos[self.i_na][None]).reshape(-1, 3), H, dims) ** 2)
                          .sum(1)).reshape(len(pts), -1)
            d_na = float(dna[0].min())
            n_na_rim = float(_sig(dna[1:].min(0) - R_NA_RIM).sum())
        else:
            d_na, n_na_rim = 9.99, 0.0
        rim_d = [float(np.linalg.norm(host[i - N_MOL] - host[j - N_MOL])) for i, j in self.rim_pairs]
        lam = d_site if self.lam == 'd_site' else d_z
        return [lam, d_z, rho, d_site, cos_coo, cos_br, cos_ang, *Lc.tolist(), *V.tolist(), n_deep, n_bowl,
                n_contact, d_com, float(lc[0]), float(lc[1]), *lig_t[I_BR].tolist(), *lig_t[I_CCOO].tolist(),
                z_wdeep, n_hyd, n_hyd_coo, d_na, n_na_rim, *rim_d, host_rmsd]


class OctaAcidCV(OrderParameter):
    """infretis order parameter: calculate(system) -> CV_NAMES (element 0 = lambda, nm).

    toml:  [orderparameter]  class = "OctaAcidCV"  module = "oa_orderp.py"
           conf = "../gromacs_input/conf.gro"  template = "../gromacs_input/conf_template.pdb"  lam = "d_site"
    """

    def __init__(self, conf='gromacs_input/conf.gro', template='gromacs_input/conf_template.pdb', lam='d_site'):
        super().__init__(description=f'octa-acid host-guest: lambda = {lam} + water/orientation/raw CV pool',
                         velocity=False)
        self.calc = OACalc(conf, template, lam)

    def calculate(self, system):
        return self.calc.compute(np.asarray(system.pos, float), system.box)


# ------------------------------------------------------------------------------------------------------ CLI -----
def frames(conf, trajs):
    if not trajs:
        trajs = [conf]
    for tr in trajs:
        ext = os.path.splitext(tr)[1].lower()
        if ext == '.gro':
            yield from read_gro_frames(tr)
        elif ext == '.g96':
            yield from read_g96_frames(tr)
        else:
            import MDAnalysis as mda                   # xtc / trr
            u = mda.Universe(conf, tr)
            for ts in u.trajectory:
                yield ts.time, u.atoms.positions / 10.0, np.r_[ts.dimensions[:3] / 10.0, ts.dimensions[3:]]


def evaluate(conf, trajs, template, lam='d_site', stride=1):
    calc = OACalc(conf, template, lam)
    return np.array([[t] + calc.compute(x, b) for k, (t, x, b) in enumerate(frames(conf, trajs)) if k % stride == 0])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    e = sub.add_parser('eval', help='CVs of a structure or trajectory (all atoms, same order as conf)')
    e.add_argument('conf')
    e.add_argument('traj', nargs='*')
    e.add_argument('--template', default=None, help='default: conf_template.pdb next to conf')
    e.add_argument('--lam', default='d_site', choices=('d_site', 'd_z'))
    e.add_argument('--stride', type=int, default=1)
    e.add_argument('--out', default=None)
    a = ap.parse_args()
    tmpl = a.template or os.path.join(os.path.dirname(os.path.abspath(a.conf)), 'conf_template.pdb')
    X = evaluate(a.conf, a.traj, tmpl, a.lam, a.stride)
    hdr = 'time_ps ' + ' '.join(CV_NAMES)
    if a.out:
        np.savetxt(a.out, X, header=hdr, fmt='%.5g')
    else:
        print(hdr)
        for row in X:
            print(' '.join('%.4g' % v for v in row))


if __name__ == '__main__':
    main()

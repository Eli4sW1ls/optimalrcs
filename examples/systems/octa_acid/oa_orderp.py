"""Order parameter + CV pool for octa-acid host-guest unbinding (OAH with SAMPL5 guests G4 and G5).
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
  lam = 'd_site_w': d_site + W_DEEP * n_deep (W_DEEP = 0.2 nm per deep-cavity water).  Water-aware variant: the dry
        bound state B0 is unchanged (n_deep < 0.05), while B1 / two-water states (n_deep ~ 1) move up by ~0.2 nm, so
        lambda_A can exclude them strictly.
  lam = 'd_ring' (G5 only): distance of the phenyl ring centroid from its bound site (axis point at z_v1 =
        RING_SITE_Z = 0.366 nm, the median ring height of dry bound frames; 0.368 in the 50 ns bound MD).  The ring is
        the anchored part of the guest, and a water under it (B1) lifts it: no wet frame of the lambda_A = 0.07 / 0.035
        d_site runs (46k frames) has d_ring < 0.068 nm, while d_ring < 0.05 holds 76 % of the bound MD (d_site < 0.035
        only 3 %, and wet frames reach d_site 0.025).  Far from the host d_ring ~ d_site.
  lam = 'd_z'   : the published cyl.z.  Only valid with a funnel restraint: without one, a guest next to the outer
        wall has a small d_z and would count as bound.

CV_NAMES (column: name, definition, unit)
  0  lambda     d_site, d_site_w, d_ring or d_z (see above)                                                            [nm]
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
Guest G5 (trimethyl(2-phenylethyl)ammonium, +1; MOL 1-30, CLP 31-214, 7 Na+) uses the same layout with these
guest-specific columns (bound pose: phenyl ring deep in the cavity, N+(CH3)3 head at the portal next to the rim
carboxylates), and four extra columns:
  1/3 d_z, d_site  guest carbon centre = published LIGC (atoms 1-8, 10-12: all carbons, N excluded)
  4  cos_head   cos(host axis, ring centroid -> N1)  (+1: head up, as bound)                             [-]
  5  cos_tors   cos of the linker dihedral C4-C7-C8-N1 (-1 anti, +0.5 gauche)                          [-]
  6  cos_ang    published 'cosang': cos(host axis, atom 8 -> atom 6) (C8 -> ring C6)                     [-]
  7-10 L1..L4   published l1..l4 = atoms 3, 6 (ring), 7 (CH2), 9 (N1)                                    [-]
  25-27 n_x, n_y, n_z           N1 in the host frame                                                   [nm]
  28-30 ring_x, ring_y, ring_z  ring centroid in the host frame                                        [nm]
  33 n_hyd_head waters with O within 0.50 nm of N1 (first shell of the ammonium head)                   [-]
  34 d_na       distance N1 - nearest Na+                                                               [nm]
  39 d_n_rim    distance N1 - nearest rim carboxyl C of the host (salt bridge with the portal)          [nm]
  40 n_n_rim    rim carboxyl C within 0.55 nm of N1 (smooth)                                            [-]
  41 d_n_coo    distance N1 - nearest of all 8 host carboxyl C (also the 4 at the bottom: catches the
                cation sticking to the outside of the host after unbinding)                             [nm]
  42 ring_tilt  |cos(host axis, ring normal)| (0: ring plane along the axis, as bound)                  [-]
  43 n_gap      waters inside the host (rho < 0.55, -0.25 < z_v1 < 0.62) within 0.45 nm of a guest heavy
                atom: the wetting of the guest-host interface ("chain of water molecules around the guest
                [that] almost always precedes the sliding", Debnath & Parrinello) (smooth)              [-]
  44-46 sw_a, sw_b, sw_c  the published Deep-LDA CVs (Rizzi et al. 2021, models modelG5_OAH_a/b/c):
                s = NN(d1..d12) with d = (L1..L4 / 2.5 - 1, V1..V8 / 2.8 - 1), sw = s + s^3.  |sw| ~ 2.6 in
                both end states; the sign of an LDA vector is arbitrary (G5: models a, c bound +2.7, unbound
                -2.5; model b the reverse).  Weights from deeplda.npz (extract_deeplda.py) next to the template, or
                deeplda= (toml key); NaN if no file is found                                          [-]
The guest is recognised from the MOL block of conf (28 atoms with Br: G4; 30 atoms with N1: G5) or set with
guest= (toml key).  CV_NAMES is the G4 list; cv_names(guest) gives the list for any guest.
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
G5_EXTRA = ['d_n_rim', 'n_n_rim', 'd_n_coo', 'ring_tilt', 'n_gap', 'sw_a', 'sw_b', 'sw_c']
CAV_GAP, R_GAP = (0.55, -0.25, 0.62), 0.45
N_HOST = 184
# Per-guest atom selections (0-based, published atom order) and bound-site height SITE_Z above v1 (nm).
GUESTS = {
    'G4': dict(n_mol=28, lig_c=np.arange(0, 11),            # published LIGC = atoms 1-11
               lig_l=np.array([2, 3, 11, 14]) - 1,          # published l1..l4
               ang=(8 - 1, 6 - 1),                          # published ANGLE ATOMS=v3,v5,8,6
               site_z=0.58,                                 # published pose 0.53, equilibrated ~0.60
               cage=np.arange(0, 10), br=13, ccoo=10, o=(11, 12)),   # adamantane C1-C10, Br1, C11, O1/O2
    'G5': dict(n_mol=30, lig_c=np.r_[0:8, 9:12],            # published LIGC = atoms 1-8,10-12
               lig_l=np.array([3, 6, 7, 9]) - 1,            # published l1..l4
               ang=(8 - 1, 6 - 1),
               site_z=0.565,                                # published pose 0.525; B0 mean d_z in 2 ns free NPT 0.565
               ring_site_z=0.366,                           # lam = 'd_ring': bound ring centroid height above v1
               ring=np.arange(0, 6), ipso=3, c7=6, c8=7, n=8),   # C1-C6, C4 (bonded to C7), C7, C8, N1
}
V_XY, V_Z = np.array([2.0136, 2.0136]), 2.0 + 0.25 * np.arange(8)
R_N_RIM = 0.55
W_DEEP = 0.2                             # nm per deep-cavity water in lam = 'd_site_w'
CAV_DEEP, CAV_BOWL, KAPPA = (0.35, -0.25, 0.30), (0.45, -0.25, 0.62), 30.0   # (rho_max, z_min, z_max) above v1
R_CONTACT, R_CUT, R_HYD, R_HYD_COO, R_NA_RIM = 0.45, 1.0, 0.50, 0.35, 0.60
_SHIFTS = np.array(list(itertools.product((-1, 0, 1), repeat=3)), float)


def cv_names(guest='G4'):
    if guest == 'G4':
        return list(CV_NAMES)
    if guest == 'G5':
        g5 = {'cos_coo': 'cos_head', 'cos_br': 'cos_tors', 'br_x': 'n_x', 'br_y': 'n_y', 'br_z': 'n_z',
              'cc_x': 'ring_x', 'cc_y': 'ring_y', 'cc_z': 'ring_z', 'n_hyd_coo': 'n_hyd_head'}
        return [g5.get(c, c) for c in CV_NAMES] + G5_EXTRA
    raise ValueError(f'unknown guest {guest}')


def load_deeplda(path):
    """[(W0..W3, b0..b3, lda) for models a, b, c] from extract_deeplda.py's npz, or None."""
    if not path or not os.path.exists(path):
        return None
    z = np.load(path)
    tags = sorted({k.split('_')[0] for k in z.files})
    return [([z[f'{t}_W{i}'] for i in range(4)], [z[f'{t}_b{i}'] for i in range(4)], z[f'{t}_lda']) for t in tags]


def deeplda_sw(models, Lc, V):
    d = np.r_[Lc / 2.5 - 1.0, V / 2.8 - 1.0]
    out = []
    for W, b, lda in models:
        h = d
        for i in range(4):
            h = W[i] @ h + b[i]
            if i < 3:
                h = np.maximum(h, 0.0)
        s = float(h @ lda)
        out.append(s + s ** 3)
    return out


def detect_guest(res, names):
    n = res.index('CLP') if 'CLP' in res else 0
    if n == 28 and 'Br1' in names[:n]:
        return 'G4'
    if n == 30 and 'N1' in names[:n]:
        return 'G5'
    raise ValueError(f'unrecognised guest (MOL block of {n} atoms); pass guest=')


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
                 use_mda=True, guest=None, deeplda=None):
        if lam not in ('d_site', 'd_site_w', 'd_z', 'd_ring'):
            raise ValueError("lam must be 'd_site', 'd_site_w', 'd_z' or 'd_ring'")
        self.lam = lam
        self.use_mda = use_mda and _mda_minimize is not None
        L = open(conf).read().splitlines()
        n = int(L[1])
        atoms = L[2:2 + n]
        res = [a[5:10].strip() for a in atoms]
        names = [a[10:15].strip() for a in atoms]
        self.guest = guest or detect_guest(res, names)
        if lam == 'd_ring' and self.guest != 'G5':
            raise ValueError("lam = 'd_ring' needs a guest with a ring (G5)")
        self.g = GUESTS[self.guest]
        N_MOL = self.n_mol = self.g['n_mol']
        assert res[:N_MOL] == ['MOL'] * N_MOL and res[N_MOL:N_MOL + N_HOST] == ['CLP'] * N_HOST, \
            f'expected atom order MOL({N_MOL}) | CLP({N_HOST}) | ...'
        self.names = cv_names(self.guest)
        if deeplda is None:
            deeplda = os.path.join(os.path.dirname(os.path.abspath(template)), 'deeplda.npz')
        self.deeplda = load_deeplda(deeplda) if self.guest == 'G5' else None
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
        self.carb = np.array(carb) + N_MOL                  # all 8 host carboxyl C (absolute indices)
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
        # guest whole first (every atom at the minimum image of guest atom 0), then the whole guest at the minimum
        # image of the host centre.  Imaging each atom separately splits the guest when it is ~half a box away
        # and puts its centre spuriously near the host.
        g0 = hc + min_image(pos[:1] - hc, H, dims)[0]
        lig = g0 + min_image(pos[:self.n_mol] - pos[0], H, dims)
        gc = lig.mean(0)
        lig += hc + min_image((gc - hc)[None], H, dims)[0] - gc
        return host, hc, lig

    @staticmethod
    def _half(H):
        L = _SHIFTS @ H
        return 0.5 * np.sqrt((L[np.any(_SHIFTS != 0, axis=1)] ** 2).sum(1)).min()

    def _fit(self, host):
        P = host[self.t_idx - self.n_mol]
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
        g, N_MOL = self.g, self.n_mol
        lc = lig_t[g['lig_c']].mean(0)
        d_z, rho = float(lc[2]), float(np.hypot(lc[0], lc[1]))
        d_site = float(np.linalg.norm(lc - [0.0, 0.0, g['site_z']]))
        unit = lambda v: v / np.linalg.norm(v)
        cos_ang = float(unit(lig_t[g['ang'][1]] - lig_t[g['ang'][0]])[2])
        if self.guest == 'G4':
            cage = lig_t[g['cage']].mean(0)
            o1 = float(unit(lig_t[g['ccoo']] - cage)[2])                        # cos_coo
            o2 = float(unit(lig_t[g['br']] - cage)[2])                          # cos_br
            p1, p2 = lig_t[g['br']], lig_t[g['ccoo']]                           # Br, carboxyl C11
            i_head, i_na_ref, r_head = list(g['o']), g['ccoo'], R_HYD_COO
        else:
            ring = lig_t[g['ring']]
            rc = ring.mean(0)
            o1 = float(unit(lig_t[g['n']] - rc)[2])                             # cos_head
            b1, b2, b3 = (lig_t[g['c7']] - lig_t[g['ipso']], lig_t[g['c8']] - lig_t[g['c7']],
                          lig_t[g['n']] - lig_t[g['c8']])
            n1, n2 = np.cross(b1, b2), np.cross(b2, b3)
            o2 = float(np.dot(unit(n1), unit(n2)))                              # cos_tors
            p1, p2 = lig_t[g['n']], rc                                          # N1, ring centroid
            i_head, i_na_ref, r_head = [g['n']], g['n'], R_HYD
            nrm = np.linalg.svd(ring - rc)[2][2]
            ring_tilt = float(abs(unit(nrm)[2]))
            d_ring = float(np.linalg.norm(rc - [0.0, 0.0, g['ring_site_z']]))
        # water distances.  Each water O is minimum-imaged once relative to a reference point: the middle of the
        # v1-v8 axis (all v points and the cavity within 0.9 nm of it) and the guest centre (all guest atoms within
        # ~0.5 nm).  With the 1.0 nm cutoffs every counted water is < 2 nm from its reference, below half the
        # shortest lattice vector (>= 2.0 nm for these boxes is checked), so plain distances are then exact.
        v_lab = (self.v_tmpl - self.t_c) @ R.T + Pc
        ow = pos[self.i_ow]
        vm = v_lab.mean(0)
        gcen = lig[g['lig_c']].mean(0)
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
        Lc = _rational(dg[g['lig_l']], 0.25, 6, 10).sum(1)
        n_hyd = float(_sig(dg[self.lig_heavy].min(0) - R_HYD).sum())
        n_hyd_head = float(_sig(dg[i_head].min(0) - r_head).sum())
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
        d_com = float(np.linalg.norm(lig[g['lig_c']].mean(0) - hc))
        # ions
        if len(self.i_na):
            pts = np.vstack([lig[i_na_ref], host[self.rim - N_MOL]])
            dna = np.sqrt((min_image((pts[:, None] - pos[self.i_na][None]).reshape(-1, 3), H, dims) ** 2)
                          .sum(1)).reshape(len(pts), -1)
            d_na = float(dna[0].min())
            n_na_rim = float(_sig(dna[1:].min(0) - R_NA_RIM).sum())
        else:
            d_na, n_na_rim = 9.99, 0.0
        rim_d = [float(np.linalg.norm(host[i - N_MOL] - host[j - N_MOL])) for i, j in self.rim_pairs]
        if self.lam == 'd_ring':
            lam = d_ring
        else:
            lam = {'d_site': d_site, 'd_site_w': d_site + W_DEEP * n_deep, 'd_z': d_z}[self.lam]
        out = [lam, d_z, rho, d_site, o1, o2, cos_ang, *Lc.tolist(), *V.tolist(), n_deep, n_bowl,
               n_contact, d_com, float(lc[0]), float(lc[1]), *p1.tolist(), *p2.tolist(),
               z_wdeep, n_hyd, n_hyd_head, d_na, n_na_rim, *rim_d, host_rmsd]
        if self.guest == 'G5':                          # head - host carboxylates (guest and host are whole here)
            dn = np.linalg.norm(host[self.carb - N_MOL] - lig[g['n']], axis=1)
            dn_rim = np.linalg.norm(host[self.rim - N_MOL] - lig[g['n']], axis=1)
            out += [float(dn_rim.min()), float(_sig(dn_rim - R_N_RIM).sum()), float(dn.min()), ring_tilt]
            ins = (r_ax < CAV_GAP[0] + 0.2) & (z_rel > CAV_GAP[1] - 0.2) & (z_rel < CAV_GAP[2] + 0.2)
            if ins.any():                               # waters inside the host that touch the guest
                dgap = np.linalg.norm(wv[ins][:, None] - lig[self.lig_heavy][None], axis=-1).min(1)
                w_in = _sig(r_ax[ins] - CAV_GAP[0]) * _sig(CAV_GAP[1] - z_rel[ins]) * _sig(z_rel[ins] - CAV_GAP[2])
                n_gap = float((w_in * _sig(dgap - R_GAP)).sum())
            else:
                n_gap = 0.0
            sw = deeplda_sw(self.deeplda, Lc, V) if self.deeplda else [float('nan')] * 3
            out += [n_gap, *sw]
        return out


class OctaAcidCV(OrderParameter):
    """infretis order parameter: calculate(system) -> CV_NAMES (element 0 = lambda, nm).

    toml:  [orderparameter]  class = "OctaAcidCV"  module = "oa_orderp.py"
           conf = "../gromacs_input/conf.gro"  template = "../gromacs_input/conf_template.pdb"  lam = "d_site"
    """

    def __init__(self, conf='gromacs_input/conf.gro', template='gromacs_input/conf_template.pdb', lam='d_site',
                 guest=None, deeplda=None):
        super().__init__(description=f'octa-acid host-guest: lambda = {lam} + water/orientation/raw CV pool',
                         velocity=False)
        self.calc = OACalc(conf, template, lam, guest=guest, deeplda=deeplda)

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


def evaluate(conf, trajs, template, lam='d_site', stride=1, guest=None, names=False):
    calc = OACalc(conf, template, lam, guest=guest)
    X = np.array([[t] + calc.compute(x, b) for k, (t, x, b) in enumerate(frames(conf, trajs)) if k % stride == 0])
    return (X, calc.names) if names else X


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    e = sub.add_parser('eval', help='CVs of a structure or trajectory (all atoms, same order as conf)')
    e.add_argument('conf')
    e.add_argument('traj', nargs='*')
    e.add_argument('--template', default=None, help='default: conf_template.pdb next to conf')
    e.add_argument('--lam', default='d_site', choices=('d_site', 'd_site_w', 'd_z', 'd_ring'))
    e.add_argument('--stride', type=int, default=1)
    e.add_argument('--guest', default=None, choices=('G4', 'G5'), help='default: recognised from conf')
    e.add_argument('--out', default=None)
    a = ap.parse_args()
    tmpl = a.template or os.path.join(os.path.dirname(os.path.abspath(a.conf)), 'conf_template.pdb')
    X, names = evaluate(a.conf, a.traj, tmpl, a.lam, a.stride, guest=a.guest, names=True)
    hdr = 'time_ps ' + ' '.join(names)
    if a.out:
        np.savetxt(a.out, X, header=hdr, fmt='%.5g')
    else:
        print(hdr)
        for row in X:
            print(' '.join('%.4g' % v for v in row))


if __name__ == '__main__':
    main()

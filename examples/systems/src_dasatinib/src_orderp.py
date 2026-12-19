"""Order parameter + CV pool for c-Src kinase / dasatinib unbinding (infretis external order parameter + analysis).

System: examples/systems/src_dasatinib (PDB 3G5D, chicken c-Src numbering). Works for both builds: chain B
amber99sb-ildn + GAFF2 + TIP3P, and chain A OPLS-AA/L + TIP4P (opls/): same residue numbers and ligand atom names.
Mechanism to test (Tiwary, Mondal & Berne, Sci. Adv. 3, e1700014, 2017): metastable intermediates
  1 x-ray pose -> 2 K295-E310 salt bridge broken + water-mediated, alphaC rotated out (~1 s)
  -> 3 water breaks the shielded T338 H-bond (4 ms) -> 4/5 E339 / M341 hinge contacts broken (~0.1 ms) -> 6 unbound.
Their rate matrix (SI Table S2) is not a chain: 1 -> 2/3/4/5 and 2 -> 3/4/5 all occur directly, and ONLY 5 -> 6.
Their numbering is 3G5D chain A counted 1, 2, ... over the resolved residues: offset 259 before the 298-302 gap
(Lys36 = K295) and 264 after it (Glu46/Thr74/Glu75/Met77/Asp140 = E310/T338/E339/M341/D404 here).

CV pool (CV_NAMES, distances in nm; the order parameter returns [lambda] + these):
  0  d          paper's d: |COM(M341 N, M341 O) - COM(lig N, lig N1)|  (the two hinge H-bond pairs; unbound d > 1.8)
  1  w_TB       paper's w: sum_{a in A} sum_{O} (1-(r/0.6)^6)/(1-(r/0.6)^10), A = {T338 OG1, E339 O, D404 CA},
                truncated at r = 1.2 nm (the paper gives no D_MAX; the untruncated sum is ~90 and dominated by bulk)
  2  d_KE       K295 NZ - E310 carboxylate O (min)                                   [salt bridge, state 1 -> 2]
  3  w_KE       waters bridging the salt bridge: sum_O s(r_O-NZ - 0.35) s(r_O-OE,min - 0.35)        [water switch]
  4  d_T338     T338 OG1 - lig N2 (amide N; shielded H-bond)                         [state 2 -> 3]
  5  w_T338     waters at T338 OG1: sum_O s(r - 0.35)
  6  d_M341_N   M341 N - lig N1 (thiazole N)                                          [hinge, state 4/5]
  7  d_M341_O   M341 O - lig N  (amine NH)                                            [hinge, state 4/5]
  8  d_E339     min distance E339 backbone O - ligand heavy atoms                     [state 4/5]
  9-11 rel_x, rel_y, rel_z   ligand COM in the pocket frame: origin M341 CA, e_x -> K295 CA, e_z normal to the
                plane (M341 CA, K295 CA, D404 CA); e_y = e_z x e_x.  Built on protein atoms only: valid for every frame.
  12 lig_rmsd   ligand heavy-atom RMSD to the reference pose after a fit of the core C-alpha (protein frame)
  13 n_contact  ligand-protein heavy-atom contacts: sum (1-(r/0.45)^6)/(1-(r/0.45)^12)
  14 w_lig      ligand hydration: waters with r < 0.45 of any ligand heavy atom (sigmoid sum)
  15 w_site     waters within 0.55 nm of the bound-ligand COM site (carried in the protein frame)
  16 d_aC       E310 CA - K295 CA (alphaC in/out)
  17 rmsd_aC    alphaC (304-318) C-alpha RMSD after core fit
  18 rmsd_Ploop P-loop (273-281) C-alpha RMSD after core fit
  19 rmsd_Aloop activation loop (404-432) C-alpha RMSD after core fit (411-423 are modelled, not crystal)
  20 d_Ploop    F278 CA - D404 CA (glycine-rich loop closure over the ligand)
  21 d_DFG      F405 CZ - E310 CA (DFG-in / out)
  22 cos_tilt   cos of the angle between the ligand axis (CL -> piperazine N6) and e_x of the pocket frame
  23 d_clear    clearance: min ligand-protein heavy-atom distance (capped at 1.5 nm)          [committed unbound]
  24 w_T338_ins waters INSIDE the T338 OG1 - lig N2 H-bond: sum_O s(r_O-OG1 + r_O-N2 - d_T338 - 0.10); ~1 only for a
                water on the OG1-N2 segment (state 3), ~0 for the side-on bridging water of the bound pose
s(x) = 1/(1 + exp(kappa x)), kappa = 30 nm^-1 (as the trypsin OP_npneq.py).

Wide pool (columns 25-145, added 14 Dec 2026 before the first infinit run; the paths' trajectories are deleted, so
order.txt is all that is kept): candidates for the committor fit beyond the hand-picked 25. Definitions in
POCKET_RES, LIG_FRAGS, LIG_TORS, SC_PAIRS, CHI1, BB_RES, WATER_ATOMS below.
  dres_<resid>   min heavy-atom distance ligand - pocket residue (27 residues, capped at 2 nm)
  nc_<frag>      protein contacts of a ligand fragment (as n_contact); fragments thz amd clp pym ppz hoe
  wl_<frag>      hydration of a fragment (as w_lig)
  ws_<frag>      waters at the fragment's bound sub-site (0.45 nm, carried in the protein frame)
  rmsd_<frag>    fragment RMSD to the bound pose (core fit)
  cos_/sin_<t>   ligand torsions (8)
  d_E310_R409, d_K295_D404, d_E310_R385, rs_M314_L325, rs_M314_F405, rs_F405_H384   salt bridges, R-spine
  cos_/sin_chi1_<res>   chi1 of T338 F405 K295 E310;  cos_/sin_phi|psi<resid>   hinge 339-343, DFG 403-406
  w_K295 w_E310 w_D404 w_hinge   waters H-bonded to polar pocket atoms (as w_T338)

Global lambda (lam = "global", the default; the ONE order parameter of every per-basin infinit run and of the full
StapleTIS run; see README "One lambda for the whole unbinding"):
    u_k   = (c_k - a_k) / (b_k - a_k)                ramp of stage coordinate c_k between bound (a) and passed (b)
    s_k   = clip(u_k, 0, 1) + EPS * (u_k - clip(u_k, 0, 1))      slope EPS outside the ramp: lambda still moves
                                                                inside every basin, so interfaces can sit there
    P     = s_KE' + s_T338 + s_E339 + s_M341,  s_KE' = max(s_KE, min(1, s_clear))
    lambda = min(P, 4) + s_clear,  s_clear = max(0, (d_clear - 0.45) / (DCLEAR_B - 0.45))     (no clip above)
  stage coordinates (LAMBDA_RAMPS, nm; a = bound-basin max/p99 of the 20 ns AMBER run, b = past the step):
    KE   d_KE                         0.40 -> 0.70   salt bridge broken        (state 1 -> 2)
    T338 d_T338                       0.50 -> 0.70   T338 H-bond broken        (2 -> 3)
    E339 d_E339                       0.55 -> 0.80   E339 contact broken       (3 -> 4/5)
    M341 max(d_M341_N, d_M341_O)      0.45 -> 0.70   M341 hinge H-bonds broken (3 -> 4/5)
  Levels: state 1 ~ 0, 2 ~ 1, 3 ~ 2, one hinge contact gone ~ 3 (E339 or M341: 4 and 5 in either order land at the
  same lambda), both gone / on the surface ~ 4, committed unbound lambda >= 5 <=> d_clear >= DCLEAR_B exactly
  (d_clear >= DCLEAR_B >= every b forces all four terms to >= 1, and s_KE' to 1 if the salt bridge re-closed).
  A sum is order-agnostic: skipped states (1 -> 3) and other event orders still increase lambda monotonically.
  No water CV enters lambda on purpose: whether water carries the committor (the paper's claim) is left to the
  committor fit on the CV pool, not built into the interfaces.

Boxes: orthorhombic (3 numbers) or triclinic (9 numbers in GROMACS order, e.g. the rhombic dodecahedron of
build_gmx.sh).  Molecules are made whole internally (protein: cumulative MIC along the C-alpha trace).

infretis.toml:
    [orderparameter]
    class = "SrcDasatinibCV"
    module = "/abs/path/src_orderp.py"
    conf = "/abs/path/gromacs_input/conf.gro"     # topology source (atom order)
    ref = "/abs/path/gromacs_input/ref.gro"       # bound reference pose (default: conf); use an equilibrated
                                                  # bound frame, NOT a frame that is also analysed (trypsin lesson)

Analysis:
    python src_orderp.py eval conf.gro traj.xtc [--ref ref.gro] [--stride 1] [--out cvs.txt]
"""
import argparse
import warnings

import numpy as np
import MDAnalysis as mda
from MDAnalysis.lib.distances import minimize_vectors
from MDAnalysis.lib.mdamath import triclinic_box

try:
    from infretis.classes.orderparameter import OrderParameter
except ImportError:                                   # pragma: no cover
    class OrderParameter:
        def __init__(self, description='', velocity=False):
            self.description, self.velocity_dependent = description, velocity

CV_NAMES = ['d', 'w_TB', 'd_KE', 'w_KE', 'd_T338', 'w_T338', 'd_M341_N', 'd_M341_O', 'd_E339',
            'rel_x', 'rel_y', 'rel_z', 'lig_rmsd', 'n_contact', 'w_lig', 'w_site', 'd_aC',
            'rmsd_aC', 'rmsd_Ploop', 'rmsd_Aloop', 'd_Ploop', 'd_DFG', 'cos_tilt', 'd_clear', 'w_T338_ins']
CV_NAMES_CORE = list(CV_NAMES)          # the original 25 (indices 0-24 never change)

# --- wide pool (columns 25+, added 14 Dec 2026 before b1): candidates for the committor fit beyond the hand-picked 25.
# The paths' trajectories are deleted (delete_old), so anything not in order.txt is lost; these are cheap.
POCKET_RES = [273, 274, 278, 281, 293, 294, 295, 310, 314, 323, 325, 336, 337, 338, 339, 340, 341, 342, 343, 344,
              345, 391, 393, 402, 403, 404, 405]     # heavy atom < 0.6 nm of dasatinib in the bound pose (+ F278 tip)
LIG_FRAGS = {'thz': ['C1', 'C2', 'S', 'C', 'N1', 'N'],          # aminothiazole (+ the amine NH, hinge donor)
             'amd': ['C3', 'O', 'N2'],                            # carboxamide (T338 H-bond)
             'clp': ['C4', 'C5', 'C6', 'C7', 'C8', 'C9', 'C10', 'CL'],   # 2-chloro-6-methylphenyl (back pocket)
             'pym': ['C11', 'C12', 'C13', 'C14', 'N3', 'N4', 'C15'],     # methylpyrimidine
             'ppz': ['N5', 'C16', 'C17', 'N6', 'C18', 'C19'],            # piperazine (solvent front)
             'hoe': ['C20', 'C21', 'O1']}                                # hydroxyethyl tail
LIG_TORS = {'thz_amd': ('S', 'C2', 'C3', 'O'), 'amide': ('C2', 'C3', 'N2', 'C4'), 'amd_clp': ('C3', 'N2', 'C4', 'C5'),
            'thz_N': ('N1', 'C', 'N', 'C11'), 'N_pym': ('C', 'N', 'C11', 'N4'), 'pym_ppz': ('N3', 'C13', 'N5', 'C16'),
            'ppz_eth': ('C17', 'N6', 'C20', 'C21'), 'eth_OH': ('N6', 'C20', 'C21', 'O1')}
# protein side-chain pairs (min heavy-atom distance; '*' = all side-chain heavy atoms beyond CA)
SC_PAIRS = {'d_E310_R409': ((310, 'OE1 OE2'), (409, 'NE NH1 NH2')),     # alphaC - A-loop salt bridge (Src inactive)
            'd_K295_D404': ((295, 'NZ'), (404, 'OD1 OD2')),             # K295 - DFG Asp
            'd_E310_R385': ((310, 'OE1 OE2'), (385, 'NE NH1 NH2')),     # alphaC - HRD Arg
            'rs_M314_L325': ((314, '*'), (325, '*')),                    # regulatory spine
            'rs_M314_F405': ((314, '*'), (405, '*')),
            'rs_F405_H384': ((405, '*'), (384, '*'))}
CHI1 = {'T338': ('N', 'CA', 'CB', 'OG1'), 'F405': ('N', 'CA', 'CB', 'CG'), 'K295': ('N', 'CA', 'CB', 'CG'),
        'E310': ('N', 'CA', 'CB', 'CG')}
BB_RES = [339, 340, 341, 342, 343, 403, 404, 405, 406]        # hinge + DFG backbone phi/psi
WATER_ATOMS = {'w_K295': (295, 'NZ'), 'w_E310': (310, 'OE1 OE2'), 'w_D404': (404, 'OD1 OD2'),
               'w_hinge': None}                                # hinge: M341 N, M341 O, E339 O
R_FRAG_SITE = 0.45        # nm, waters at the bound sub-site of a fragment (carried in the protein frame)
D_RES_CAP = 2.0           # nm, ligand-residue distances are exact below ~1.9 nm (prefilter), capped here
CV_NAMES = CV_NAMES_CORE + [f'dres_{r}' for r in POCKET_RES] + [f'nc_{f}' for f in LIG_FRAGS] \
    + [f'wl_{f}' for f in LIG_FRAGS] + [f'ws_{f}' for f in LIG_FRAGS] + [f'rmsd_{f}' for f in LIG_FRAGS] \
    + [f'{cs}_{t}' for t in LIG_TORS for cs in ('cos', 'sin')] + list(SC_PAIRS) \
    + [f'{cs}_chi1_{r}' for r in CHI1 for cs in ('cos', 'sin')] \
    + [f'{cs}_{a}{r}' for r in BB_RES for a in ('phi', 'psi') for cs in ('cos', 'sin')] + list(WATER_ATOMS)
KAPPA = 30.0
LAMBDA_RAMPS = {'KE': ('d_KE', 0.40, 0.70), 'T338': ('d_T338', 0.50, 0.70), 'E339': ('d_E339', 0.55, 0.80),
                'M341': ('d_M341', 0.45, 0.70)}        # PROVISIONAL (bound basin, AMBER); recalibrate per force field
EPS = 0.2                 # slope outside the ramps (in-basin resolution of lambda)
DCLEAR_A, DCLEAR_B = 0.45, 0.80   # nm; DCLEAR_B = committed unbound, PROVISIONAL until the commitment test
D_CLEAR_CAP = 1.5
R_HB_WATER, R_LIG_WATER, R_SITE = 0.35, 0.45, 0.55
TB_R0, TB_DMAX = 0.6, 1.2
R_PRE_SITE, R_PRE_LIG = 2.0, 2.4      # nm, prefilter radii (site: T338/E339/D404 + 1.2 nm cut; ligand: half-length + 1 nm)
LOOPS = {'aC': (304, 318), 'Ploop': (273, 281), 'Aloop': (404, 432)}
NONCORE = [(258, 266), (273, 281), (296, 318), (404, 432), (520, 533)]


def _sig(x):
    return 1.0 / (1.0 + np.exp(np.clip(KAPPA * x, -50, 50)))


def _rational(r, r0, n, m):
    x = np.asarray(r) / r0
    out = np.empty_like(x)
    near = np.abs(x - 1.0) < 1e-6
    out[~near] = (1 - x[~near] ** n) / (1 - x[~near] ** m)
    out[near] = n / m
    return out


def mda_dims(box):
    """infretis / GROMACS box (nm) -> MDAnalysis dimensions [a, b, c (nm), alpha, beta, gamma]."""
    b = np.asarray(box, float).ravel()
    if b.size == 3:
        return np.r_[b, 90.0, 90.0, 90.0]
    if b.size == 9:     # v1x v2y v3z v1y v1z v2x v2z v3x v3y
        m = np.array([[b[0], b[3], b[4]], [b[5], b[1], b[6]], [b[7], b[8], b[2]]])
        return triclinic_box(*m)
    if b.size == 6:
        return b
    raise ValueError(f'unrecognised box {box}')


def _dihedral(p0, p1, p2, p3):
    """Dihedral angle (rad) of four points."""
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1 = b1 / np.linalg.norm(b1)
    v, w = b0 - np.dot(b0, b1) * b1, b2 - np.dot(b2, b1) * b1
    return float(np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w)))


def _kabsch(P, Q):
    """Rotation R minimising |P R - Q| for centred P, Q."""
    H = P.T @ Q
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(U @ Vt))
    return U @ np.diag([1.0, 1.0, d]) @ Vt


class SrcCalc:
    """Index bookkeeping + the CV calculation on raw positions (nm)."""

    def __init__(self, conf, ref=None, lig_resname='LIG', water_oxygen=('SOL', 'OW')):
        u = mda.Universe(conf)
        one = lambda s: self._single(u, s)
        self.n_atoms = len(u.atoms)
        self.i_M341 = [one('resid 341 and name N'), one('resid 341 and name O')]
        self.i_ligNN1 = [one(f'resname {lig_resname} and name N'), one(f'resname {lig_resname} and name N1')]
        self.i_ligN2 = one(f'resname {lig_resname} and name N2')
        self.i_ligCL, self.i_ligN6 = one(f'resname {lig_resname} and name CL'), one(f'resname {lig_resname} and name N6')
        self.i_T338 = one('resid 338 and name OG1')
        self.i_E339O = one('resid 339 and name O')
        self.i_NZ = one('resid 295 and name NZ')
        self.i_OE = u.select_atoms('resid 310 and name OE1 OE2').indices
        self.i_TB = np.array([self.i_T338, self.i_E339O, one('resid 404 and name CA')])
        self.i_CA_M341, self.i_CA_K295 = one('resid 341 and name CA'), one('resid 295 and name CA')
        self.i_CA_D404, self.i_CA_E310 = one('resid 404 and name CA'), one('resid 310 and name CA')
        self.i_CA_F278, self.i_CZ_F405 = one('resid 278 and name CA'), one('resid 405 and name CZ')
        lig = u.select_atoms(f'resname {lig_resname}')
        if len(lig) == 0:
            raise ValueError(f'no ligand residue {lig_resname} in {conf}')
        self.i_lig = lig.indices
        self.i_lig_heavy = lig.select_atoms('not name H*').indices
        self.m_lig = lig.masses / lig.masses.sum()
        prot = u.select_atoms('protein')
        self.i_prot_heavy = prot.select_atoms('not name H*').indices
        ca = prot.select_atoms('name CA')
        self.i_CA, self.ca_resid = ca.indices, ca.resids
        core = np.ones(len(ca), bool)
        for lo, hi in NONCORE:
            core &= ~((self.ca_resid >= lo) & (self.ca_resid <= hi))
        self.core = core
        self.loop_mask = {k: (self.ca_resid >= lo) & (self.ca_resid <= hi) for k, (lo, hi) in LOOPS.items()}
        # CA index (in the CA list) of the residue of every protein heavy atom we use outside the CA trace
        res_ca = {r: k for k, r in enumerate(self.ca_resid)}
        self.ow = u.select_atoms(f'resname {water_oxygen[0]} and name {water_oxygen[1]}').indices
        if len(self.ow) == 0:
            raise ValueError('no water oxygens found (water_oxygen=%s)' % (water_oxygen,))
        self._res_ca = res_ca
        self._resid_of = dict(zip(prot.indices, prot.resids))
        self._side = sorted({self.i_T338, self.i_E339O, self.i_NZ, *self.i_OE, *self.i_M341, self.i_CZ_F405})

        # reference (bound pose): core CA (centred), ligand heavy atoms + COM in that frame, loop CAs
        r = mda.Universe(ref if ref is not None else conf)
        if len(r.atoms) != self.n_atoms:
            raise ValueError('ref and conf have different atom counts')
        if ref is None:
            warnings.warn('src_orderp: no ref given, the bound reference pose is conf itself')
        rpos, rdims = r.atoms.positions / 10.0, np.r_[r.dimensions[:3] / 10.0, r.dimensions[3:]]
        ca_ref = self._whole_ca(rpos, rdims)
        lig_ref = self._whole_lig(rpos, rdims, ca_ref)
        self.ref_core_c = ca_ref[self.core].mean(0)
        self.ref_core = ca_ref[self.core] - self.ref_core_c
        self.ref_ca = ca_ref - self.ref_core_c
        self.ref_lig = lig_ref[np.searchsorted(self.i_lig, self.i_lig_heavy)] - self.ref_core_c
        self.ref_site = (self.m_lig[:, None] * lig_ref).sum(0) - self.ref_core_c
        self._init_wide(u, lig_resname)
        self.ref_frag = {f: self.ref_lig[r].mean(0) for f, r in self.frag_rows.items()}   # sub-site centres

    def _init_wide(self, u, ln):
        hn = [str(n) for n in u.atoms.names[self.i_lig_heavy]]
        row = {n: k for k, n in enumerate(hn)}                       # ligand atom name -> row of lig_h
        self.frag_rows = {f: np.array([row[n] for n in names]) for f, names in LIG_FRAGS.items()}
        self.tors_rows = {t: [row[n] for n in names] for t, names in LIG_TORS.items()}
        sel = lambda r, names: (u.select_atoms(f'protein and resid {r} and not name H* N CA C O') if names == '*'
                                else u.select_atoms(f'protein and resid {r} and name {names}')).indices
        # protein atoms placed next to their own CA (whole protein); one list, then slices
        groups = {}
        for r in POCKET_RES:
            groups[('res', r)] = u.select_atoms(f'protein and resid {r} and not name H*').indices
        for k, (a, b) in SC_PAIRS.items():
            groups[(k, 0)], groups[(k, 1)] = sel(*a), sel(*b)
        for r, names in CHI1.items():
            groups[('chi', r)] = np.array([self._single(u, f'protein and resid {int(r[1:])} and name {n}') for n in names])
        for r in BB_RES:
            groups[('phi', r)] = np.array([self._single(u, f'protein and resid {r - 1} and name C')] + [
                self._single(u, f'protein and resid {r} and name {n}') for n in ('N', 'CA', 'C')])
            groups[('psi', r)] = np.array([self._single(u, f'protein and resid {r} and name {n}') for n in
                                           ('N', 'CA', 'C')] + [self._single(u, f'protein and resid {r + 1} and name N')])
        for k, v in WATER_ATOMS.items():
            groups[('w', k)] = (np.array([self.i_M341[0], self.i_M341[1], self.i_E339O]) if v is None else sel(*v))
        for k, g in groups.items():
            if len(g) == 0:
                raise ValueError(f'src_orderp: empty atom group {k}')
        self.w_idx = np.concatenate(list(groups.values()))
        res_of = dict(zip(u.atoms.indices, u.atoms.resids))
        self.w_ca = np.array([self._res_ca[res_of[i]] for i in self.w_idx])
        off = np.cumsum([0] + [len(g) for g in groups.values()])
        self.w_sl = {k: slice(off[j], off[j + 1]) for j, k in enumerate(groups)}
        self.res_sl = slice(off[0], off[len(POCKET_RES)])           # the pocket residues come first in groups
        self.res_off = off[:len(POCKET_RES) + 1]

    @staticmethod
    def _single(u, s):
        g = u.select_atoms(s)
        if len(g) == 0:
            raise ValueError(f'src_orderp: selection "{s}" is empty')
        if len(g) > 1:
            warnings.warn(f'src_orderp: selection "{s}" has {len(g)} atoms, using the first')
        return int(g.indices[0])

    # --- PBC -------------------------------------------------------------------------------------------------
    def _whole_ca(self, pos, dims):
        ca = pos[self.i_CA]
        steps = minimize_vectors(np.diff(ca, axis=0), dims)
        return np.vstack([ca[:1], ca[:1] + np.cumsum(steps, axis=0)])

    def _near(self, x, anchor, dims):
        return anchor + minimize_vectors(np.atleast_2d(x - anchor), dims)

    def _whole_lig(self, pos, dims, ca):
        lig = pos[self.i_lig]
        lig = lig[0] + np.vstack([[0, 0, 0], minimize_vectors(lig[1:] - lig[0], dims)])
        com = (self.m_lig[:, None] * lig).sum(0)
        anchor = ca[self._res_ca[341]]
        return lig + (self._near(com, anchor, dims)[0] - com)

    # --- CVs -------------------------------------------------------------------------------------------------
    def compute(self, pos, box):
        pos = np.asarray(pos, float)
        dims = mda_dims(box)
        ca = self._whole_ca(pos, dims)
        P = {}
        for i in self._side:                                  # side-chain / backbone atoms next to their own CA
            P[i] = self._near(pos[i], ca[self._res_ca[self._resid_of[i]]], dims)[0]
        lig = self._whole_lig(pos, dims, ca)
        L = dict(zip(self.i_lig, lig))
        com_lig = (self.m_lig[:, None] * lig).sum(0)
        dist = lambda a, b: float(np.linalg.norm(a - b))

        d = dist(0.5 * (P[self.i_M341[0]] + P[self.i_M341[1]]), 0.5 * (L[self.i_ligNN1[0]] + L[self.i_ligNN1[1]]))
        d_KE = min(dist(P[self.i_NZ], P[o]) for o in self.i_OE)
        d_T338 = dist(P[self.i_T338], L[self.i_ligN2])
        d_M341_N = dist(P[self.i_M341[0]], L[self.i_ligNN1[1]])
        d_M341_O = dist(P[self.i_M341[1]], L[self.i_ligNN1[0]])
        lig_h = lig[np.searchsorted(self.i_lig, self.i_lig_heavy)]
        d_E339 = float(np.linalg.norm(lig_h - P[self.i_E339O], axis=1).min())

        # pocket frame
        o, t, p = ca[self._res_ca[341]], ca[self._res_ca[295]], ca[self._res_ca[404]]
        ex = (t - o) / np.linalg.norm(t - o)
        ez = np.cross(ex, p - o); ez /= np.linalg.norm(ez)
        ey = np.cross(ez, ex)
        rel = [float(np.dot(com_lig - o, e)) for e in (ex, ey, ez)]
        ax = L[self.i_ligN6] - L[self.i_ligCL]
        cos_tilt = float(np.dot(ax, ex) / np.linalg.norm(ax))

        # core fit -> ligand RMSD, loop RMSDs, site point
        c = ca[self.core].mean(0)
        R = _kabsch(ca[self.core] - c, self.ref_core)          # maps current -> reference orientation
        ca_f = (ca - c) @ R
        lig_f = (lig_h - c) @ R
        lig_rmsd = float(np.sqrt(((lig_f - self.ref_lig) ** 2).sum(1).mean()))
        rmsd = {k: float(np.sqrt(((ca_f[m] - self.ref_ca[m]) ** 2).sum(1).mean())) for k, m in self.loop_mask.items()}
        site = self.ref_site @ R.T + c

        # water / contacts: prefilter once with a minimum-image shift around two anchors (pocket site, ligand COM),
        # then plain distances (triclinic distance_array on all waters is ~30 ms/frame; this is ~3 ms)
        ow = pos[self.ow]
        v1 = minimize_vectors(ow - site, dims)
        v2 = minimize_vectors(ow - com_lig, dims)
        n1, n2 = np.einsum('ij,ij->i', v1, v1) < R_PRE_SITE ** 2, np.einsum('ij,ij->i', v2, v2) < R_PRE_LIG ** 2
        wpos = np.where(n1[:, None], site + v1, com_lig + v2)[n1 | n2]
        cd = lambda A, B: np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1))
        tb = np.array([P[self.i_T338], P[self.i_E339O], ca[self._res_ca[404]]])
        r_tb = cd(tb, wpos)
        w_TB = float(_rational(r_tb[r_tb < TB_DMAX], TB_R0, 6, 10).sum())
        r_nz = cd(P[self.i_NZ][None], wpos)[0]
        r_oe = cd(np.array([P[o] for o in self.i_OE]), wpos).min(0)
        w_KE = float((_sig(r_nz - R_HB_WATER) * _sig(r_oe - R_HB_WATER)).sum())
        w_T338 = float(_sig(cd(P[self.i_T338][None], wpos)[0] - R_HB_WATER).sum())
        w_lig = float(_sig(cd(lig_h, wpos).min(0) - R_LIG_WATER).sum())
        w_site = float(_sig(cd(site[None], wpos)[0] - R_SITE).sum())

        ph = pos[self.i_prot_heavy]
        vp = minimize_vectors(ph - com_lig, dims)
        near = np.einsum('ij,ij->i', vp, vp) < R_PRE_LIG ** 2
        r_lp = cd(lig_h, com_lig + vp[near])
        n_contact = float(_rational(r_lp[r_lp < 1.0], 0.45, 6, 12).sum())
        d_clear = float(min(r_lp.min() if r_lp.size else D_CLEAR_CAP, D_CLEAR_CAP))   # exact below ~1.4 nm (prefilter)
        r_og = cd(P[self.i_T338][None], wpos)[0]
        r_n2 = cd(L[self.i_ligN2][None], wpos)[0]
        w_T338_ins = float(_sig(r_og + r_n2 - d_T338 - 0.10).sum())

        d_aC = dist(ca[self._res_ca[310]], ca[self._res_ca[295]])
        d_Ploop = dist(ca[self._res_ca[278]], ca[self._res_ca[404]])
        d_DFG = dist(P[self.i_CZ_F405], ca[self._res_ca[310]])
        core = [d, w_TB, d_KE, w_KE, d_T338, w_T338, d_M341_N, d_M341_O, d_E339, *rel, lig_rmsd, n_contact,
                w_lig, w_site, d_aC, rmsd['aC'], rmsd['Ploop'], rmsd['Aloop'], d_Ploop, d_DFG, cos_tilt,
                d_clear, w_T338_ins]
        return core + self._wide(pos, dims, ca, lig_h, com_lig, lig_f, wpos, c, R, cd, r_lp)

    def _wide(self, pos, dims, ca, lig_h, com_lig, lig_f, wpos, c, R, cd, r_lp):
        """Columns 25+ (CV_NAMES after CV_NAMES_CORE)."""
        anc = ca[self.w_ca]
        X = anc + minimize_vectors(pos[self.w_idx] - anc, dims)         # protein atoms whole (next to own CA)
        sl = self.w_sl
        out = []
        # ligand - residue min heavy-atom distance: residues brought to the image nearest the ligand COM
        A = com_lig + minimize_vectors(X[self.res_sl] - com_lig, dims)
        dm = cd(lig_h, A).min(0)
        out += [min(float(dm[self.res_off[j]:self.res_off[j + 1]].min()), D_RES_CAP) for j in range(len(POCKET_RES))]
        # per fragment: protein contacts, hydration, waters at its bound sub-site, RMSD (protein frame)
        m = r_lp < 1.0
        cw = np.zeros_like(r_lp)
        cw[m] = _rational(r_lp[m], 0.45, 6, 12)
        cont = cw.sum(1)
        r_lw = cd(lig_h, wpos)
        out += [float(cont[rows].sum()) for rows in self.frag_rows.values()]
        out += [float(_sig(r_lw[rows].min(0) - R_LIG_WATER).sum()) for rows in self.frag_rows.values()]
        for f in self.frag_rows:
            sub = self.ref_frag[f] @ R.T + c
            out.append(float(_sig(cd(sub[None], wpos)[0] - R_FRAG_SITE).sum()))
        out += [float(np.sqrt(((lig_f[rows] - self.ref_lig[rows]) ** 2).sum(1).mean())) for rows in self.frag_rows.values()]
        # ligand torsions
        for rows in self.tors_rows.values():
            a = _dihedral(*lig_h[rows])
            out += [np.cos(a), np.sin(a)]
        # side-chain pairs (same molecule, already whole)
        for k in SC_PAIRS:
            out.append(float(cd(X[sl[(k, 0)]], X[sl[(k, 1)]]).min()))
        for r in CHI1:
            a = _dihedral(*X[sl[('chi', r)]])
            out += [np.cos(a), np.sin(a)]
        for r in BB_RES:
            for k in ('phi', 'psi'):
                a = _dihedral(*X[sl[(k, r)]])
                out += [np.cos(a), np.sin(a)]
        # waters H-bonded to polar pocket atoms (wpos: prefiltered around the site and the ligand)
        for k in WATER_ATOMS:
            out.append(float(_sig(cd(X[sl[('w', k)]], wpos).min(0) - R_HB_WATER).sum()))
        return [float(x) for x in out]


_IDX = {n: i for i, n in enumerate(CV_NAMES)}


def _ramp(c, a, b):
    u = (c - a) / (b - a)
    cl = np.clip(u, 0.0, 1.0)
    return cl + EPS * (u - cl)


def global_lambda(v):
    """The single lambda of the whole unbinding from one CV row (list in CV_NAMES order) or an array (..., n_cv)."""
    v = np.asarray(v, float)
    c = {n: v[..., _IDX[n]] for n in ('d_KE', 'd_T338', 'd_E339', 'd_clear')}
    c['d_M341'] = np.maximum(v[..., _IDX['d_M341_N']], v[..., _IDX['d_M341_O']])
    s = {k: _ramp(c[n], a, b) for k, (n, a, b) in LAMBDA_RAMPS.items()}
    s_clear = np.maximum(0.0, (c['d_clear'] - DCLEAR_A) / (DCLEAR_B - DCLEAR_A))
    s['KE'] = np.maximum(s['KE'], np.minimum(1.0, s_clear))
    lam = np.minimum(s['KE'] + s['T338'] + s['E339'] + s['M341'], 4.0) + s_clear
    return float(lam) if lam.ndim == 0 else lam


class SrcDasatinibCV(OrderParameter):
    """infretis order parameter: calculate(system) -> [lambda] + CV_NAMES.

    lam = "global" (default): the single lambda of the module docstring, used by every per-basin infinit run and by
    the full StapleTIS run, so their paths and interfaces live on one axis. lam = any CV name (e.g. "d") gives that
    CV as lambda, for tests. order.txt column 1 is lambda, then the full pool in CV_NAMES order.
    """

    def __init__(self, conf='gromacs_input/conf.gro', ref=None, lig_resname='LIG', water_resname='SOL',
                 water_oxygen='OW', lam='global'):
        super().__init__(description=f'c-Src/dasatinib: lambda = {lam} + CV pool', velocity=False)
        self.calc = SrcCalc(conf, ref, lig_resname, (water_resname, water_oxygen))
        if lam != 'global' and lam not in CV_NAMES:
            raise ValueError(f'lam = {lam!r} is neither "global" nor one of {CV_NAMES}')
        self.lam_idx = None if lam == 'global' else CV_NAMES.index(lam)

    def calculate(self, system):
        v = self.calc.compute(np.asarray(system.pos, float), system.box)
        lam = global_lambda(v) if self.lam_idx is None else v[self.lam_idx]
        return [lam] + list(v)


def evaluate(conf, trajs, ref=None, stride=1, start_time=None):
    import MDAnalysis as mda
    calc = SrcCalc(conf, ref)
    u = mda.Universe(conf, *trajs)
    rows = []
    for ts in u.trajectory[::stride]:
        dims = np.r_[ts.dimensions[:3] / 10.0, ts.dimensions[3:]]
        v = calc.compute(u.atoms.positions / 10.0, dims)
        rows.append([ts.time, global_lambda(v)] + v)
    return np.array(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    e = sub.add_parser('eval', help='CVs of a trajectory (all atoms, same order as conf)')
    e.add_argument('conf')
    e.add_argument('traj', nargs='*')
    e.add_argument('--ref', default=None)
    e.add_argument('--stride', type=int, default=1)
    e.add_argument('--out', default=None)
    a = ap.parse_args()
    if a.cmd == 'eval':
        X = evaluate(a.conf, a.traj, a.ref, a.stride)
        hdr = 'time_ps lam_global ' + ' '.join(CV_NAMES)
        if a.out:
            np.savetxt(a.out, X, header=hdr, fmt='%.5g')
        else:
            print(hdr)
            for row in X:
                print(' '.join('%.4g' % v for v in row))


if __name__ == '__main__':
    main()

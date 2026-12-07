"""Order parameter and CV pool for trypsin-benzamidine unbinding (infretis).

ORDER PARAMETER (element 0, the only one infretis uses)
    lambda = distance (Angstrom) between
      - the centre of mass of the C-alpha atoms of the pocket residues index[0], and
      - the centre of mass of the ligand heavy atoms (mass-weighted; hydrogens left out).
    With the default index this is the SEEKR/SEEKR2 definition (Votapka et al. 2017, 2022): the C-alphas of
    Ser190 Cys191 Gln192 Ser195 Val213 Trp215 Gly216 Gly219 Cys220 Lys224 Tyr228, and the 9 heavy atoms of BEN.
    Crystal pose of the rebuilt system: lambda = 0.83 A.

CVS (written to order.txt for analysis; distances and coordinates in Angstrom)
    ligand position
       1  cos_angle    cos of the angle between (ligand COM - CA189) and the axis CA189 -> CA191
     2-4  rel_x/y/z    ligand COM in the pocket frame: x along CA189 -> CA191, z normal to the CA189/191/221 plane
    salt bridge with Asp189
       5  n_hbonds     ligand-Asp189 H-bonds (H...A <= 3.5 A, angle D-H...A >= 120 deg)
       6  d_salt       amidine C - Asp189 CG
       7  d_amN_OD     closest amidine N - Asp189 OD1/OD2
       8  cos_tilt     cos(ligand axis para-C -> amidine C, pocket axis site point -> Asp189 CG); 1 = amidine in S1
    water (smooth counts: sum of 1 / (1 + exp(30/nm (r - r0))))
       9  w_site       waters within 5.5 A of the site point (*)
      10  w_mouth      waters within 8.5 A of the site point
      11  w_bridge     waters within 3.5 A of both an amidine N and an Asp189 OD
      12  w_amidine    waters within 3.5 A of an amidine N
      13  w_lig        waters within 4.5 A of a ligand heavy atom
    loops: C-alpha RMSD from the reference after a fit of the protein core
      14  rmsd_L1      187-194 (Asp189 loop)
      15  rmsd_L2      215-221 (Trp215/Gly216 loop)
      16  rmsd_L3      225-230
      17  rmsd_LL      207-224
   18-20  d_L1_L2 d_L2_L3 d_L1_L3      distances between the loop C-alpha centres
    atom coordinates after the same core fit (frame of the reference structure), 3 columns per atom
     21-  BEN_<atom>_x/y/z            the ligand heavy atoms (names as in conf, e.g. BEN_C1_x)
          CA<n>_x/y/z                 the C-alphas of the site residues index[0] (e.g. CA190_x)
          CG189_x/y/z                 Asp189 CG (bottom of the S1 pocket)
    extra CVs (added 2026-12-04, appended AFTER the coordinates so all earlier column numbers stay valid;
    EXTRA_NAMES lists them in order)
       exit gates: the two routes the infinit reactive paths take out of the S1 mouth (Gln192, Gly216-Cys220)
          w_gate_loop, w_gate_cat     waters within 5 A of the gate point (centroid of the C-alphas in GATES)
          d_gate_loop, d_gate_cat     ligand COM - gate point
            loop side: Ser217, Cys220, Ser146, Tyr151 (paths 5662, 6181); catalytic side: His57, Leu99, Ser214,
            Trp215 (paths 6029, 4895, 4894 and the turned-back 4857, 4736)
       ligand contacts (closest heavy-atom distances, A)
          d_amN_S190, d_amN_G219      amidine N - Ser190 OG, amidine N - Gly219 O (the other S1 H-bonds)
          d_<res>                     ligand - residue (side chain; backbone for Gly), CONTACT_RESIDUES
          n_contacts                  smooth count of protein heavy atoms within 4.5 A of a ligand heavy atom
       side-chain gates: cos and sin of the chi angles in CHI_ANGLES (cos_<res>_chi1, sin_<res>_chi1, ...)
       velocities (A/ps; NaN without velocities, e.g. from an xtc)
          v_lambda                    d lambda / dt (ligand COM - site C-alpha centre, along their separation)
          v_x, v_y, v_z               ligand COM velocity relative to the protein core (mean core C-alpha
                                      velocity) in the pocket frame. v_lambda includes the thermal motion of the
                                      11 site C-alphas (it is the exact derivative of lambda): rms ~2 A/ps.
          Sign: the velocities as stored in the trajectory file (infretis hands the order parameter the raw
          file velocities, also on backward segments), so the order parameter is not velocity dependent and is
          never recomputed. Velocity along the path's time = value x the `vel` column of traj.txt (-1 for
          frames stored with reversed velocities). For mirrored pieces negate them (odd columns).
    (*) site point: the ligand COM of the reference structure, carried along with the protein (pocket frame)
    The column names of an instance are in its `names` attribute.

RESIDUE NUMBERS are chymotrypsin numbers, as in PDB 3PTB. If the protein has the 3PTB sequence (223 residues,
incl. Gly184A, Gly188A, Ala221A), residues are matched by position, so the structure file may use any numbering
(sequential 1-223 as in CHARMM-GUI's .gro, or chymotrypsin numbers). Other proteins (e.g. the old 220-residue
build) are matched by the residue numbers in the file.

REFERENCE STRUCTURE (`ref`): a bound pose with the same atoms as `conf`; it sets the site point and the loop
reference. Default: refframe.pdb next to `conf` if present, else `conf` itself.

infretis.toml:
    [orderparameter]
    class = "TrypsinCVs"                 # "COM_Distance" also works
    module = "OP_npneq.py"
    index = ["190 191 192 195 213 215 216 219 220 224 228", "BEN"]
    # optional: conf, ref, water_resname ("TIP3"), water_oxygen ("OH2")

Command line:
    python OP_npneq.py eval <conf> [traj ...] [--stride 10] [--out cvs.txt]
"""
import argparse
import os

import numpy as np
import MDAnalysis as mda
from MDAnalysis.lib.distances import distance_array

try:
    from infretis.classes.orderparameter import OrderParameter
except ImportError:                                     # standalone use without infretis
    class OrderParameter:
        def __init__(self, description='', velocity=False):
            self.description, self.velocity_dependent = description, velocity


# =====================================================================================================================
# Settings
# =====================================================================================================================
# scalar CVs; the atom coordinates follow them (their names depend on the structure, see TrypsinCVs.names)
CV_NAMES = ['lambda', 'cos_angle', 'rel_x', 'rel_y', 'rel_z',
            'n_hbonds', 'd_salt', 'd_amN_OD', 'cos_tilt',
            'w_site', 'w_mouth', 'w_bridge', 'w_amidine', 'w_lig',
            'rmsd_L1', 'rmsd_L2', 'rmsd_L3', 'rmsd_LL', 'd_L1_L2', 'd_L2_L3', 'd_L1_L3']

# extra CVs, appended after the atom coordinates (see the module docstring)
GATES = {'loop': ('217', '220', '146', '151'), 'cat': ('57', '99', '214', '215')}
R_GATE = 0.5                                  # nm
CONTACT_RESIDUES = ('57', '99', '192', '195', '214', '215', '216', '217', '219', '220')
R_CONTACT = 0.45                              # nm, protein heavy atom - ligand heavy atom
CHI_ANGLES = {'190': ('chi1',), '192': ('chi1', 'chi2'), '195': ('chi1',), '215': ('chi1', 'chi2'),
              '57': ('chi1', 'chi2'), '99': ('chi1',)}
CHI_ATOMS = {'chi1': ('N', 'CA', 'CB', ('CG', 'OG', 'SG', 'CG1')),
             'chi2': ('CA', 'CB', ('CG',), ('CD', 'CD1', 'ND1', 'OD1', 'SD'))}
EXTRA_NAMES = (['w_gate_loop', 'w_gate_cat', 'd_gate_loop', 'd_gate_cat', 'd_amN_S190', 'd_amN_G219']
               + [f'd_{r}' for r in CONTACT_RESIDUES] + ['n_contacts']
               + [f'{f}_{r}_{c}' for r, cs in CHI_ANGLES.items() for c in cs for f in ('cos', 'sin')]
               + ['v_lambda', 'v_x', 'v_y', 'v_z'])

DEFAULT_INDEX = ['190 191 192 195 213 215 216 219 220 224 228', 'BEN']
LOOPS = {'L1': range(187, 195), 'L2': range(215, 222), 'L3': range(225, 231), 'LL': range(207, 225)}

# lengths in nm (positions are in nm)
R_SITE, R_MOUTH = 0.55, 0.85                  # water around the site point
R_WATER_HB, R_WATER_LIG = 0.35, 0.45          # water at an amidine N / Asp189 O, water at a ligand heavy atom
HB_DIST, HB_ANGLE = 0.35, 120.0               # H-bond: H...acceptor (nm), donor-H...acceptor (deg)
KAPPA = 30.0                                  # nm^-1, steepness of the switching function

# =====================================================================================================================
# Trypsin residues by chymotrypsin number
# =====================================================================================================================
TRYPSIN_SEQ = ('IVGGYTCGANTVPYQVSLNSGYHFCGGSLINSQWVVSAAHCYKSGIQVRLGEDNINVVEGNEQFISASKSIVHPSYNSNTLNNDIMLIKLKSAASLNSRVAS'
               'ISLPTSCASAGTQCLISGWGNTKSSGTSYPDVLKCLKAPILSDSSCKSAYPGQITSNMFCAGYLEGGKDSCQGDSGGPVVCSGKLQGIVSWGSGCAQKNKPGVY'
               'TKVCNYVSWIKQTIASN')
# chymotrypsin numbers of these 223 residues: 16-245 minus the gaps, plus the insertions 184A, 188A, 221A
GAPS, INSERTIONS = (35, 36, 68, 126, 131, 205, 206, 207, 208, 218), (184, 188, 221)
TRYPSIN_LABELS = [lab for n in range(16, 246) if n not in GAPS
                  for lab in ([f'{n}A', str(n)] if n in INSERTIONS else [str(n)])]
AA = {'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C', 'GLN': 'Q', 'GLU': 'E', 'GLY': 'G', 'HIS': 'H',
      'HSD': 'H', 'HSE': 'H', 'HSP': 'H', 'HID': 'H', 'HIE': 'H', 'HIP': 'H', 'CYX': 'C', 'ILE': 'I', 'LEU': 'L',
      'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P', 'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V'}


def trypsin_lookup(u):
    """{chymotrypsin label ('189', '221A', ...): Residue} for the protein in universe u."""
    chain = [r for r in u.residues if r.resname in AA]
    if ''.join(AA[r.resname] for r in chain) == TRYPSIN_SEQ:          # 3PTB sequence: match by position
        return dict(zip(TRYPSIN_LABELS, chain))
    lookup = {}                                                       # other protein: numbers in the file
    for r in chain:
        label = f'{r.resid}{getattr(r, "icode", "")}'.strip()
        if label in lookup:
            raise ValueError(f'residue number {label} occurs twice in the structure')
        lookup[label] = r
    return lookup


def residue(lookup, label, aa=None):
    """Residue `label`; `aa` (one-letter code) checks the residue type."""
    r = lookup.get(str(label))
    if r is None:
        raise ValueError(f'trypsin residue {label} not found in the structure')
    if aa is not None and AA[r.resname] != aa:
        raise ValueError(f'trypsin residue {label} is {r.resname}, expected {aa}: check the numbering')
    return r


def atom(lookup, label, name, aa=None):
    """Index of atom `name` of residue `label`."""
    return residue(lookup, label, aa).atoms.select_atoms(f'name {name}').indices[0]


# =====================================================================================================================
# Geometry (positions in nm, orthorhombic box)
# =====================================================================================================================
def box_lengths(box):
    b = np.asarray(box, dtype=float).ravel()
    if b.size >= 9 and np.any(np.abs(b[3:9]) > 1e-6):
        raise ValueError('OP_npneq: triclinic boxes are not supported')
    return b[:3]


def mic(v, L):
    """Minimum-image vector(s)."""
    return v - L * np.round(v / L)


def make_whole(pos, L):
    """Atom group made whole around its first atom (for groups smaller than half the box)."""
    return pos[0] + mic(pos - pos[0], L)


def chain_whole(pos, L):
    """Chain made whole by following the minimum-image steps between consecutive atoms."""
    return np.vstack([pos[:1], pos[0] + np.cumsum(mic(np.diff(pos, axis=0), L), axis=0)])


def pocket_frame(o, t, p, L):
    """Rows e_x, e_y, e_z: e_x along o -> t, e_z normal to the plane (o, t, p)."""
    ex = mic(t - o, L)
    ex /= np.linalg.norm(ex)
    ez = np.cross(ex, mic(p - o, L))
    ez /= np.linalg.norm(ez)
    return np.array([ex, np.cross(ez, ex), ez])


def kabsch(P, Q):
    """Rotation R that minimises |(P - <P>) R - (Q - <Q>)| (rows are points)."""
    U, _, Vt = np.linalg.svd((P - P.mean(0)).T @ (Q - Q.mean(0)))
    return U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def switch(r, r0):
    """Smooth step: 1 for r << r0, 0 for r >> r0."""
    return 1.0 / (1.0 + np.exp(np.clip(KAPPA * (r - r0), -60.0, 60.0)))


def dihedral(p, L):
    """Dihedral angle (rad) of four points, minimum image along the chain of bonds."""
    b0, b1, b2 = mic(p[0] - p[1], L), mic(p[2] - p[1], L), mic(p[3] - p[2], L)
    b1n = b1 / np.linalg.norm(b1)
    v = b0 - (b0 @ b1n) * b1n
    w = b2 - (b2 @ b1n) * b1n
    return float(np.arctan2(np.cross(b1n, v) @ w, v @ w))


def donor_h_pairs(u, group):
    """(donor, hydrogen) index pairs of an atom group, from the bond lengths in u (< 1.2 A)."""
    donors = group.select_atoms('name N* O*')
    hydrogens = group.select_atoms('name H*')
    i, j = np.nonzero(distance_array(donors.positions, hydrogens.positions, box=u.dimensions) < 1.2)
    return np.column_stack([donors.indices[i], hydrogens.indices[j]])


def count_hbonds(dh, acceptors, pos, L):
    """Number of (donor-H, acceptor) pairs within HB_DIST with a donor-H...acceptor angle >= HB_ANGLE."""
    h = pos[dh[:, 1]]
    v_hd = mic(pos[dh[:, 0]] - h, L)                                   # (pairs, 3)
    v_ha = mic(pos[acceptors][None] - h[:, None], L)                    # (pairs, acceptors, 3)
    r_ha = np.linalg.norm(v_ha, axis=-1)
    cos = np.einsum('pak,pk->pa', v_ha, v_hd) / (r_ha * np.linalg.norm(v_hd, axis=-1)[:, None])
    return int(np.sum((r_ha <= HB_DIST) & (cos <= np.cos(np.radians(HB_ANGLE)))))


# =====================================================================================================================
# Order parameter
# =====================================================================================================================
class TrypsinCVs(OrderParameter):
    """[lambda, CVs..., atom coordinates...] with column names `self.names`; see the module docstring."""

    def __init__(self, index=DEFAULT_INDEX, conf='../gromacs_input/conf.gro', ref=None,
                 water_resname='TIP3', water_oxygen='OH2', loops=None):
        super().__init__(description='trypsin-benzamidine: pocket-ligand COM distance (A) + CVs', velocity=False)
        u = mda.Universe(conf)
        trp = trypsin_lookup(u)

        # pocket: C-alphas for lambda, CA 189/191/221 for the pocket frame, Asp189 side chain
        self.site_ca = np.array([atom(trp, lab, 'CA') for lab in index[0].split()])
        self.ca189, self.cg189 = atom(trp, '189', 'CA', 'D'), atom(trp, '189', 'CG', 'D')
        self.ca191, self.ca221 = atom(trp, '191', 'CA', 'C'), atom(trp, '221', 'CA', 'Q')
        asp189 = residue(trp, '189', 'D').atoms
        self.od189 = asp189.select_atoms('name OD1 OD2').indices

        # ligand: all atoms, heavy atoms with mass weights (lambda), amidine N, amidine C, para C
        self._select_ligand(u, index[1])

        # H-bonds between ligand and Asp189
        self.lig_dh, self.asp_dh = donor_h_pairs(u, self.lig_group), donor_h_pairs(u, asp189)
        self.lig_acc = self.lig_group.select_atoms('name N* O*').indices
        self.asp_acc = asp189.select_atoms('name N* O*').indices

        # water oxygens
        self.water_o = u.select_atoms(f'resname {water_resname} and name {water_oxygen}').indices
        if len(self.water_o) == 0:
            raise ValueError(f'OP_npneq: no water oxygens "{water_resname} {water_oxygen}" in {conf}')

        # protein C-alphas in chain order; loops and core by chymotrypsin number (184A counts as 184)
        chain = sorted(trp.values(), key=lambda r: r.ix)
        self.chain_ca = np.array([r.atoms.select_atoms('name CA').indices[0] for r in chain])
        number = {r.ix: int(lab.rstrip('A')) for lab, r in trp.items()}
        numbers = np.array([number[r.ix] for r in chain])
        loops = loops or LOOPS
        self.loop_idx = {k: np.flatnonzero(np.isin(numbers, list(v))) for k, v in loops.items()}
        in_loop = np.isin(numbers, [n for v in loops.values() for n in v])
        self.core_idx = np.flatnonzero(~in_loop & (numbers > 20) & (numbers < 240))

        # extra CVs: exit gates, ligand contacts, side-chain chi angles
        self.gate_ca = {k: np.array([atom(trp, lab, 'CA') for lab in labs]) for k, labs in GATES.items()}
        self.og190 = atom(trp, '190', 'OG', 'S')
        self.o219 = atom(trp, '219', 'O', 'G')
        self.contact = {}
        for lab in CONTACT_RESIDUES:
            r = residue(trp, lab)
            sel = 'name N CA C O' if r.resname == 'GLY' else 'not name H* and not name N CA C O'
            self.contact[lab] = r.atoms.select_atoms(sel).indices
        self.protein_heavy = u.select_atoms('protein and not name H*').indices
        self.chi = []
        for lab, chis in CHI_ANGLES.items():
            r = residue(trp, lab)
            for c in chis:
                idx = []
                for spec in CHI_ATOMS[c]:
                    names = (spec,) if isinstance(spec, str) else spec
                    hit = [r.atoms.select_atoms(f'name {n}').indices for n in names]
                    hit = [h[0] for h in hit if len(h)]
                    if not hit:
                        raise ValueError(f'OP_npneq: residue {lab} {r.resname} has no atom {names} for {c}')
                    idx.append(hit[0])
                self.chi.append(np.array(idx))

        # column names: scalar CVs, then x/y/z of the ligand heavy atoms, the site C-alphas and Asp189 CG,
        # then the extra CVs
        atoms = ([f'BEN_{n}' for n in self.lig_group.names[self.heavy]]
                 + [f'CA{lab}' for lab in index[0].split()] + ['CG189'])
        self.names = CV_NAMES + [f'{a}_{xyz}' for a in atoms for xyz in 'xyz'] + EXTRA_NAMES

        self._set_reference(u, conf, ref)

    def _select_ligand(self, u, spec):
        """Ligand by residue name ('BEN') or residue number; finds the benzamidine atoms by geometry."""
        sel = f'resid {spec}' if str(spec).isdigit() else f'resname {spec}'
        lig = u.select_atoms(f'({sel}) and not protein')
        nitrogens, carbons = lig.select_atoms('name N*'), lig.select_atoms('name C*')
        if lig.n_residues != 1 or nitrogens.n_atoms != 2 or carbons.n_atoms != 7:
            raise ValueError(f'OP_npneq: ligand "{spec}" does not select one benzamidine '
                             f'(found {", ".join(sorted(set(lig.resnames))) or "nothing"}); give its name, "BEN"')
        self.lig_group = lig
        self.lig = lig.indices
        local = {a.index: k for k, a in enumerate(lig)}                 # atom index -> position in self.lig
        heavy = lig.select_atoms('not name H*')
        if np.any(heavy.masses <= 0):
            raise ValueError('OP_npneq: ligand heavy atoms have no masses in the structure file')
        self.heavy = np.array([local[i] for i in heavy.indices])
        self.heavy_w = heavy.masses / heavy.masses.sum()
        self.amN = np.array([local[i] for i in nitrogens.indices])
        # amidine C: the carbon bonded to both N; para C: the carbon farthest from the amidine C
        d_cn = distance_array(carbons.positions, nitrogens.positions, box=u.dimensions).max(axis=1)
        c_amidine = carbons[np.argmin(d_cn)]
        d_cc = distance_array(c_amidine.position[None], carbons.positions, box=u.dimensions)[0]
        self.c_amidine, self.c_para = local[c_amidine.index], local[carbons[np.argmax(d_cc)].index]

    def _set_reference(self, u, conf, ref):
        """Bound reference: loop C-alphas (core frame) and the site point (pocket frame)."""
        if ref is None:
            candidate = os.path.join(os.path.dirname(os.path.abspath(conf)), 'refframe.pdb')
            ref = candidate if os.path.isfile(candidate) else conf
        r = mda.Universe(ref) if ref != conf else u
        if r.atoms.n_atoms != u.atoms.n_atoms:
            raise ValueError(f'OP_npneq: reference {ref} has {r.atoms.n_atoms} atoms, conf has {u.atoms.n_atoms}')
        self.ref = ref
        pos = r.atoms.positions / 10.0
        L = box_lengths(r.dimensions[:3] / 10.0) if r.dimensions is not None else np.full(3, 1e3)   # no box: no PBC
        ca = chain_whole(pos[self.chain_ca], L)
        self.core_ref = ca[self.core_idx]
        self.loop_ref = {k: ca[v] for k, v in self.loop_idx.items()}
        frame = pocket_frame(pos[self.ca189], pos[self.ca191], pos[self.ca221], L)
        self.site_local = frame @ mic(self.ligand_com(make_whole(pos[self.lig], L)) - pos[self.ca189], L)

    def ligand_com(self, lig):
        """Mass-weighted centre of the ligand heavy atoms (lig: whole ligand positions)."""
        return self.heavy_w @ lig[self.heavy]

    # -----------------------------------------------------------------------------------------------------------------
    def calculate(self, system):
        """infretis entry point: system.pos and system.box in nm, system.vel in nm/ps (the file's velocities)."""
        vel = getattr(system, 'vel', None)
        vel = np.asarray(vel, dtype=float) if vel is not None and np.size(vel) > 0 else None
        return self.compute(np.asarray(system.pos, dtype=float), system.box, vel)

    def compute(self, pos, box, vel=None):
        """All CVs (in the order of `names`) from positions and box in nm and velocities in nm/ps (or None)."""
        L = box_lengths(box)
        box6 = np.r_[L, 90.0, 90.0, 90.0]                               # box for MDAnalysis distance_array
        lig = make_whole(pos[self.lig], L)
        lig_com = self.ligand_com(lig)
        site_com = make_whole(pos[self.site_ca], L).mean(0)            # C-alphas: equal masses
        o = pos[self.ca189]
        frame = pocket_frame(o, pos[self.ca191], pos[self.ca221], L)
        site = o + frame.T @ self.site_local                            # bound ligand COM, moving with the protein
        cv = {}

        # ligand position
        cv['lambda'] = 10 * np.linalg.norm(mic(lig_com - site_com, L))
        d = mic(lig_com - o, L)
        cv['cos_angle'] = cosine(d, frame[0])
        cv['rel_x'], cv['rel_y'], cv['rel_z'] = 10 * frame @ d

        # salt bridge with Asp189
        cg = pos[self.cg189]
        cv['n_hbonds'] = (count_hbonds(self.lig_dh, self.asp_acc, pos, L)
                          + count_hbonds(self.asp_dh, self.lig_acc, pos, L))
        cv['d_salt'] = 10 * np.linalg.norm(mic(lig[self.c_amidine] - cg, L))
        cv['d_amN_OD'] = 10 * distance_array(lig[self.amN], pos[self.od189], box=box6).min()
        cv['cos_tilt'] = cosine(lig[self.c_amidine] - lig[self.c_para], mic(cg - site, L))

        # water (only the waters near the pocket or the ligand matter for the short-range counts)
        ow = pos[self.water_o]
        r_site = distance_array(site[None], ow, box=box6)[0]
        cv['w_site'] = switch(r_site, R_SITE).sum()
        cv['w_mouth'] = switch(r_site, R_MOUTH).sum()
        near = ow[(r_site < 2.0) | (distance_array(lig_com[None], ow, box=box6)[0] < 1.5)]
        at_amN = switch(distance_array(lig[self.amN], near, box=box6).min(0), R_WATER_HB)
        at_od = switch(distance_array(pos[self.od189], near, box=box6).min(0), R_WATER_HB)
        cv['w_bridge'] = (at_amN * at_od).sum()
        cv['w_amidine'] = at_amN.sum()
        cv['w_lig'] = switch(distance_array(lig[self.heavy], near, box=box6).min(0), R_WATER_LIG).sum()

        # loops: fit the core C-alphas onto the reference, then the loop RMSDs
        ca = chain_whole(pos[self.chain_ca], L)
        core = ca[self.core_idx]
        R = kabsch(core, self.core_ref)
        centre = {}
        for k, idx in self.loop_idx.items():
            fitted = (ca[idx] - core.mean(0)) @ R + self.core_ref.mean(0)
            cv[f'rmsd_{k}'] = 10 * np.sqrt(np.mean(np.sum((fitted - self.loop_ref[k]) ** 2, axis=1)))
            centre[k] = ca[idx].mean(0)
        for a, b in (('L1', 'L2'), ('L2', 'L3'), ('L1', 'L3')):
            cv[f'd_{a}_{b}'] = 10 * np.linalg.norm(centre[a] - centre[b])

        # atom coordinates after the core fit: all atoms placed in the same periodic image as the core first
        c0 = core.mean(0)
        near_core = lambda x: c0 + mic(x - c0, L)                       # noqa: E731
        lig_shift = near_core(lig_com) - lig_com
        atoms = np.vstack([lig[self.heavy] + lig_shift,
                           near_core(pos[self.site_ca]),
                           near_core(pos[[self.cg189]])])
        coords = 10 * ((atoms - c0) @ R + self.core_ref.mean(0))

        # extra CVs: exit gates (water count and ligand distance)
        ex = {}
        ow_pocket = ow[r_site < 2.5]                                    # gate points lie within ~1.3 nm of the site
        for k, idx in self.gate_ca.items():
            g = make_whole(pos[idx], L).mean(0)
            ex[f'w_gate_{k}'] = switch(distance_array(g[None], ow_pocket, box=box6)[0], R_GATE).sum()
            ex[f'd_gate_{k}'] = 10 * np.linalg.norm(mic(lig_com - g, L))

        # ligand contacts
        lig_heavy = lig[self.heavy]
        ex['d_amN_S190'] = 10 * distance_array(lig[self.amN], pos[[self.og190]], box=box6).min()
        ex['d_amN_G219'] = 10 * distance_array(lig[self.amN], pos[[self.o219]], box=box6).min()
        for lab, idx in self.contact.items():
            ex[f'd_{lab}'] = 10 * distance_array(lig_heavy, pos[idx], box=box6).min()
        ex['n_contacts'] = switch(distance_array(lig_heavy, pos[self.protein_heavy], box=box6).min(0), R_CONTACT).sum()

        # side-chain chi angles
        k = 0
        for lab, chis in CHI_ANGLES.items():
            for c in chis:
                phi = dihedral(pos[self.chi[k]], L)
                ex[f'cos_{lab}_{c}'], ex[f'sin_{lab}_{c}'] = np.cos(phi), np.sin(phi)
                k += 1

        # velocities (file velocities, nm/ps -> A/ps)
        if vel is None:
            ex['v_lambda'] = ex['v_x'] = ex['v_y'] = ex['v_z'] = np.nan
        else:
            v_lig = self.heavy_w @ vel[self.lig[self.heavy]]
            d_ls = mic(lig_com - site_com, L)
            ex['v_lambda'] = 10 * (v_lig - vel[self.site_ca].mean(0)) @ d_ls / np.linalg.norm(d_ls)
            ex['v_x'], ex['v_y'], ex['v_z'] = 10 * frame @ (v_lig - vel[self.chain_ca[self.core_idx]].mean(0))

        return ([float(cv[k]) for k in CV_NAMES] + coords.ravel().tolist()
                + [float(ex[k]) for k in EXTRA_NAMES])


COM_Distance = TrypsinCVs        # name of the class in OP_new26.py, for existing infretis.toml files


# =====================================================================================================================
# Command line: CVs of a structure or trajectory
# =====================================================================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    ev = sub.add_parser('eval', help='CVs of the frames of a structure or trajectory')
    ev.add_argument('conf')
    ev.add_argument('traj', nargs='*')
    ev.add_argument('--index', nargs=2, default=DEFAULT_INDEX)
    ev.add_argument('--ref')
    ev.add_argument('--water', nargs=2, default=['TIP3', 'OH2'], metavar=('RESNAME', 'OXYGEN'))
    ev.add_argument('--stride', type=int, default=1)
    ev.add_argument('--out')
    a = ap.parse_args()

    op = TrypsinCVs(a.index, conf=a.conf, ref=a.ref, water_resname=a.water[0], water_oxygen=a.water[1])
    u = mda.Universe(a.conf, *a.traj)
    rows = np.array([[ts.time] + op.compute(ts.positions / 10.0, ts.dimensions[:3] / 10.0,
                                            ts.velocities / 10.0 if ts.has_velocities else None)
                     for ts in u.trajectory[::a.stride]])
    if a.out:
        np.savetxt(a.out, rows, header='time ' + ' '.join(op.names), fmt='%.5f')
    width = max(map(len, op.names))
    for name, col in zip(op.names, rows[:, 1:].T):
        print(f'{name:>{width}s}  mean {col.mean():9.3f}  min {col.min():9.3f}  max {col.max():9.3f}')


if __name__ == '__main__':
    main()

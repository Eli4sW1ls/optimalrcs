"""Build the hydrophobic cavity + fullerene (C60) ligand system in TIP4P water for GROMACS.

Model lineage (see README.md for sources and which numbers are reconstructed):
  - wall / pocket: Setny, Baron & McCammon, JCTC 6, 2866 (2010): hemispherical pocket (R = 0.8 nm there) in a
    paraffin-like wall of LJ pseudo-atoms on an HCP grid (lattice constant 0.125 nm, sigma = 0.4152 nm,
    epsilon = 0.0024 kJ/mol), TIP4P water.
  - fullerene ligand + 'cavity atoms see the ligand, wall atoms do not': Mondal, Morrone & Berne, PNAS 110, 13277
    (2013); Tiwary, Mondal, Morrone & Berne, PNAS 112, 12015 (2015). Their SI (exact numbers) was not accessible,
    so the ligand LJ, the pocket radius and the cavity-atom shell are choices made here.

Coarser lattice: the default HCP spacing is 0.20 nm instead of 0.125 nm (4x fewer wall atoms; GROMACS' Verlet scheme
computes frozen-frozen cluster pairs too), with epsilon scaled by the number-density ratio (a/0.125)^3 so the
integrated (continuum) wall-water attraction is the same. --lattice 0.125 gives the original grid.

Box: wall slab at the bottom, a TIP4P slab on top of it with a free liquid-vapour surface and a vacuum gap above
(as Setny et al.: fixed walls + vacuum), so the bulk density sets itself and all runs are NVT with a frozen wall.

Atom order in conf.gro: LIG (60) | CAV (pocket-lining wall atoms) | WAL (rest of the wall) | SOL (OW HW1 HW2 MW).
Writes: conf.gro (solvated), topol.top, index.ndx, geometry.json (pocket centre etc., read by cavity_orderp.py).

    python build.py --out . [--radius 1.0] [--lattice 0.20] [--box-xy 4.4] [--water-height 4.0]
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

PHI = (1 + 5 ** 0.5) / 2

# --- force field (sigma nm, epsilon kJ/mol) -------------------------------------------------------------------
TIP4P = dict(sigma=0.315365, epsilon=0.648520, qH=0.52, qM=-1.04, doh=0.09572, dhh=0.15139, a_vs=0.128012065)
WALL_SIGMA, WALL_EPS_0125 = 0.4152, 0.0024          # Setny 2010, for the 0.125 nm HCP grid
C60_SIGMA, C60_EPS = 0.33997, 0.35982               # GAFF 'ca' carbon (choice; Berne SI not accessible)
C60_BOND = 0.1418                                   # mean C-C bond (nm); the cage is held by an elastic network
ENM_CUTOFF, ENM_K = 0.30, 20000.0                   # network bonds: all intra-cage pairs < 0.30 nm (1st-3rd nbrs)


def c60_coordinates():
    """Truncated icosahedron: cyclic permutations of (0,±1,±3φ), (±1,±(2+φ),±2φ), (±φ,±2,±(2φ+1)), edge 2."""
    base = [(0, 1, 3 * PHI), (1, 2 + PHI, 2 * PHI), (PHI, 2, 2 * PHI + 1)]
    pts = set()
    for b in base:
        for sx in (1, -1):
            for sy in (1, -1):
                for sz in (1, -1):
                    v = (b[0] * sx, b[1] * sy, b[2] * sz)
                    for k in range(3):                        # cyclic (even) permutations
                        pts.add(tuple(round(v[(i + k) % 3], 9) for i in range(3)))
    xyz = np.array(sorted(pts)) * (C60_BOND / 2.0)
    assert len(xyz) == 60, len(xyz)
    d = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
    nn = np.sort(d, axis=1)[:, 1:4]
    assert np.allclose(nn, C60_BOND, atol=1e-6), 'C60 geometry'
    return xyz - xyz.mean(0)


def hcp_slab(a, lx_target, ly_target, thickness):
    """HCP grid (nearest-neighbour distance a), xy-periodic; returns positions and the commensurate box."""
    nx = max(2, int(round(lx_target / a)))
    ny = max(2, 2 * int(round(ly_target / (a * np.sqrt(3)))))           # even number of rows
    dz = a * np.sqrt(2.0 / 3.0)                                          # layer spacing
    nz = int(np.floor(thickness / dz)) + 1
    lx, ly = nx * a, ny * a * np.sqrt(3) / 2
    pos = []
    for k in range(nz):
        shift = (0.0, 0.0) if k % 2 == 0 else (a / 2, a * np.sqrt(3) / 6)   # ABAB stacking
        for j in range(ny):
            xoff = (a / 2) * (j % 2)
            for i in range(nx):
                pos.append(((i * a + xoff + shift[0]) % lx, (j * a * np.sqrt(3) / 2 + shift[1]) % ly, k * dz))
    pos = np.array(pos)
    return pos, lx, ly, (nz - 1) * dz


def lb(s1, e1, s2, e2):
    return 0.5 * (s1 + s2), np.sqrt(e1 * e2)


def c6c12(s, e):
    return 4 * e * s ** 6, 4 * e * s ** 12


def write_gro(path, title, atoms, box):
    with open(path, 'w') as f:
        f.write(f'{title}\n{len(atoms)}\n')
        for n, (resi, resn, name, x) in enumerate(atoms, 1):
            f.write(f'{resi % 100000:5d}{resn:<5s}{name:>5s}{n % 100000:5d}{x[0]:8.3f}{x[1]:8.3f}{x[2]:8.3f}\n')
        f.write(f'{box[0]:10.5f}{box[1]:10.5f}{box[2]:10.5f}\n')


def topology(n_cav, n_wal, n_sol, eps_wall):
    types = {  # name: (mass, sigma, eps)
        'CL': (12.011, C60_SIGMA, C60_EPS),
        'CV': (14.027, WALL_SIGMA, eps_wall),
        'WL': (14.027, WALL_SIGMA, eps_wall),
        'OW': (15.9994, TIP4P['sigma'], TIP4P['epsilon']),
        'HW': (1.008, 0.0, 0.0),
        'MW': (0.0, 0.0, 0.0),
    }
    out = ['; cavity + C60 ligand in TIP4P water -- generated by build.py (self-contained, explicit C6/C12)',
           '[ defaults ]', '; nbfunc comb-rule gen-pairs fudgeLJ fudgeQQ', '  1      1         no        1.0     1.0', '',
           '[ atomtypes ]', '; name  at.num  mass  charge ptype  c6  c12']
    atnum = {'CL': 6, 'CV': 6, 'WL': 6, 'OW': 8, 'HW': 1, 'MW': 0}
    for name, (m, s, e) in types.items():
        c6, c12 = c6c12(s, e)
        ptype = 'D' if name == 'MW' else 'A'
        out.append(f'  {name:3s} {atnum[name]:3d} {m:9.4f} 0.000 {ptype}  {c6:.6e} {c12:.6e}')
    # explicit cross terms, Lorentz-Berthelot; ligand-WALL purely repulsive (Berne: only cavity atoms see the ligand)
    out += ['', '[ nonbond_params ]', '; i  j  func  c6  c12   (Lorentz-Berthelot; CL-WL repulsive only; wall-wall off: frozen, 0.2 nm apart)']
    lj = [k for k in types if types[k][2] > 0]
    out += ['  CV  CV  1  0.0 0.0', '  WL  WL  1  0.0 0.0']
    for i, a in enumerate(lj):
        for b in lj[i + 1:]:
            s, e = lb(types[a][1], types[a][2], types[b][1], types[b][2])
            c6, c12 = c6c12(s, e)
            if {a, b} == {'CL', 'WL'}:
                c6 = 0.0
            if a in ('CV', 'WL') and b in ('CV', 'WL'):      # wall pseudo-atoms do not see each other
                c6 = c12 = 0.0
            out.append(f'  {a:3s} {b:3s} 1  {c6:.6e} {c12:.6e}')

    # ligand: rigid-ish C60 via an elastic network, all intra-cage nonbonded excluded
    xyz = c60_coordinates()
    d = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
    out += ['', '[ moleculetype ]', 'LIG  3', '', '[ atoms ]']
    out += [f'  {i + 1:3d} CL 1 C60 C{i + 1:<3d} {i + 1:3d} 0.0 12.011' for i in range(60)]
    out += ['', '[ bonds ]', '; elastic network: all pairs < %.2f nm' % ENM_CUTOFF]
    for i in range(60):
        for j in range(i + 1, 60):
            if d[i, j] < ENM_CUTOFF:
                out.append(f'  {i + 1:3d} {j + 1:3d} 1 {d[i, j]:.5f} {ENM_K:.1f}')
    out += ['', '[ exclusions ]']
    out += [f'  {i + 1} ' + ' '.join(str(j + 1) for j in range(i + 1, 60)) for i in range(59)]
    out += ['', '#ifdef POSRES_LIG', '[ position_restraints ]']
    out += [f'  {i + 1:3d} 1 1000 1000 1000' for i in range(60)]
    out += ['#endif']

    for mol, at in (('CAV', 'CV'), ('WAL', 'WL')):
        out += ['', '[ moleculetype ]', f'{mol}  1', '', '[ atoms ]', f'  1 {at} 1 {mol} {at} 1 0.0 14.027',
                '', '#ifdef POSRES_WALL', '[ position_restraints ]', '  1 1 50000 50000 50000', '#endif']

    t = TIP4P
    out += ['', '[ moleculetype ]', 'SOL  2', '', '[ atoms ]',
            '  1 OW 1 SOL OW  1 0.0     15.9994',
            f'  2 HW 1 SOL HW1 1 {t["qH"]:.2f} 1.008',
            f'  3 HW 1 SOL HW2 1 {t["qH"]:.2f} 1.008',
            f'  4 MW 1 SOL MW  1 {t["qM"]:.2f} 0.0',
            '', '[ settles ]', f'  1 1 {t["doh"]} {t["dhh"]}',
            '', '[ virtual_sites3 ]', f'  4 1 2 3 1 {t["a_vs"]} {t["a_vs"]}',
            '', '[ exclusions ]', '  1 2 3 4', '  2 1 3 4', '  3 1 2 4', '  4 1 2 3',
            '', '[ system ]', 'hydrophobic cavity + C60 in TIP4P', '', '[ molecules ]',
            'LIG 1', f'CAV {n_cav}', f'WAL {n_wal}', f'SOL {n_sol}', '']
    return '\n'.join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', default='.')
    p.add_argument('--radius', type=float, default=1.0, help='pocket radius to wall-atom centres (nm)')
    p.add_argument('--lattice', type=float, default=0.20, help='HCP nearest-neighbour distance (nm)')
    p.add_argument('--box-xy', type=float, default=4.4)
    p.add_argument('--wall-thickness', type=float, default=1.8)
    p.add_argument('--water-height', type=float, default=4.0)
    p.add_argument('--vacuum', type=float, default=3.0, help='vapour gap above the water slab (nm)')
    p.add_argument('--shell', type=float, default=0.6, help='cavity atoms: wall atoms within radius+shell of centre')
    p.add_argument('--gmx', default='gmx')
    p.add_argument('--water-gro', default='tip4p.gro', help='solvent box for gmx solvate (GMXLIB lookup)')
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    wall, lx, ly, top_z = hcp_slab(a.lattice, a.box_xy, a.box_xy, a.wall_thickness)
    eps_wall = WALL_EPS_0125 * (a.lattice / 0.125) ** 3
    centre = np.array([lx / 2, ly / 2, top_z])                     # pocket centre = on the top surface plane
    r = np.linalg.norm(wall - centre, axis=1)
    wall = wall[r > a.radius]                                        # carve the hemisphere
    r = np.linalg.norm(wall - centre, axis=1)
    cav_mask = r < a.radius + a.shell
    cav, wal = wall[cav_mask], wall[~cav_mask]

    # ligand in contact with the pocket floor: centre 0.78 nm above the floor (cage radius + LJ contact)
    lig = c60_coordinates()
    cage_r = np.linalg.norm(lig, axis=1).mean()
    s_cl = 0.5 * (C60_SIGMA + WALL_SIGMA)
    z_bound = top_z - a.radius + cage_r + 2 ** (1 / 6) * s_cl
    lig_pos = lig + np.array([centre[0], centre[1], z_bound])

    # water: a separate TIP4P slab above the wall (gmx solvate into the wall would put waters in the lattice gaps);
    # the pocket around the ligand starts dry and fills during equilibration
    gap = 0.25
    box_z = top_z + a.water_height + a.vacuum                     # free liquid-vapour surface: no barostat needed
    wbox = os.path.join(a.out, '_water.gro')
    cmd = [a.gmx, 'solvate', '-cs', a.water_gro, '-box', f'{lx:.5f}', f'{ly:.5f}', f'{a.water_height - gap:.5f}',
           '-o', wbox]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        sys.exit(res.stderr)
    with open(wbox) as f:
        wl = f.readlines()[2:-1]
    os.remove(wbox)
    water = np.array([[float(ln[20:28]), float(ln[28:36]), float(ln[36:44])] for ln in wl]) + [0, 0, top_z + gap]
    names = [ln[10:15].strip() for ln in wl]
    n_sol = sum(1 for nm in names if nm == 'OW')
    assert len(water) == 4 * n_sol and names[:4] == ['OW', 'HW1', 'HW2', 'MW'], names[:4]

    atoms = [(1, 'C60', f'C{i + 1}', x) for i, x in enumerate(lig_pos)]
    atoms += [(2 + i, 'CAV', 'CV', x) for i, x in enumerate(cav)]
    atoms += [(2 + len(cav) + i, 'WAL', 'WL', x) for i, x in enumerate(wal)]
    r0 = 2 + len(cav) + len(wal)
    atoms += [(r0 + i // 4, 'SOL', names[i], x) for i, x in enumerate(water)]
    write_gro(os.path.join(a.out, 'conf.gro'), 'hydrophobic cavity + C60 in TIP4P (build.py)', atoms,
              (lx, ly, box_z))

    with open(os.path.join(a.out, 'topol.top'), 'w') as f:
        f.write(topology(len(cav), len(wal), n_sol, eps_wall))

    n_lig, n_cav, n_wal = 60, len(cav), len(wal)
    i0_sol = n_lig + n_cav + n_wal
    groups = {
        'System': range(0, i0_sol + 4 * n_sol),
        'LIG': range(0, n_lig),
        'CAV': range(n_lig, n_lig + n_cav),
        'WAL': range(n_lig + n_cav, i0_sol),
        'Wall': range(n_lig, i0_sol),
        'SOL': range(i0_sol, i0_sol + 4 * n_sol),
        'Mobile': list(range(0, n_lig)) + list(range(i0_sol, i0_sol + 4 * n_sol)),
    }
    # pull reference: pocket-floor atoms (symmetric about the axis), for the axial / height restraints
    floor = np.where(np.linalg.norm(cav - (centre - [0, 0, a.radius]), axis=1) < 0.45)[0]
    groups['CavRef'] = [n_lig + i for i in floor]
    with open(os.path.join(a.out, 'index.ndx'), 'w') as f:
        for g, idx in groups.items():
            idx = list(idx)
            f.write(f'[ {g} ]\n')
            for k in range(0, len(idx), 15):
                f.write(' '.join(str(i + 1) for i in idx[k:k + 15]) + '\n')

    ref_com = cav[floor].mean(0)
    geo = dict(box=[lx, ly], pocket_centre=centre.tolist(), pocket_radius=a.radius, top_surface_z=top_z,
               cavref_com=ref_com.tolist(), cavref_offset_xy=float(np.linalg.norm(ref_com[:2] - centre[:2])),
               n_lig=n_lig, n_cav=n_cav, n_wal=n_wal, n_sol=n_sol, first_water=i0_sol, atoms_per_water=4,
               lig_z_bound_initial=float(z_bound), cage_radius=float(cage_r), lattice=a.lattice,
               eps_wall=eps_wall, sigma_wall=WALL_SIGMA, ligand_sigma=C60_SIGMA, ligand_eps=C60_EPS)
    with open(os.path.join(a.out, 'geometry.json'), 'w') as f:
        json.dump(geo, f, indent=2)
    print(f'box {lx:.3f} x {ly:.3f} x {box_z:.3f} nm | LIG 60  CAV {n_cav}  WAL {n_wal}  SOL {n_sol} '
          f'| eps_wall {eps_wall:.5f} kJ/mol | CavRef {len(floor)} atoms, xy offset {geo["cavref_offset_xy"]:.4f} nm')


if __name__ == '__main__':
    main()

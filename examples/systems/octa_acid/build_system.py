"""Build a GROMACS system for an octa-acid host-guest pair from the published Rizzi et al. inputs (fetch_inputs.sh).

    python build_system.py <workdir> [--system OAH_G4] [--start bound|unbound] [--box dodecahedron|original]
                           [--clearance 1.6] [--gmx gmx]

Force field, charges and water model are taken unchanged from the published topology (GAFF + RESP, TIP3P, host
OAH with all 8 carboxylates deprotonated = -8, guest G4 -1 / G5 +1, Na+ counter-ions only).  Writes into <workdir>:
    conf.gro       start structure (atom order MOL | CLP | Na+ | WAT, as in the published files)
    topol.top      published topology + POSRES includes + updated [ molecules ]
    posre_MOL.itp, posre_CLP.itp   heavy-atom position restraints (1000 kJ/mol/nm^2), used only in the NVT stage
    index.ndx      Guest, Host, Host_Guest, Water_and_ions, Water_O, ...
    build.json     what was done

--box original     keeps the published 4.04 nm cubic box with 2100 waters (identical to Debnath & Parrinello).
--box dodecahedron (default) re-solvates host + guest in a rhombic dodecahedron with --clearance nm of water around
                   them, so an unbound guest (d_z up to ~2 nm) stays > 2.5 nm from every periodic image of the host.
--start unbound    uses u.gro (guest in solution) instead of b.gro (bound pose).
--keep-cavity-water  (bound start only) keep waters that gmx solvate puts into the host bowl.  By default they are
                   removed: solvate fills the empty deep cavity under the guest with one water, which turns the
                   published dry pose (B0) into the one-water state B1, and B0 <-> B1 do not interconvert on MD time
                   scales for OAH-G4 (Debnath & Parrinello).
"""
import argparse
import json
import os
import re
import shutil
import subprocess

import numpy as np

from make_index import write_index

HERE = os.path.dirname(os.path.abspath(__file__))
N_MOL, N_CLP = 28, 184                        # N_MOL is reset from the source structure (G4 28, G5 30)


def read_gro(path):
    L = open(path).read().splitlines()
    n = int(L[1])
    atoms = L[2:2 + n]
    xyz = np.array([[float(a[20:28]), float(a[28:36]), float(a[36:44])] for a in atoms])
    return L[0], atoms, xyz, np.array(L[2 + n].split(), float)


def write_gro(path, title, records, box):
    """records: list of (resnr, resname, atomname, xyz)."""
    with open(path, 'w') as fh:
        fh.write(title + '\n%d\n' % len(records))
        for i, (rn, res, nm, x) in enumerate(records):
            fh.write('%5d%-5s%5s%5d%8.3f%8.3f%8.3f\n' % (rn % 100000, res, nm, (i + 1) % 100000, *x))
        fh.write(' '.join('%10.5f' % b for b in box) + '\n')


def run(cmd, cwd, stdin=None, log=None):
    r = subprocess.run(cmd, cwd=cwd, input=stdin, text=True, capture_output=True)
    if log:
        open(os.path.join(cwd, log), 'w').write(r.stdout + r.stderr)
    if r.returncode:
        raise RuntimeError(f'{" ".join(cmd)} failed:\n{r.stderr[-3000:]}')
    return r


def whole_complex(xyz, box):
    """Host made whole around its central atom; guest atoms put at the minimum image of the host centre."""
    h = xyz[N_MOL:N_MOL + N_CLP].copy()
    c = h[np.argmin(((h - h.mean(0)) ** 2).sum(1))]
    h -= box * np.round((h - c) / box)
    hc = h.mean(0)
    g = xyz[:N_MOL].copy()
    g -= box * np.round((g - hc) / box)
    gc = g.mean(0)                                  # keep the guest whole (its own atoms around its centre)
    g -= box * np.round((g - gc) / box)
    return np.vstack([g, h])


def topology(src_top, out_top, n_na, n_wat):
    """Copy the published topology, add POSRES includes after the MOL and CLP blocks, rewrite [ molecules ]."""
    txt = open(src_top).read()
    blocks = re.split(r'(?=^\[ moleculetype \])', txt, flags=re.M)
    out = []
    for b in blocks:
        m = re.search(r'^\[ moleculetype \]\s*\n(?:;.*\n)*\s*(\S+)', b, flags=re.M)
        name = m.group(1) if m else None
        if name in ('MOL', 'CLP'):
            # cut off anything after this molecule's sections that belongs to the global part ([ system ] ...)
            k = b.find('[ system ]')
            head, tail = (b, '') if k < 0 else (b[:k], b[k:])
            head = head.rstrip('\n') + f'\n\n#ifdef POSRES\n#include "posre_{name}.itp"\n#endif\n\n'
            b = head + tail
        out.append(b)
    txt = ''.join(out)
    txt = re.sub(r'\[ molecules \].*\Z', '[ molecules ]\n; Compound       #mols\nMOL                  1\n'
                 f'CLP                  1\nNa+                  {n_na}\nWAT                  {n_wat}\n', txt, flags=re.S)
    open(out_top, 'w').write(txt)


def posre(src_top, workdir):
    """Heavy-atom position restraints for MOL and CLP (molecule-local numbering)."""
    sec, mol, heavy = None, None, {'MOL': [], 'CLP': []}
    for line in open(src_top):
        s = line.split(';')[0].strip()
        if not s or s.startswith('#'):
            continue
        m = re.match(r'\[\s*(\w+)\s*\]', s)
        if m:
            sec = m.group(1)
            continue
        if sec == 'moleculetype':
            mol = s.split()[0]
        elif sec == 'atoms' and mol in heavy:
            f = s.split()
            if len(f) >= 8 and float(f[7]) > 1.5:
                heavy[mol].append(int(f[0]))
    for mol, idx in heavy.items():
        with open(os.path.join(workdir, f'posre_{mol}.itp'), 'w') as fh:
            fh.write('[ position_restraints ]\n;  i funct       fcx        fcy        fcz\n')
            for i in idx:
                fh.write('%5d    1  1000  1000  1000\n' % i)
    return {k: len(v) for k, v in heavy.items()}


def drop_bowl_water(rec, template, box):
    """Remove water molecules whose O lies in the host bowl (template frame: rho < 0.45 nm, -0.25 < z - z(v1) < 0.62).
    Same region as n_bowl in oa_orderp.py.  rec: list of (resnr, resname, atomname, xyz); waters as O, H1, H2."""
    idx, txyz = [], []
    for line in open(template):
        if line.startswith(('ATOM', 'HETATM')):
            idx.append(int(line[6:11]) - 1)
            txyz.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    idx, txyz = np.array(idx), np.array(txyz) / 10.0
    xyz = np.array([r[3] for r in rec])
    P = xyz[idx]                                  # host is whole: made whole before editconf -c (no re-wrapping)
    Pc, Qc = P.mean(0), txyz.mean(0)
    U, _, Vt = np.linalg.svd((P - Pc).T @ (txyz - Qc))
    Rm = U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    keep, removed, i = [], 0, 0
    while i < len(rec):
        if rec[i][1] == 'WAT' and rec[i][2] == 'O':
            y = (xyz[i] - Pc) @ Rm + Qc
            rho, z = np.hypot(y[0] - 2.0136, y[1] - 2.0136), y[2] - 2.0
            if rho < 0.45 and -0.25 < z < 0.62:
                removed += 1
                i += 3
                continue
            keep += rec[i:i + 3]
            i += 3
            continue
        keep.append(rec[i])
        i += 1
    return keep, removed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('workdir')
    ap.add_argument('--system', default='OAH_G4')
    ap.add_argument('--start', choices=('bound', 'unbound'), default='bound')
    ap.add_argument('--box', choices=('dodecahedron', 'original'), default='dodecahedron')
    ap.add_argument('--clearance', type=float, default=1.6)
    ap.add_argument('--gmx', default='gmx')
    ap.add_argument('--keep-cavity-water', action='store_true')
    a = ap.parse_args()
    src = os.path.join(HERE, 'source', a.system)
    if not os.path.isdir(src):
        raise SystemExit(f'{src} missing: run ./fetch_inputs.sh {a.system} first')
    W = os.path.abspath(a.workdir)
    os.makedirs(W, exist_ok=True)
    start = os.path.join(src, 'b.gro' if a.start == 'bound' else 'u.gro')
    title, atoms, xyz, box = read_gro(start)
    res = [x[5:10].strip() for x in atoms]
    global N_MOL
    N_MOL = res.index('CLP')
    src_top = open(os.path.join(src, 'topol.top')).read()
    n_na_src = int(re.search(r'^Na\+\s+(\d+)\s*$', src_top.split('[ molecules ]')[-1], re.M).group(1))
    assert res[:N_MOL] == ['MOL'] * N_MOL and res[N_MOL:N_MOL + N_CLP] == ['CLP'] * N_CLP, 'unexpected atom order'
    n_heavy = posre(os.path.join(src, 'topol.top'), W)
    shutil.copy(os.path.join(src, 'conf_template.pdb'), W)
    if os.path.exists(os.path.join(src, 'deeplda.npz')):          # published Deep-LDA CVs (extract_deeplda.py)
        shutil.copy(os.path.join(src, 'deeplda.npz'), W)
    info = dict(system=a.system, start=a.start, box=a.box, source=src, posre_heavy_atoms=n_heavy)

    if a.box == 'original':
        shutil.copy(start, os.path.join(W, 'conf.gro'))
        n_na = res.count('Na+')
        n_wat = res.count('WAT') // 3
    else:
        cx = whole_complex(xyz, box)
        rec = [(1, 'MOL', atoms[i][10:15].strip(), cx[i]) for i in range(N_MOL)]
        rec += [(2, 'CLP', atoms[N_MOL + i][10:15].strip(), cx[N_MOL + i]) for i in range(N_CLP)]
        write_gro(os.path.join(W, 'complex.gro'), f'{a.system} complex', rec, box)
        run([a.gmx, 'editconf', '-f', 'complex.gro', '-o', 'boxed.gro', '-bt', 'dodecahedron', '-d',
             str(a.clearance), '-c'], W, log='editconf.log')
        run([a.gmx, 'solvate', '-cp', 'boxed.gro', '-cs', 'spc216.gro', '-o', 'solv.gro'], W, log='solvate.log')
        t2, at2, x2, box2 = read_gro(os.path.join(W, 'solv.gro'))
        ren = {'OW': 'O', 'HW1': 'H1', 'HW2': 'H2'}
        rec = []
        for i, line in enumerate(at2):
            rn, rs, nm = int(line[0:5]), line[5:10].strip(), line[10:15].strip()
            if rs == 'SOL':
                rs, nm = 'WAT', ren[nm]
            rec.append((rn, rs, nm, x2[i]))
        removed = 0
        if a.start == 'bound' and not a.keep_cavity_water:
            rec, removed = drop_bowl_water(rec, os.path.join(src, 'conf_template.pdb'), box2)
        info['cavity_waters_removed'] = removed
        n_wat0 = sum(r[1] == 'WAT' for r in rec) // 3
        write_gro(os.path.join(W, 'solv_wat.gro'), 'solvated', rec, box2)
        # counter-ions: genion replaces waters; Na+ are then moved in front of the water (published atom order)
        n_na = n_na_src                               # neutralising Na+ of the published topology (G4 9, G5 7)
        topology(os.path.join(src, 'topol.top'), os.path.join(W, 'topol_ions.top'), 0, n_wat0)
        open(os.path.join(W, 'ions.mdp'), 'w').write('integrator=steep\nnsteps=0\ncutoff-scheme=Verlet\n'
                                                     'coulombtype=PME\nrcoulomb=1.0\nrvdw=1.0\n')
        run([a.gmx, 'grompp', '-f', 'ions.mdp', '-c', 'solv_wat.gro', '-p', 'topol_ions.top', '-o', 'ions.tpr',
             '-maxwarn', '2'], W, log='grompp_ions.log')
        run([a.gmx, 'genion', '-s', 'ions.tpr', '-o', 'ions.gro', '-pname', 'Na+', '-np', str(n_na), '-seed', '7'],
            W, stdin='Water\n', log='genion.log')
        t3, at3, x3, box3 = read_gro(os.path.join(W, 'ions.gro'))
        recs = [(int(l[0:5]), l[5:10].strip(), l[10:15].strip(), x3[i]) for i, l in enumerate(at3)]
        order = ([r for r in recs if r[1] in ('MOL', 'CLP')] + [r for r in recs if r[1] == 'Na+']
                 + [r for r in recs if r[1] == 'WAT'])
        renum, last, k = [], None, 0
        for r in order:                               # residue numbers: MOL 1, CLP 2, then one per ion / water
            key = (r[0], r[1])
            if key != last:
                k += 1
                last = key
            renum.append((k, r[1], 'Na+' if r[1] == 'Na+' else r[2], r[3]))   # genion writes 'Na'
        write_gro(os.path.join(W, 'conf.gro'), f'{a.system} {a.start}, rhombic dodecahedron', renum, box3)
        n_wat = sum(r[1] == 'WAT' for r in order) // 3
        info.update(clearance_nm=a.clearance, box_vectors_nm=box3.tolist()[:3])
    topology(os.path.join(src, 'topol.top'), os.path.join(W, 'topol.top'), n_na, n_wat)
    write_index(os.path.join(W, 'conf.gro'), os.path.join(W, 'index.ndx'))
    n_atoms = int(open(os.path.join(W, 'conf.gro')).read().splitlines()[1])
    info.update(n_na=n_na, n_water=n_wat, n_atoms=n_atoms)
    json.dump(info, open(os.path.join(W, 'build.json'), 'w'), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == '__main__':
    main()

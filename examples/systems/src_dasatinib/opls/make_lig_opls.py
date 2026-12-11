"""GROMACS topology of dasatinib with the OPLS parameters of Mondal et al. JCTC 2014 / Tiwary et al. Sci. Adv. 2017.

    python make_lig_opls.py [--si dasatinib_opls_SI.txt] [--mol2 ../build_opls/LIG.mol2] [--out LIG_OPLS]

The SI (dasatinib_opls_SI.txt, transcribed from ct500584n_si_001.pdf) gives LJ types, charges, bonds, angles,
Ryckaert-Bellemans dihedrals and impropers under its own atom names (C1, HN, HO1, ...). This script maps them by
graph isomorphism (element-labelled bond graph) onto the crystal-named molecule written by
prep_system.py (LIG.mol2: 3G5D ligand names N, N1, ..., crystal pose of the chosen chain + hydrogens), so that
make_index.py and src_orderp.py work unchanged. (The SI heavy-atom names turn out to be the 3G5D names.)
Out: <out>/LIG_OPLS.itp ([ atomtypes ] + [ moleculetype ] LIG), <out>/posre_LIG.itp (heavy atoms, 1000 kJ/mol/nm^2),
<out>/LIG.gro (mol2 pose, nm), <out>/name_map.txt.

Checks (fatal): net charge 0, every bond of the graph has SI parameters and vice versa, every angle and every
proper dihedral (i-j-k-l along bonds) of the graph is in the SI, each SI improper sits on a bonded centre.
Units: the SI tables are already in GROMACS convention (V = kb/2 (b-b0)^2, e.g. C-H 284512 kJ/mol/nm^2 = 2 x 340
kcal/mol/A^2; impropers = periodic type 4 as in oplsaa.ff). 1-4 pairs are generated from the graph (shortest
path 3), scaled with fudgeLJ = fudgeQQ = 0.5 of oplsaa.ff.
"""
import argparse
import os

import networkx as nx
from networkx.algorithms import isomorphism

HERE = os.path.dirname(os.path.abspath(__file__))
MASS = {'C': 12.011, 'N': 14.0067, 'O': 15.9994, 'S': 32.06, 'Cl': 35.453, 'H': 1.008}
ZNUM = {'C': 6, 'N': 7, 'O': 8, 'S': 16, 'Cl': 17, 'H': 1}
PREFIX = 'dasa_'          # atom-type prefix: no clash with the opls_XXX types of oplsaa.ff


def elem(name):
    return 'Cl' if name.upper().startswith('CL') else name[0].upper()


def isnum(s):
    try:
        float(s)
        return True
    except ValueError:
        return False


def read_si(fn):
    sec, toks = None, {}
    for line in open(fn):
        if line.startswith('#'):
            continue
        s = line.strip()
        if s.startswith('['):
            sec = s.strip('[] ').split()[0].lower()       # lj / atoms / bonds / angles / proper / improper
            toks[sec] = []
            continue
        p = s.split()
        if sec is None or not p or not (isnum(p[-1]) or isnum(p[0])):
            continue                                         # column headers
        if sec == 'lj' and not isnum(p[1]):
            continue
        toks[sec].extend(p)
    lj = {t: (float(s), float(e)) for t, s, e in chunks(toks['lj'], 3)}
    atoms = [(n, t, float(q)) for n, t, q, _ in chunks(toks['atoms'], 4)]
    bonds = [(a, b, float(r), float(k)) for a, b, r, k in chunks(toks['bonds'], 4)]
    angles = [(a, b, c, float(t), float(k)) for a, b, c, t, k in chunks(toks['angles'], 5)]
    props = [(*x[:4], [float(v) for v in x[4:]]) for x in chunks(toks['proper'], 10)]
    imps = [(*x[:4], float(x[4]), float(x[5]), int(x[6])) for x in chunks(toks['improper'], 7)]
    return lj, atoms, bonds, angles, props, imps


def chunks(seq, n):
    assert len(seq) % n == 0, (len(seq), n, seq[:12])
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def read_mol2(fn):
    names, xyz, bonds, sec = [], [], [], None
    for line in open(fn):
        if line.startswith('@<TRIPOS>'):
            sec = line.strip()[9:]
            continue
        p = line.split()
        if sec == 'ATOM' and len(p) >= 6:
            names.append(p[1])
            xyz.append([float(v) / 10.0 for v in p[2:5]])          # A -> nm
        elif sec == 'BOND' and len(p) >= 4:
            bonds.append((int(p[1]) - 1, int(p[2]) - 1))
    return names, bonds, xyz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--si', default=os.path.join(HERE, 'dasatinib_opls_SI.txt'))
    ap.add_argument('--mol2', default=os.path.join(HERE, '..', 'build_opls', 'LIG.mol2'))
    ap.add_argument('--out', default=os.path.join(HERE, 'LIG_OPLS'))
    a = ap.parse_args()
    lj, atoms, sbonds, sangles, sprops, simps = read_si(a.si)
    names, abonds, xyz = read_mol2(a.mol2)
    assert len(atoms) == len(names) == 59, (len(atoms), len(names))

    # SI graph -> crystal graph
    Gs, Ga = nx.Graph(), nx.Graph()
    for n, t, q in atoms:
        Gs.add_node(n, el=elem(n))
    for x in sbonds:
        assert x[0] in Gs and x[1] in Gs, x
        Gs.add_edge(x[0], x[1])
    for i, n in enumerate(names):
        Ga.add_node(i, el=elem(n))
    Ga.add_edges_from(abonds)
    assert Gs.number_of_edges() == len(sbonds) == Ga.number_of_edges(), (len(sbonds), Ga.number_of_edges())
    gm = isomorphism.GraphMatcher(Gs, Ga, node_match=lambda u, v: u['el'] == v['el'])
    assert gm.is_isomorphic(), 'SI and crystal ligand graphs differ'
    m = gm.mapping                                     # SI name -> crystal index
    typ = {n: t for n, t, q in atoms}
    chg = {n: q for n, t, q in atoms}
    # an automorphism may swap equivalent atoms (methyl H, piperazine sides); harmless only if they carry the same
    # type and charge: check over all mappings
    for mm in gm.isomorphisms_iter():
        for s, i in mm.items():
            s0 = next(k for k, v in m.items() if v == i)
            assert (typ[s], chg[s]) == (typ[s0], chg[s0]), (s, s0)
    inv = {i: s for s, i in m.items()}
    qtot = sum(chg.values())
    assert abs(qtot) < 1e-3, qtot

    # completeness
    def key(*x):
        return x if x[0] <= x[-1] else x[::-1]
    angs_g = {key(i, j, k) for j in Gs for i in Gs[j] for k in Gs[j] if i < k}
    angs_s = {key(x[0], x[1], x[2]): x for x in sangles}
    assert set(angs_s) == angs_g, (angs_g ^ set(angs_s))
    dih_g = {key(i, j, k, l) for j, k in Gs.edges for i in Gs[j] if i != k for l in Gs[k] if l not in (j, i)}
    dih_s = {key(*x[:4]): x for x in sprops}
    assert len(dih_s) == len(sprops), 'duplicate dihedral'
    assert set(dih_s) == dih_g, (sorted(dih_g - set(dih_s)), sorted(set(dih_s) - dih_g))
    for x in simps:
        # Schroedinger order: the central atom is the third; it must be bonded to the other three
        c = x[2]
        assert all(Gs.has_edge(c, o) for o in (x[0], x[1], x[3])), x
    sp = dict(nx.all_pairs_shortest_path_length(Gs, cutoff=3))
    pairs = sorted({tuple(sorted((m[u], m[v]))) for u in Gs for v, dd in sp[u].items() if dd == 3})

    os.makedirs(a.out, exist_ok=True)
    ix = lambda s: m[s] + 1
    out = [f'; dasatinib (neutral), OPLS parameters of Mondal et al. JCTC 10, 5696 (2014) SI = Tiwary et al. 2017',
           f'; made by opls/make_lig_opls.py from dasatinib_opls_SI.txt; atom names/order = 3G5D crystal (acpype build)',
           f'; net charge {qtot:+.4f}; atom types prefixed {PREFIX}; include right after oplsaa.ff/forcefield.itp', '',
           '[ atomtypes ]', '; name  bond_type  at.num  mass  charge  ptype  sigma(nm)  epsilon(kJ/mol)']
    used = sorted(set(typ.values()))
    for t in used:
        e = elem(t) if t != 'Cl2' else 'Cl'
        out.append(f'{PREFIX + t:10s} {PREFIX + t:10s} {ZNUM[e]:3d} {MASS[e]:9.4f}  0.000  A  {lj[t][0]:.6e}  {lj[t][1]:.6f}')
    out += ['', '[ moleculetype ]', '; name  nrexcl', 'LIG     3', '', '[ atoms ]',
            ';  nr  type          resnr  res  atom  cgnr  charge     mass     ; SI name']
    for i, n in enumerate(names):
        s = inv[i]
        out.append(f'{i + 1:5d}  {PREFIX + typ[s]:12s}  1  LIG  {n:5s} {i + 1:5d}  {chg[s]:9.5f}  {MASS[elem(n)]:8.4f}  ; {s}')
    out += ['', '[ bonds ]', ';  ai    aj  funct   b0(nm)   kb(kJ/mol/nm2)']
    for x in sbonds:
        out.append(f'{ix(x[0]):5d} {ix(x[1]):5d}  1  {x[2]:.6f}  {x[3]:.3f}   ; {x[0]}-{x[1]}')
    out += ['', '[ pairs ]', ';  ai    aj  funct']
    out += [f'{i + 1:5d} {j + 1:5d}  1' for i, j in pairs]
    out += ['', '[ angles ]', ';  ai    aj    ak  funct  theta0  k(kJ/mol/rad2)']
    for x in sangles:
        out.append(f'{ix(x[0]):5d} {ix(x[1]):5d} {ix(x[2]):5d}  1  {x[3]:.3f}  {x[4]:.4f}   ; {"-".join(x[:3])}')
    out += ['', '[ dihedrals ]', '; Ryckaert-Bellemans (funct 3), C0..C5 in kJ/mol']
    for x in sprops:
        c = '  '.join(f'{v:10.5f}' for v in x[4])
        out.append(f'{ix(x[0]):5d} {ix(x[1]):5d} {ix(x[2]):5d} {ix(x[3]):5d}  3  {c}   ; {"-".join(x[:4])}')
    out += ['', '[ dihedrals ]', '; impropers: periodic (funct 4), phi_s  k(kJ/mol)  n   (centre = third atom)']
    for x in simps:
        out.append(f'{ix(x[0]):5d} {ix(x[1]):5d} {ix(x[2]):5d} {ix(x[3]):5d}  4  {x[4]:.1f}  {x[5]:.4f}  {x[6]}'
                   f'   ; {"-".join(x[:4])}')
    open(os.path.join(a.out, 'LIG_OPLS.itp'), 'w').write('\n'.join(out) + '\n')
    with open(os.path.join(a.out, 'posre_LIG.itp'), 'w') as fh:
        fh.write('; ligand heavy atoms (make_lig_opls.py)\n[ position_restraints ]\n; atom  type  fx  fy  fz\n')
        fh.writelines(f'{i + 1:6d}  1  1000  1000  1000\n' for i, n in enumerate(names) if elem(n) != 'H')
    with open(os.path.join(a.out, 'LIG.gro'), 'w') as fh:
        fh.write(f'dasatinib, 3G5D pose ({os.path.basename(a.mol2)})\n{len(names)}\n')
        for i, (n, (x, y, z)) in enumerate(zip(names, xyz)):
            fh.write(f'{1:5d}{"LIG":5s}{n:>5s}{i + 1:5d}{x:8.3f}{y:8.3f}{z:8.3f}\n')
        fh.write('   0.00000   0.00000   0.00000\n')
    with open(os.path.join(a.out, 'name_map.txt'), 'w') as fh:
        fh.write('# crystal name (index) <- SI name, SI type, charge\n')
        for i, n in enumerate(names):
            fh.write(f'{n:5s} {i + 1:3d}  {inv[i]:5s} {typ[inv[i]]:4s} {chg[inv[i]]:8.4f}\n')
    print(f'{len(names)} atoms, q = {qtot:+.4f}, {len(sbonds)} bonds, {len(pairs)} pairs, {len(sangles)} angles, '
          f'{len(sprops)} RB dihedrals, {len(simps)} impropers; hinge atoms: N <- {inv[names.index("N")]}, '
          f'N1 <- {inv[names.index("N1")]}')


if __name__ == '__main__':
    main()

"""Structure + ligand preparation for c-Src kinase domain / dasatinib (PDB 3G5D).  Run in the 'mdprep' conda env:

    ~/anaconda3/envs/mdprep/bin/python prep_system.py [--chain B] [--lig-charge 0] [--out build]

Produces in --out:
    protein.pdb      chain B, chicken c-Src 258-533, missing loops built (pdbfixer), C345S reverted to wild type,
                     no hydrogens (pdb2gmx adds them).
    xtal_water.pdb   crystal waters of the same chain that do not clash with built residues (kept: buried pocket
                     waters are slow to fill from bulk, and the mechanism is a water switch).
    LIG.acpype/      GAFF2 / AM1-BCC topology of dasatinib (acpype), crystal pose + hydrogens.
    prep_report.json what was done (gaps, mutation, clashes, ligand charge), read by build.sh / the README.

Choices (see README.md for the reasoning):
  * Chain B: misses 3 (299-301) instead of 5 (298-302) residues in the beta3-alphaC loop; otherwise as chain A.
  * Numbering = chicken c-Src (3G5D numbering): K295, E310 (alphaC), T338 (gatekeeper), E339/M341 (hinge),
    D404-F405-G406 (DFG).  Tiwary et al. 2017 use a shifted numbering (their Thr74/Glu75/Met77/Glu46/Asp140 =
    T338/E339/M341/E310/D404 here, offset 264).
  * Dasatinib charge: neutral by default.  The piperazine N4 (hydroxyethyl N) has pKa ~6.8, so at pH 7.4 about
    20 % is protonated, and it points into solvent.  --lig-charge 1 builds the protonated form instead.
"""
import argparse
import json
import os
import shutil
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SMILES = {0: 'Cc1nc(Nc2ncc(s2)C(=O)Nc2c(C)cccc2Cl)cc(n1)N1CCN(CCO)CC1',
          1: 'Cc1nc(Nc2ncc(s2)C(=O)Nc2c(C)cccc2Cl)cc(n1)N1CC[NH+](CCO)CC1'}
FIRST, LAST = 258, 533            # kinase domain kept (3G5D construct is 251-533; 251-257 are disordered)


def fetch(pdb_id, dest):
    if not os.path.exists(dest):
        import urllib.request
        urllib.request.urlretrieve(f'https://files.rcsb.org/download/{pdb_id}.pdb', dest)
    return dest


def prep_protein(pdb, chain, out, revert_c345=True):
    from pdbfixer import PDBFixer
    from openmm.app import PDBFile

    fx = PDBFixer(filename=pdb)
    fx.removeChains([c.index for c in fx.topology.chains() if c.id != chain])
    fx.removeHeterogens(keepWater=True)
    waters = [r for r in fx.topology.residues() if r.name == 'HOH']
    fx.findMissingResidues()
    # drop terminal gaps (expression tag + disordered N-terminus); keep internal loops
    ch = list(fx.topology.chains())
    prot_res = {c.index: [r for r in c.residues() if r.name != 'HOH'] for c in ch}
    for key in list(fx.missingResidues):
        ci, ri = key
        if ri == 0 or ri >= len(prot_res[ci]):
            del fx.missingResidues[key]
    gaps = {f'after {list(ch[k[0]].residues())[k[1] - 1].id}': v for k, v in fx.missingResidues.items()}
    fx.findNonstandardResidues()
    fx.replaceNonstandardResidues()
    fx.findMissingAtoms()
    fx.addMissingAtoms(seed=1)                 # builds the internal loops (+ missing side chains)
    # revert the engineered C345S afterwards (mutating first breaks the SEQRES alignment of the loop search)
    if revert_c345:
        fx.applyMutations(['CYS-345-SER'], chain)
    fx.missingResidues = {}
    fx.findMissingAtoms()
    fx.addMissingAtoms(seed=1)
    top, pos = fx.topology, np.array(fx.positions.value_in_unit(fx.positions.unit)) * 10.0   # nm -> A
    # residues outside the kept range (should be none), waters vs protein
    res_keep, wat = [], []
    for r in top.residues():
        if r.name == 'HOH':
            wat.append(r)
        elif FIRST <= int(r.id) <= LAST:
            res_keep.append(r)
    with open(os.path.join(out, '_fixed_all.pdb'), 'w') as fh:
        PDBFile.writeFile(top, fx.positions, fh, keepIds=True)
    return gaps, top, pos, res_keep, wat


def write_pdb(path, top, pos, residues, chain='B', resname_map=None):
    n = 0
    with open(path, 'w') as fh:
        for r in residues:
            rn = (resname_map or {}).get(r.name, r.name)
            for a in r.atoms():
                if a.element is not None and a.element.symbol == 'H':
                    continue
                n += 1
                x, y, z = pos[a.index]
                name = a.name if len(a.name) == 4 else ' ' + a.name
                fh.write('ATOM  %5d %-4s %3s %s%4d    %8.3f%8.3f%8.3f  1.00  0.00          %2s\n'
                         % (n % 100000, name, rn, chain, int(r.id) % 10000, x, y, z, a.element.symbol))
        fh.write('TER\nEND\n')


def ligand_from_pdb(pdb, chain, charge, out):
    from rdkit import Chem
    from rdkit.Chem import AllChem

    lines = [l for l in open(pdb) if l.startswith('HETATM') and l[17:20] == '1N1' and l[21] == chain]
    block = ''.join(lines) + 'END\n'
    raw = Chem.MolFromPDBBlock(block, removeHs=False, sanitize=False, proximityBonding=True)
    tmpl = Chem.MolFromSmiles(SMILES[charge])
    mol = AllChem.AssignBondOrdersFromTemplate(tmpl, Chem.RemoveHs(raw, sanitize=False))
    if charge:
        # put the proton on the hydroxyethyl piperazine N (template carries it)
        pass
    Chem.SanitizeMol(mol)
    molh = Chem.AddHs(mol, addCoords=True)
    names, counts = [], {}
    for a in molh.GetAtoms():
        if a.GetAtomicNum() == 1:
            heavy = a.GetNeighbors()[0]
            base = 'H' + heavy.GetPDBResidueInfo().GetName().strip()[1:] if heavy.GetPDBResidueInfo() else 'H'
            k = counts.get(base, 0)
            counts[base] = k + 1
            nm = (base + 'ABCDEFG'[k])[:4] if k or True else base
            names.append(nm[:4])
        else:
            names.append(a.GetPDBResidueInfo().GetName().strip())
    if len(set(names)) != len(names):                     # fall back to element + index
        names = [a.GetSymbol() + str(i + 1) for i, a in enumerate(molh.GetAtoms())]
    sdf = os.path.join(out, 'LIG.sdf')
    Chem.MolToMolFile(molh, sdf)
    mol2 = os.path.join(out, 'LIG.mol2')
    subprocess.run(['obabel', sdf, '-O', mol2], check=True, capture_output=True)
    # rename atoms + residue in the mol2 (obabel keeps the atom order)
    txt, section, newl, i = open(mol2).read().splitlines(), None, [], 0
    for l in txt:
        if l.startswith('@<TRIPOS>'):
            section = l
        elif section == '@<TRIPOS>ATOM' and l.strip():
            f = l.split()
            f[1], f[7] = names[i], 'LIG'
            l = '%7s %-6s %10s %10s %10s %-6s %3s %-5s %10s' % tuple(f[:9])
            i += 1
        newl.append(l)
    open(mol2, 'w').write('\n'.join(newl) + '\n')
    heavy = np.array([molh.GetConformer().GetAtomPosition(a.GetIdx()) for a in molh.GetAtoms()
                      if a.GetAtomicNum() > 1])
    return mol2, names, heavy, Chem.MolToSmiles(Chem.RemoveHs(molh))


def run_acpype(mol2, charge, out):
    d = os.path.join(out, 'LIG.acpype')
    if os.path.isdir(d):
        shutil.rmtree(d)
    env = dict(os.environ)
    env['PATH'] = os.path.dirname(shutil.which('antechamber') or '') + os.pathsep + env['PATH']
    subprocess.run(['acpype', '-i', os.path.basename(mol2), '-b', 'LIG', '-c', 'bcc', '-a', 'gaff2',
                    '-n', str(charge), '-o', 'gmx'], cwd=out, check=True, env=env)
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pdb', default=os.path.join(HERE, '3G5D.pdb'))
    ap.add_argument('--chain', default='B')
    ap.add_argument('--lig-charge', type=int, default=0, choices=(0, 1))
    ap.add_argument('--out', default=os.path.join(HERE, 'build'))
    ap.add_argument('--skip-acpype', action='store_true', help='no GAFF2 ligand (e.g. the OPLS build, opls/)')
    ap.add_argument('--keep-c345', action='store_true', help='keep the engineered Cys345 (as Tiwary et al.)')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fetch('3G5D', a.pdb)

    gaps, top, pos, res_keep, wat = prep_protein(a.pdb, a.chain, a.out, revert_c345=not a.keep_c345)
    built = {at.index for r in res_keep for at in r.atoms()} - set()
    write_pdb(os.path.join(a.out, 'protein.pdb'), top, pos, res_keep, chain=a.chain)

    mol2, names, lig_heavy, smi = ligand_from_pdb(a.pdb, a.chain, a.lig_charge, a.out)

    # newly built residues (the loops) and their contacts with the ligand / crystal waters
    xtal = {(l[21], int(l[22:26])) for l in open(a.pdb) if l.startswith('ATOM') and l[13:15] == 'CA'}
    new_res = [r for r in res_keep if (a.chain, int(r.id)) not in xtal]
    new_idx = np.array([at.index for r in new_res for at in r.atoms()
                        if at.element is not None and at.element.symbol != 'H'], int)
    prot_idx = np.array([at.index for r in res_keep for at in r.atoms()
                         if at.element is not None and at.element.symbol != 'H'], int)
    from scipy.spatial.distance import cdist
    d_new_lig = cdist(pos[new_idx], lig_heavy).min() if len(new_idx) else np.inf
    keep_w = []
    for w in wat:
        o = [at.index for at in w.atoms() if at.element.symbol == 'O'][0]
        dmin_p = cdist(pos[[o]], pos[prot_idx]).min()
        dmin_l = cdist(pos[[o]], lig_heavy).min()
        if dmin_p > 2.4 and dmin_l > 2.4:
            keep_w.append(w)
    write_pdb(os.path.join(a.out, 'xtal_water.pdb'), top, pos, keep_w, chain='W', resname_map={'HOH': 'SOL'})

    if not a.skip_acpype:
        run_acpype(mol2, a.lig_charge, a.out)
    rep = dict(pdb='3G5D', chain=a.chain, kept=[FIRST, LAST], gaps_built={k: v for k, v in gaps.items()},
               built_residues=[f'{r.name}{r.id}' for r in new_res], mutation_reverted=None if a.keep_c345 else 'C345S',
               min_dist_built_to_ligand_A=round(float(d_new_lig), 2), n_xtal_water=len(keep_w),
               n_xtal_water_dropped=len(wat) - len(keep_w), ligand_charge=a.lig_charge, ligand_smiles=smi,
               ligand_atom_names=names,
               forcefield='ligand: see opls/' if a.skip_acpype else 'amber99sb-ildn + GAFF2/AM1-BCC + TIP3P')
    json.dump(rep, open(os.path.join(a.out, 'prep_report.json'), 'w'), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != 'ligand_atom_names'}, indent=1))


if __name__ == '__main__':
    main()

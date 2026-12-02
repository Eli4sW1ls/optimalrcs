"""index.ndx for c-Src/dasatinib from a .gro (residue names / ids / atom names; no topology needed).

Groups: System, Protein, LIG, Protein_LIG, Water_and_ions (thermostat groups) and the pull groups of the paper's
d (Tiwary et al. 2017): Hinge_NO = M341 N + O, LIG_NN1 = ligand N + N1 (the two hinge H-bond partners).
Usage: python make_index.py conf.gro [index.ndx]
"""
import sys


def main(gro, out='index.ndx'):
    L = open(gro).read().splitlines()
    n = int(L[1])
    at = L[2:2 + n]
    res = [s[5:10].strip() for s in at]
    rid = [int(s[:5]) for s in at]
    name = [s[10:15].strip() for s in at]
    ions = ('SOL', 'NA', 'CL', 'HOH', 'K')
    prot = [i + 1 for i, r in enumerate(res) if r not in ('LIG',) + ions]
    lig = [i + 1 for i, r in enumerate(res) if r == 'LIG']
    wat = [i + 1 for i, r in enumerate(res) if r in ions]
    hinge = [i + 1 for i in range(n) if rid[i] == 341 and res[i] == 'MET' and name[i] in ('N', 'O')]
    lignn1 = [i + 1 for i in range(n) if res[i] == 'LIG' and name[i] in ('N', 'N1')]
    assert len(hinge) == 2 and len(lignn1) == 2, (hinge, lignn1)
    groups = {'System': list(range(1, n + 1)), 'Protein': prot, 'LIG': lig, 'Protein_LIG': sorted(prot + lig),
              'Water_and_ions': wat, 'Hinge_NO': hinge, 'LIG_NN1': lignn1}
    with open(out, 'w') as fh:
        for g, ids in groups.items():
            fh.write('[ %s ]\n' % g)
            for k in range(0, len(ids), 15):
                fh.write(' '.join(str(i) for i in ids[k:k + 15]) + '\n')
    print('atoms', n, {g: len(v) for g, v in groups.items()})


if __name__ == '__main__':
    main(*sys.argv[1:])

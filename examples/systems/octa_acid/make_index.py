"""Index groups for the octa-acid systems.   python make_index.py conf.gro index.ndx

Guest (MOL), Host (CLP), Host_Guest, Ions (Na+), Water (WAT), Water_and_ions, Water_O (water oxygens), System.
"""
import sys


def write_index(gro, ndx):
    L = open(gro).read().splitlines()
    n = int(L[1])
    groups = {k: [] for k in ('System', 'Guest', 'Host', 'Host_Guest', 'Ions', 'Water', 'Water_and_ions', 'Water_O')}
    for i, a in enumerate(L[2:2 + n], start=1):
        res, name = a[5:10].strip(), a[10:15].strip()
        groups['System'].append(i)
        if res == 'MOL':
            groups['Guest'].append(i)
            groups['Host_Guest'].append(i)
        elif res == 'CLP':
            groups['Host'].append(i)
            groups['Host_Guest'].append(i)
        elif res == 'Na+':
            groups['Ions'].append(i)
            groups['Water_and_ions'].append(i)
        elif res == 'WAT':
            groups['Water'].append(i)
            groups['Water_and_ions'].append(i)
            if name == 'O':
                groups['Water_O'].append(i)
    with open(ndx, 'w') as fh:
        for k, v in groups.items():
            fh.write(f'[ {k} ]\n')
            for j in range(0, len(v), 15):
                fh.write(' '.join('%6d' % x for x in v[j:j + 15]) + '\n')
    return {k: len(v) for k, v in groups.items()}


if __name__ == '__main__':
    print(write_index(sys.argv[1], sys.argv[2]))

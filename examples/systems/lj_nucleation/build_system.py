"""Build the 2916-atom Lennard-Jones (argon) system of Deng, Kang, Xu, Li & Parrinello, "The role of fluctuations
in the nucleation process" (PNAS 2026, doi:10.1073/pnas.2526954123; arXiv:2503.20649, SI S3.4) for GROMACS.

Force field (SI S3.4): LJ with argon parameters eps = 119.8 K (= 0.99607 kJ/mol), sigma = 0.3405 nm (Rowley et al.),
mass 39.948 u, cutoff 0.9 nm (2.64 sigma), long-range (tail) corrections to energy and pressure, potential NOT
shifted (LAMMPS lj/cut + pair_modify tail yes  ->  GROMACS vdw-modifier = None + DispCorr = EnerPres).

Lattices (all 4 x 9^3 = 2916 atoms):
  liquid  fcc 9x9x9 at the liquid density (19.0 nm^-3), melted by run_equil.sh  -> the supercooled liquid (state A)
  fcc     fcc 9x9x9 at 25.0 nm^-3                                                -> reference crystal (state B, rho_s)
  hcp     hcp 9x9x9 (orthorhombic 4-atom cell, ideal c/a) at 25.0 nm^-3          -> reference for the q4/w4 CVs

Usage:  python build_system.py <workdir> [--lattice liquid|fcc|hcp]
Writes <workdir>/conf.gro, topol.top, lattice.txt.
"""
import argparse
import os

import numpy as np

N_CELL = 9
SIGMA, EPS_K, MASS = 0.3405, 119.8, 39.948          # nm, K, u
KB = 0.0083144626                                    # kJ/mol/K
EPS = EPS_K * KB                                     # 0.99607 kJ/mol
RHO = {'liquid': 19.0, 'fcc': 25.0, 'hcp': 25.0}     # nm^-3 (start values; NPT relaxes them)

TOPOL = f"""; Lennard-Jones argon (Deng et al., PNAS 2026, SI S3.4): eps = {EPS_K} K = {EPS:.5f} kJ/mol, sigma = {SIGMA} nm
[ defaults ]
; nbfunc  comb-rule  gen-pairs  fudgeLJ  fudgeQQ
  1        2          no         1.0      1.0

[ atomtypes ]
; name  at.num  mass     charge  ptype  sigma    epsilon
  AR    18      {MASS}   0.0     A      {SIGMA}   {EPS:.5f}

[ moleculetype ]
; name  nrexcl
  AR    1

[ atoms ]
; nr  type  resnr  res  atom  cgnr  charge  mass
  1   AR    1      AR   AR    1     0.0     {MASS}

[ system ]
LJ argon, {4 * N_CELL ** 3} atoms ({{lattice}})

[ molecules ]
AR  {4 * N_CELL ** 3}
"""


def fcc(n, rho):
    a = (4.0 / rho) ** (1 / 3)
    basis = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    cells = np.array(np.meshgrid(*[np.arange(n)] * 3, indexing='ij')).reshape(3, -1).T
    x = (cells[:, None, :] + basis[None] + 0.25).reshape(-1, 3) * a
    return x, np.full(3, n * a)


def hcp(n, rho):
    # orthorhombic cell a x sqrt(3) a x c with 4 atoms, c = sqrt(8/3) a; volume per atom = a^3 / sqrt(2)
    a = (np.sqrt(2.0) / rho) ** (1 / 3)
    cell = np.array([a, np.sqrt(3) * a, np.sqrt(8 / 3) * a])
    basis = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 5 / 6, 0.5], [0, 1 / 3, 0.5]]) + 0.05
    cells = np.array(np.meshgrid(*[np.arange(n)] * 3, indexing='ij')).reshape(3, -1).T
    x = ((cells[:, None, :] + basis[None]) * cell).reshape(-1, 3)
    return x, n * cell


def write_gro(path, x, box, title):
    with open(path, 'w') as f:
        f.write(f'{title}\n{len(x)}\n')
        for k, p in enumerate(x):
            f.write(f'{(k + 1) % 100000:5d}AR      AR{(k + 1) % 100000:5d}{p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}\n')
        f.write(f'{box[0]:10.5f}{box[1]:10.5f}{box[2]:10.5f}\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('workdir')
    ap.add_argument('--lattice', choices=['liquid', 'fcc', 'hcp'], default='liquid')
    a = ap.parse_args()
    os.makedirs(a.workdir, exist_ok=True)
    x, box = (hcp if a.lattice == 'hcp' else fcc)(N_CELL, RHO[a.lattice])
    write_gro(os.path.join(a.workdir, 'conf.gro'), x, box, f'LJ argon {a.lattice} start, {len(x)} atoms')
    with open(os.path.join(a.workdir, 'topol.top'), 'w') as f:
        f.write(TOPOL.replace('{lattice}', a.lattice))
    with open(os.path.join(a.workdir, 'lattice.txt'), 'w') as f:
        f.write(a.lattice + '\n')
    print(f'{a.workdir}: {len(x)} atoms, {a.lattice}, box {box.round(4)} nm, rho {len(x) / box.prod():.3f} nm^-3')


if __name__ == '__main__':
    main()

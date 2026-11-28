"""Order parameter / CV pool for the cavity + C60 system (infretis external order parameter + trajectory analysis).

CVs (all from geometry.json written by build.py; the wall is frozen, so the pocket frame is fixed):
  d        |r_lig - c|, c = pocket centre (on the top wall plane, on the pocket axis)       [Tiwary 2015: free case]
  z        z_lig - z_top (negative: ligand inside the pocket)                                  [Tiwary 2015: axial case]
  rho      lateral distance of the ligand COM from the pocket axis
  w_cav    pocket water count: sum_O s(r_O - R) s(z_O - z_top), s(x) = 1/(1 + exp(kappa x))   [Mondal 2013 'w']
  w_shared waters both in the (pocket + 0.3 nm) region and within r_lig of the ligand centre (Breebaart-style)
  n_lig    ligand hydration: water O within r_lig of the ligand COM
calculate(system) returns [state_cv, d, z, rho, w_cav, w_shared, n_lig] (state_cv = d or z: element 0 drives the
interfaces and the states; the rest goes to order.txt as the CV pool for the committor fit).

infretis.toml:
    [orderparameter]
    class = "CavityCV"
    module = "/abs/path/cavity_orderp.py"
    geometry = "/abs/path/geometry.json"
    state = "d"            # or "z" (axial case)

Analysis of a GROMACS run (needs MDAnalysis; xtc may hold all atoms or the 'Mobile' group = LIG + SOL):
    python cavity_orderp.py analyze geometry.json prod.gro prod.xtc [--out cvs.txt] [--stride 1]
"""
import argparse
import json

import numpy as np

try:
    from infretis.classes.orderparameter import OrderParameter as _Base
except ImportError:                                     # pragma: no cover
    class _Base:
        def __init__(self, description='', velocity=False):
            self.description, self.velocity_dependent = description, velocity

KAPPA = 30.0          # nm^-1, sigmoid steepness (as Breebaart et al. SI)
R_LIG = 0.80          # nm, ligand first hydration shell (cage radius 0.35 + water contact ~0.33, plus margin)
SHARED_DZ = 0.30      # nm, the 'shared' region reaches this far above the wall plane


def _sig(x):
    return 1.0 / (1.0 + np.exp(np.clip(KAPPA * x, -50, 50)))


class CavityCalc:
    """The CV calculation on raw positions (nm) and box lengths."""

    def __init__(self, geometry, state='d'):
        g = json.load(open(geometry)) if isinstance(geometry, str) else geometry
        self.c = np.array(g['pocket_centre'])
        self.R = float(g['pocket_radius'])
        self.n_lig = int(g['n_lig'])
        self.first_water = int(g['first_water'])
        self.apw = int(g['atoms_per_water'])
        self.n_sol = int(g['n_sol'])
        self.n_all = self.first_water + self.apw * self.n_sol
        self.state = state
        if state not in ('d', 'z'):
            raise ValueError("state must be 'd' or 'z'")

    def _o_index(self, n_atoms):
        if n_atoms == self.n_all:
            start = self.first_water
        elif n_atoms == self.n_lig + self.apw * self.n_sol:     # 'Mobile' output group: LIG + SOL
            start = self.n_lig
        else:
            raise ValueError(f'{n_atoms} atoms: expected {self.n_all} (all) or '
                             f'{self.n_lig + self.apw * self.n_sol} (LIG+SOL)')
        return np.arange(start, start + self.apw * self.n_sol, self.apw)

    def __call__(self, pos, box):
        pos = np.asarray(pos, float)
        box = np.asarray(box, float)[:3]
        lig = pos[:self.n_lig]
        # unwrap the cage around its first atom, then the COM relative to the pocket centre (xy minimum image)
        dl = lig - lig[0]
        dl -= box * np.round(dl / box)
        com = lig[0] + dl.mean(0)
        v = com - self.c
        v[:2] -= box[:2] * np.round(v[:2] / box[:2])
        d, z, rho = np.linalg.norm(v), v[2], np.hypot(v[0], v[1])

        ow = pos[self._o_index(len(pos))]
        rc = ow - self.c
        rc[:, :2] -= box[:2] * np.round(rc[:, :2] / box[:2])
        r_c = np.linalg.norm(rc, axis=1)
        in_pocket = _sig(r_c - self.R) * _sig(rc[:, 2])
        rl = ow - com
        rl -= box * np.round(rl / box)
        near_lig = _sig(np.linalg.norm(rl, axis=1) - R_LIG)
        near_pocket = _sig(r_c - self.R) * _sig(rc[:, 2] - SHARED_DZ)
        w_cav = in_pocket.sum()
        w_shared = (near_lig * near_pocket).sum()
        n_lig = near_lig.sum()
        s = d if self.state == 'd' else z
        return [float(s), float(d), float(z), float(rho), float(w_cav), float(w_shared), float(n_lig)]


class CavityCV(_Base):
    """infretis order parameter: [state_cv, d, z, rho, w_cav, w_shared, n_lig]."""

    def __init__(self, geometry, state='d'):
        super().__init__(description=f'cavity-C60: state {state}; d z rho w_cav w_shared n_lig', velocity=False)
        self.calc = CavityCalc(geometry, state)

    def calculate(self, system):
        return self.calc(system.pos, system.box)


COLUMNS = ['time_ps', 'state', 'd', 'z', 'rho', 'w_cav', 'w_shared', 'n_lig']


def analyze(geometry, top, traj, out=None, stride=1, state='d'):
    import MDAnalysis as mda
    calc = CavityCalc(geometry, state)
    u = mda.Universe(top, traj) if traj else mda.Universe(top)
    rows = []
    for ts in u.trajectory[::stride]:
        rows.append([ts.time] + calc(ts.positions / 10.0, ts.dimensions[:3] / 10.0))
    rows = np.array(rows)
    if out:
        np.savetxt(out, rows, header=' '.join(COLUMNS), fmt='%.5f')
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('analyze')
    a.add_argument('geometry')
    a.add_argument('top', help='gro/tpr matching the trajectory atoms (all, or a LIG+SOL gro for Mobile xtc)')
    a.add_argument('traj', nargs='?')
    a.add_argument('--out')
    a.add_argument('--stride', type=int, default=1)
    a.add_argument('--state', default='d')
    args = p.parse_args()
    rows = analyze(args.geometry, args.top, args.traj, args.out, args.stride, args.state)
    print(' '.join(f'{c:>9s}' for c in COLUMNS))
    idx = np.linspace(0, len(rows) - 1, min(len(rows), 12)).astype(int)
    for r in rows[idx]:
        print(' '.join(f'{x:9.3f}' for x in r))
    print('mean  ' + ' '.join(f'{c}={m:.3f}' for c, m in zip(COLUMNS[1:], rows[:, 1:].mean(0))))


if __name__ == '__main__':
    main()

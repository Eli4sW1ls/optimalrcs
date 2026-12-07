"""Prepare LJ-nucleation trajectories for VMD (view_nucleation.vmd): nucleus-centred coordinates + per-atom classes.

  python vmd_prep.py --path ../infinit/load/17 --stride 2 --out vmd/path17     # an infretis path (traj.txt order)
  python vmd_prep.py --conf runs/seed/grow.tpr --traj runs/seed/grow.trr --stride 5 --out vmd/seed
  python vmd_prep.py --conf runs/liquid/prod.tpr --traj runs/liquid/prod.xtc --stride 20 --out vmd/liquid

Writes  <out>.gro      first frame (topology for VMD)
        <out>.xtc      all frames, ONE fixed shift putting the run's largest nucleus at the box centre;
                       paths: continuous coordinates (no wrap jumps), --traj: wrapped every frame
        <out>.cls      one line per frame: per-atom class (VMD 'user'):
                         0 liquid, 1 crystal-like outside the largest cluster (other embryos),
                         2 shell (non-cluster atoms within 0.5 nm of the cluster: interface / prestructured cloud),
                         3 nucleus, fcc-like (wbar_4 < 0), 4 nucleus, hcp-like (wbar_4 >= 0)
        <out>.q6       one line per frame: per-atom qbar_6 (VMD 'user2')
        <out>.cv       one line per frame: time (ps), n_c, n_fcc, n_hcp, n_shell, kappa2, vel (+1/-1 for paths)
Then:   vmd -e view_nucleation.vmd -args <out>
"""
import argparse
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lj_orderp  # noqa: E402


def path_frames(pdir, stride=1):
    """Frames of an infretis path directory in path order: (time ps, pos nm, vel, box nm, vel sign)."""
    import MDAnalysis as mda
    rows = [ln.split() for ln in open(os.path.join(pdir, 'traj.txt')) if ln.strip() and not ln.startswith('#')]
    dtf = _frame_dt(pdir)
    unis = {}
    conf = None
    for t, fname, idx, vsign in rows[::stride]:
        f = os.path.join(pdir, 'accepted', fname)
        if f not in unis:
            if conf is None:
                conf = _find_conf(pdir)
            unis[f] = mda.Universe(conf, f)
        ts = unis[f].trajectory[int(idx)]
        yield float(t) * dtf, ts.positions / 10.0, None, ts.dimensions[:3] / 10.0, int(vsign)


def _frame_dt(pdir):
    """ps per path frame = timestep x subcycles from the infretis.toml above the path (1.0 if not found)."""
    d = os.path.abspath(pdir)
    for _ in range(4):
        d = os.path.dirname(d)
        f = os.path.join(d, 'infretis.toml')
        if os.path.isfile(f):
            txt = open(f).read()
            m1 = re.search(r'^\s*timestep\s*=\s*([0-9.eE+-]+)', txt, re.M)
            m2 = re.search(r'^\s*subcycles\s*=\s*([0-9]+)', txt, re.M)
            if m1 and m2:
                return float(m1.group(1)) * int(m2.group(1))
    print('warning: infretis.toml not found above the path: time column = frame index')
    return 1.0


def _find_conf(pdir):
    d = os.path.abspath(pdir)
    for _ in range(5):
        c = os.path.join(d, 'gromacs_input', 'conf.gro')
        if os.path.isfile(c):
            return c
        d = os.path.dirname(d)
    raise SystemExit('gromacs_input/conf.gro not found above the path directory: use --conf')


def traj_frames(conf, trajs, stride):
    import MDAnalysis as mda
    u = mda.Universe(conf, *trajs)
    for ts in u.trajectory[::stride]:
        yield ts.time, ts.positions / 10.0, None, ts.dimensions[:3] / 10.0, 1


def _centre(x, idx, L):
    """PBC-aware centre of the atoms idx (circular mean, then mean of minimum-image offsets)."""
    ang = 2 * np.pi * x[idx] / L
    c = np.mod(np.arctan2(np.sin(ang).mean(0), np.cos(ang).mean(0)) * L / (2 * np.pi), L)
    dc = x[idx] - c
    dc -= L * np.rint(dc / L)
    return np.mod(c + dc.mean(0), L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--path', help='infretis path directory (load/<n>) with traj.txt and accepted/')
    ap.add_argument('--conf', help='topology/structure for --traj (.tpr or .gro); also overrides the path conf')
    ap.add_argument('--traj', nargs='*', default=[])
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--wrap', action='store_true',
                    help='wrap every frame into the box (default for --path: continuous coordinates, no jumps)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    import MDAnalysis as mda
    if a.path:
        if a.conf:
            globals()['_find_conf'] = lambda _p: a.conf
        frames = path_frames(a.path, a.stride)
    else:
        frames = traj_frames(a.conf, a.traj, a.stride)
    wrap = a.wrap or not a.path         # long plain trajectories: atoms would diffuse far out of the box
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    calc = lj_orderp.LJCalc()
    names = calc.names
    # pass 1: classes and CVs per frame (positions kept in memory)
    X, Ls, T, NC, CL = [], [], [], [], []
    with open(a.out + '.cls', 'w') as fc, open(a.out + '.q6', 'w') as fq, open(a.out + '.cv', 'w') as fv:
        fv.write('# time n_c n_fcc n_hcp n_shell kappa2 vel\n')
        for k, (t, x, v, L, vs) in enumerate(frames):
            cv = dict(zip(names, calc.compute(x, L, v)))
            last = calc.last
            cls = np.zeros(len(x), int)
            cls[last['xtal']] = 1
            cls[last['shell']] = 2
            cl = last['cluster']
            cls[cl & (last['w4bar'] < lj_orderp.W4_SPLIT)] = 3
            cls[cl & (last['w4bar'] >= lj_orderp.W4_SPLIT)] = 4
            X.append(x.astype(np.float32))
            Ls.append(np.asarray(L, float))
            T.append(t)
            NC.append(cv['n_c'])
            CL.append(np.flatnonzero(cl))
            fc.write(' '.join(map(str, cls)) + '\n')
            fq.write(' '.join(f'{q:.3f}' for q in last['q6bar']) + '\n')
            fv.write(f"{t:g} {cv['n_c']:.0f} {cv['n_fcc']:.0f} {cv['n_hcp']:.0f} {cv['n_shell']:.0f} "
                     f"{cv['kappa2']:.3f} {vs}\n")
            if k % 50 == 0:
                print(f'frame {k}: t = {t:g}, n_c = {cv["n_c"]:.0f}', flush=True)
    if not X:
        raise SystemExit('no frames read')
    # pass 2: ONE fixed shift for the whole trajectory, putting the largest nucleus of the run (frame with max n_c)
    # at the box centre, so nothing jumps when the largest cluster switches between small embryos
    kref = int(np.argmax(NC))
    ref = _centre(X[kref], CL[kref], Ls[kref]) if len(CL[kref]) else Ls[kref] / 2
    n = len(X[0])
    u = mda.Universe.empty(n, n_residues=n, trajectory=True, atom_resindex=np.arange(n),
                           residue_segindex=np.zeros(n, int))
    u.add_TopologyAttr('name', ['AR'] * n)
    u.add_TopologyAttr('resname', ['AR'] * n)
    u.add_TopologyAttr('resid', np.arange(1, n + 1))
    y = None
    with mda.Writer(a.out + '.xtc', n) as w:
        for k, (x, L, t) in enumerate(zip(X, Ls, T)):
            if y is None or wrap:
                y = np.mod(x - ref + L / 2, L)
            else:                            # continuous: add minimum-image displacements (no wrap jumps)
                d = x - X[k - 1]
                d -= L * np.rint(d / L)
                y = y + d
            u.atoms.positions = y * 10.0
            u.dimensions = np.r_[L * 10.0, 90, 90, 90]
            if u.trajectory.ts is not None:
                u.trajectory.ts.time = t
            if k == 0:
                u.atoms.write(a.out + '.gro')
            w.write(u.atoms)
    print(f'centred on the nucleus of frame {kref} (n_c = {NC[kref]:.0f}); '
          f'{"wrapped" if wrap else "continuous (unwrapped)"} coordinates')
    print(f'wrote {a.out}.gro/.xtc/.cls/.q6/.cv   ->   vmd -e view_nucleation.vmd -args {a.out}')


if __name__ == '__main__':
    main()

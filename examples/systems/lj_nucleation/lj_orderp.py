"""Order parameter + CV pool for LJ (argon) crystal nucleation, after Deng, Kang, Xu, Li & Parrinello,
"The role of fluctuations in the nucleation process", PNAS 2026 (doi:10.1073/pnas.2526954123; arXiv:2503.20649).
numpy + scipy only (cKDTree, sparse graphs, ConvexHull).  Orthorhombic boxes (cubic NPT box).

Per-atom quantities (paper SI S2, Eqs. S2-S11):
  q_lm^i   = sum_j s(r_ij) Y_lm(r_ij) / sum_j s(r_ij),  s(r) = 1 / (1 + (r / 0.45 nm)^6) for r < 0.51 nm, else 0
  q_l^i    = sqrt(4 pi / (2l + 1) sum_m |q_lm^i|^2)                                   (l = 4, 6)
  qbar_l^i : Lechner-Dellago average of q_lm over i and its neighbours with the same weights s(r_ij)
             qbar_lm^i = (q_lm^i + sum_j s_ij q_lm^j) / (1 + sum_j s_ij)  (PLUMED LOCAL_AVERAGE)
  wbar_4^i : Wigner-3j invariant of qbar_4m^i (fcc < 0, hcp > 0; Lechner & Dellago, JCP 129, 114707 (2008))
  s_S^i    : pair entropy (Piaggi & Parrinello), r_m = 0.75 nm, Gaussian broadening 0.05 nm, rho = N / V  [k_B]
  n_c      : ten Wolde: q6m from neighbours r < 0.50 nm, S_ij = normalised q6(i).q6(j)*, connected if S_ij > 0.5,
             crystal-like if > 8 connections; n_c = largest cluster of crystal-like neighbours (r < 0.50 nm)
  f(q)     : 1 - 1 / (1 + (qbar_6 / 0.325)^6)   ("n_qbar6", Eq. S7, the smooth count of qbar_6 > 0.325)
"Cluster" below is the largest n_c cluster; its centre is the PBC-aware centre of mass (if n_c = 0: the atom with
the largest qbar_6).  "Shell" = non-cluster atoms within 0.50 nm of a cluster atom (the interface / prestructured
cloud); "surface" = cluster atoms with a non-cluster neighbour within 0.50 nm.

CV_NAMES (column: name, definition, unit).  Means over an empty set are 0.
  0  lambda      order parameter, default n_c (lam = 'n_c' | 'n_q6c' | 'n_in_q6bar')                [-]
  -- size --
  1  n_c         largest ten Wolde cluster (paper: q(n_c*) = 0.5 at n_c* = 220 +- 20)                 [-]
  2  n_c2        second-largest ten Wolde cluster (competing embryos)                                 [-]
  3  n_xtal      all crystal-like atoms (ten Wolde)                                                   [-]
  4  n_q6c       largest cluster of atoms with qbar_6 > 0.325 (neighbours < 0.50 nm)                  [-]
  5  n_q6bar     sum_i f(qbar_6^i) (Eq. S7, global)                                                   [-]
  6  n_in_q6bar  sum of f over atoms within R_IN = 1.8 nm of the cluster centre (paper: n^in, R_wall)  [-]
  7  n_out_q6bar sum of f over the other atoms (the paper's wall acts on this; no wall here)          [-]
  8  n_in        number of atoms within 1.8 nm of the cluster centre (local density)                  [-]
  -- global averages --
  9  q6bar       mean qbar_6 (paper descriptor)                                                       [-]
  10 q6          mean q_6                                                                             [-]
  11 q4bar       mean qbar_4                                                                          [-]
  12 sS          mean s_S                                                                             [k_B]
  -- shape of the largest cluster (0 if n_c < 4) --
  13 rg          radius of gyration (Eq. S13)                                                         [nm]
  14 kappa2      relative shape anisotropy (Eq. S14; 0 sphere, 1 rod)                                 [-]
  15 asph        asphericity lambda3 - (lambda1 + lambda2) / 2 of the gyration tensor                [nm^2]
  16 n_surf      cluster atoms with a non-cluster neighbour (interface atoms)                         [-]
  17 a_hull      convex-hull area of the cluster atom centres (paper A_cluster)                       [nm^2]
  18 a_ratio     a_hull / (4 pi R^2), R = (3 n_c / (4 pi RHO_S))^(1/3)  (paper Eq. S15)               [-]
  -- composition / energetics of the cluster and of its shell --
  19 cl_q6bar    mean qbar_6 over the cluster                                                         [-]
  20 cl_q4bar    mean qbar_4 over the cluster (fcc ~0.17, hcp ~0.09, bcc ~0.03 for ideal lattices)    [-]
  21 cl_w4bar    mean wbar_4 over the cluster                                                         [-]
  22 n_fcc       cluster atoms with wbar_4 < W4_SPLIT (fcc-like)                                      [-]
  23 n_hcp       cluster atoms with wbar_4 >= W4_SPLIT (hcp / bcc-like)                               [-]
  24 cl_sS       mean s_S over the cluster                                                            [k_B]
  25 cl_epot     mean LJ energy per cluster atom (half the pair sum, r < 0.9 nm)                      [kJ/mol]
  26 cl_temp     kinetic temperature of the cluster atoms (latent heat; NaN without velocities)      [K]
  27 n_shell     shell atoms                                                                          [-]
  28 sh_q6bar    mean qbar_6 of the shell (prestructuring)                                            [-]
  29 sh_sS       mean s_S of the shell                                                                [k_B]
  30 sh_epot     mean LJ energy per shell atom                                                        [kJ/mol]
  31 sh_temp     kinetic temperature of the shell                                                     [K]
  -- thermodynamics --
  32 epot        total LJ energy incl. the GROMACS dispersion correction (= edr Potential)            [kJ/mol]
  33 temp        kinetic temperature of all atoms (3N dof)                                            [K]
  34 volume      box volume (NPT)                                                                     [nm^3]
  -- the paper's histogram descriptors (Gaussian KDE density at 5 centres read off Fig. S4) --
  35-39 h_q6bar_1..5   centres 0.150 .. 0.500, bandwidth 0.044
  40-44 h_q6_1..5      centres 0.330 .. 0.570, bandwidth 0.030
  45-49 h_sS_1..5      centres -2.15 .. -1.27, bandwidth 0.11
Not reproduced: the paper's n_alpha (no formula given) and its committor z (trained NN, weights not published).

CLI:  python lj_orderp.py eval conf.gro [traj.xtc|.trr|.gro|.g96 ...] [--lam n_c] [--stride N] [--out cvs.txt]
      python lj_orderp.py timing conf.gro [--n 20]
"""
import argparse
import math
import os
import sys
import time

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, cKDTree

try:
    from infretis.classes.orderparameter import OrderParameter
except ImportError:                                   # pragma: no cover
    class OrderParameter:
        def __init__(self, description='', velocity=False):
            self.description, self.velocity_dependent = description, velocity


def ylm_all(l, u):
    """Y_lm(u) for m = 0..l (Condon-Shortley phase, as scipy), u = unit vectors (M, 3) -> (M, l+1) complex.
    Cartesian recurrence: Y_lm = N_lm (-1)^m (2m-1)!! (u_x + i u_y)^m p_lm(u_z), no trigonometric calls."""
    z = u[:, 2]
    s = u[:, 0] + 1j * u[:, 1]
    out = np.empty((len(u), l + 1), complex)
    sm = np.ones(len(u), complex)
    for m in range(l + 1):
        a0, a1 = np.ones(len(u)), (2 * m + 1) * z                     # p_mm, p_(m+1)m without the (2m-1)!! seed
        for ll in range(m + 2, l + 1):
            a0, a1 = a1, ((2 * ll - 1) * z * a1 - (ll + m - 1) * a0) / (ll - m)
        p = a0 if m == l else a1
        c = (-1) ** m * math.prod(range(1, 2 * m, 2)) * math.sqrt((2 * l + 1) / (4 * math.pi)
                                                                 * math.factorial(l - m) / math.factorial(l + m))
        out[:, m] = c * p * sm
        sm = sm * s
    return out


# ---- parameters (paper SI S2) ----
SIGMA_LJ, EPS_LJ, MASS = 0.3405, 0.99607, 39.948     # nm, kJ/mol, u
R_LJ = 0.9                                            # LJ cutoff = pair-entropy neighbour cutoff r_m + 3 sigma_g
R0_Q, RMAX_Q = 0.45, 0.51                             # switching function of q_lm (Eq. S3)
R_TW, S_TW, NCONN_TW = 0.50, 0.5, 8                   # ten Wolde n_c (S2.3)
Q6_THR = 0.325                                        # Eq. S7
R_IN = 1.8                                            # paper R_wall
RM_S, SIG_S, DR_S = 0.75, 0.05, 0.01                  # pair entropy r_m, broadening, grid (nm; linear binning)
RHO_S = 25.61                                         # fcc number density at 67 K, 250 bar (runs/fcc npt: 113.87 nm^3) [nm^-3]
W4_SPLIT = 0.0                                        # wbar_4 split fcc / non-fcc
KB = 0.0083144626
HIST = {'q6bar': np.linspace(0.15, 0.50, 5), 'q6': np.linspace(0.33, 0.57, 5), 'sS': np.linspace(-2.15, -1.27, 5)}

CV_NAMES = (['lambda', 'n_c', 'n_c2', 'n_xtal', 'n_q6c', 'n_q6bar', 'n_in_q6bar', 'n_out_q6bar', 'n_in',
             'q6bar', 'q6', 'q4bar', 'sS',
             'rg', 'kappa2', 'asph', 'n_surf', 'a_hull', 'a_ratio',
             'cl_q6bar', 'cl_q4bar', 'cl_w4bar', 'n_fcc', 'n_hcp', 'cl_sS', 'cl_epot', 'cl_temp',
             'n_shell', 'sh_q6bar', 'sh_sS', 'sh_epot', 'sh_temp',
             'epot', 'temp', 'volume']
            + [f'h_{k}_{b}' for k in HIST for b in range(1, 6)])
LAMS = ('n_c', 'n_q6c', 'n_in_q6bar')


def wigner3j(j1, j2, j3, m1, m2, m3):
    """Wigner 3j symbol (Racah formula), integer arguments."""
    if m1 + m2 + m3 != 0 or abs(m1) > j1 or abs(m2) > j2 or abs(m3) > j3:
        return 0.0
    f = math.factorial
    tri = f(j1 + j2 - j3) * f(j1 - j2 + j3) * f(-j1 + j2 + j3) / f(j1 + j2 + j3 + 1)
    pre = (-1) ** (j1 - j2 - m3) * math.sqrt(tri * f(j1 + m1) * f(j1 - m1) * f(j2 + m2) * f(j2 - m2)
                                             * f(j3 + m3) * f(j3 - m3))
    s = 0.0
    for t in range(max(0, j2 - j3 - m1, j1 - j3 + m2), min(j1 + j2 - j3, j1 - m1, j2 + m2) + 1):
        s += (-1) ** t / (f(t) * f(j3 - j2 + t + m1) * f(j3 - j1 + t - m2) * f(j1 + j2 - j3 - t)
                          * f(j1 - t - m1) * f(j2 - t + m2))
    return pre * s


W3J_4 = [(m1, m2, -m1 - m2, wigner3j(4, 4, 4, m1, m2, -m1 - m2))
         for m1 in range(-4, 5) for m2 in range(-4, 5) if abs(m1 + m2) <= 4]


def _full_m(q):
    """(N, l+1) array for m = 0..l -> (N, 2l+1) for m = -l..l, using q_{l,-m} = (-1)^m conj(q_lm)."""
    l = q.shape[1] - 1
    neg = np.conj(q[:, :0:-1]) * ((-1.0) ** np.arange(l, 0, -1))
    return np.concatenate([neg, q], axis=1)


def _norm2(q):
    """sum_{m=-l}^{l} |q_lm|^2 from the m >= 0 half."""
    a2 = np.abs(q) ** 2
    return a2[:, 0] + 2.0 * a2[:, 1:].sum(1)


def _ql(q):
    l = q.shape[1] - 1
    return np.sqrt(4 * np.pi / (2 * l + 1) * _norm2(q))


def _w4(q4):
    full = _full_m(q4)
    w = np.zeros(len(q4))
    for m1, m2, m3, c in W3J_4:
        w += c * (full[:, m1 + 4] * full[:, m2 + 4] * full[:, m3 + 4]).real
    return w / np.maximum(_norm2(q4), 1e-30) ** 1.5


def box_lengths(box):
    b = np.asarray(box, float).ravel()
    if b.size >= 9 and np.any(np.abs(b[3:9]) > 1e-6):
        raise ValueError('lj_orderp: only orthorhombic boxes are supported')
    return b[:3].copy()


def _largest_clusters(mask, i, j, n):
    """Clusters of atoms in mask connected by the pairs (i, j).  Returns (labels, sizes sorted desc, label order)."""
    e = mask[i] & mask[j]
    g = sparse.coo_matrix((np.ones(e.sum()), (i[e], j[e])), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    sizes = np.bincount(lab[mask], minlength=lab.max() + 1) if mask.any() else np.zeros(1, int)
    order = np.argsort(sizes)[::-1]
    return lab, sizes[order], order


class LJCalc:
    def __init__(self, lam='n_c'):
        if lam not in LAMS:
            raise ValueError(f'lam must be one of {LAMS}')
        self.lam, self.names = lam, list(CV_NAMES)
        self.nb_s = int(round(R_LJ / DR_S)) + 2                         # grid nodes r_k = k DR_S
        self.k_m = int(round(RM_S / DR_S))
        self.r_s = np.arange(1, self.k_m + 1) * DR_S                   # integration nodes 0.01 .. r_m
        self.w_s = np.ones(self.k_m) * DR_S
        self.w_s[-1] *= 0.5                                            # trapezoid (the r = 0 end contributes 0)
        # Gaussian kernel node -> integration node.  Linear binning adds a variance DR^2 / 6; the kernel width is
        # reduced by it, so the result matches direct quadrature (liquid: mean error 7e-4, max 3e-3 k_B).
        rn = np.arange(self.nb_s) * DR_S
        se = np.sqrt(SIG_S ** 2 - DR_S ** 2 / 6)
        self.kern = np.exp(-0.5 * ((self.r_s[None] - rn[:, None]) / se) ** 2) / (np.sqrt(2 * np.pi) * se)

    def compute(self, pos, box, vel=None):
        L = box_lengths(box)
        x = np.mod(np.asarray(pos, float), L)
        x[x >= L] = 0.0
        n = len(x)
        vol = float(np.prod(L))
        rho = n / vol
        P = cKDTree(x, boxsize=L).query_pairs(R_LJ, output_type='ndarray')
        i, j = P[:, 0], P[:, 1]
        d = x[j] - x[i]
        d -= L * np.rint(d / L)
        r = np.sqrt((d * d).sum(1))

        # ---- q_lm with the switching function (Eqs. S2-S3) and its Lechner-Dellago average ----
        sel = r < RMAX_Q
        iq, jq, rq, dq = i[sel], j[sel], r[sel], d[sel]
        sw = 1.0 / (1.0 + (rq / R0_Q) ** 6)
        uq = dq / rq[:, None]
        Y = {l: ylm_all(l, uq) for l in (4, 6)}                         # Y(-r) = Y(r) for even l
        mq_ = len(iq)
        pr = np.arange(mq_)
        inc = sparse.csr_matrix((np.ones(2 * mq_), (np.r_[iq, jq], np.r_[pr, pr])), shape=(n, mq_))   # atom x pair
        adj = sparse.csr_matrix((np.r_[sw, sw], (np.r_[iq, jq], np.r_[jq, iq])), shape=(n, n))
        wsum = np.asarray(adj.sum(1)).ravel()
        Yc = np.concatenate([Y[4].real, Y[4].imag, Y[6].real, Y[6].imag], 1)                 # M x 24, real
        Qc = (inc @ (sw[:, None] * Yc)) / np.maximum(wsum, 1e-12)[:, None]                    # q_lm (Eq. S2)
        Qbc = (Qc + adj @ Qc) / (1.0 + wsum)[:, None]                                         # Lechner-Dellago
        cplx = lambda C, o, l: C[:, o:o + l + 1] + 1j * C[:, o + l + 1:o + 2 * l + 2]
        q = {4: cplx(Qc, 0, 4), 6: cplx(Qc, 10, 6)}
        qb = {4: cplx(Qbc, 0, 4), 6: cplx(Qbc, 10, 6)}
        q6, q6b, q4b = _ql(q[6]), _ql(qb[6]), _ql(qb[4])
        w4b = _w4(qb[4])
        f6 = 1.0 - 1.0 / (1.0 + (q6b / Q6_THR) ** 6)

        # ---- ten Wolde crystal-like atoms and clusters ----
        tw = rq < R_TW
        it, jt = iq[tw], jq[tw]
        Qt = inc @ (tw[:, None] * Yc[:, 10:])                                                   # hard 0.50 nm cut
        qt = Qt[:, :7] + 1j * Qt[:, 7:]
        qt /= np.maximum(np.sqrt(_norm2(qt)), 1e-12)[:, None]
        prod = qt[it] * np.conj(qt[jt])
        Sij = prod[:, 0].real + 2.0 * prod[:, 1:].real.sum(1)
        con = Sij > S_TW
        nconn = np.bincount(it[con], minlength=n) + np.bincount(jt[con], minlength=n)
        xtal = nconn > NCONN_TW
        lab, sizes, order = _largest_clusters(xtal, it, jt, n)
        n_c = int(sizes[0]) if xtal.any() else 0
        n_c2 = int(sizes[1]) if len(sizes) > 1 and xtal.any() else 0
        incl = (lab == order[0]) & xtal if n_c else np.zeros(n, bool)
        mq = q6b > Q6_THR
        _, sq, _ = _largest_clusters(mq, it, jt, n)
        n_q6c = int(sq[0]) if mq.any() else 0

        # ---- cluster centre (circular mean, then minimum image), shape ----
        idx = np.flatnonzero(incl) if n_c else np.array([int(np.argmax(q6b))])
        ang = 2 * np.pi * x[idx] / L
        c = np.mod(np.arctan2(np.sin(ang).mean(0), np.cos(ang).mean(0)) * L / (2 * np.pi), L)
        dc = x[idx] - c
        dc -= L * np.rint(dc / L)
        com = c + dc.mean(0)
        dc -= dc.mean(0)
        da = x - com
        da -= L * np.rint(da / L)
        inside = (da * da).sum(1) < R_IN ** 2
        rg = kappa2 = asph = a_hull = 0.0
        a_ratio = 0.0
        if n_c >= 4:
            ev = np.sort(np.linalg.eigvalsh(dc.T @ dc / n_c))
            rg = float(np.sqrt(ev.sum()))
            kappa2 = float(1 - 3 * (ev[0] * ev[1] + ev[1] * ev[2] + ev[2] * ev[0]) / ev.sum() ** 2)
            asph = float(ev[2] - 0.5 * (ev[0] + ev[1]))
            try:
                a_hull = float(ConvexHull(dc).area)
            except Exception:                         # coplanar / degenerate
                a_hull = 0.0
            a_ratio = a_hull / (4 * np.pi * (3 * n_c / (4 * np.pi * RHO_S)) ** (2 / 3))

        # ---- shell / surface ----
        cross = incl[it] ^ incl[jt]
        shell = np.zeros(n, bool)
        surf = np.zeros(n, bool)
        a_, b_ = it[cross], jt[cross]
        shell[np.where(incl[a_], b_, a_)] = True
        surf[np.where(incl[a_], a_, b_)] = True

        # ---- LJ energies (r < 0.9 nm, unshifted) ----
        sr6 = (SIGMA_LJ / r) ** 6
        e = 4 * EPS_LJ * (sr6 * sr6 - sr6)
        e_at = 0.5 * (np.bincount(i, e, minlength=n) + np.bincount(j, e, minlength=n))
        c6 = 4 * EPS_LJ * SIGMA_LJ ** 6
        epot = float(e.sum() - 2.0 / 3.0 * np.pi * n * rho * c6 / R_LJ ** 3)

        # ---- pair entropy (Eqs. S8-S9): binned distances, Gaussian-smoothed, integrated to r_m ----
        t = r / DR_S                                                   # linear (cloud-in-cell) binning on nodes
        k0 = t.astype(np.int64)
        w1 = t - k0
        nb, m0 = self.nb_s, 1 - w1
        H = (np.bincount(i * nb + k0, m0, minlength=n * nb) + np.bincount(j * nb + k0, m0, minlength=n * nb)
             + np.bincount(i * nb + k0 + 1, w1, minlength=n * nb)
             + np.bincount(j * nb + k0 + 1, w1, minlength=n * nb)).reshape(n, nb)
        g = (H @ self.kern) / (4 * np.pi * rho * self.r_s ** 2)       # sum_j N(r; r_ij, sigma) / (4 pi rho r^2)
        glng = g * np.log(np.maximum(g, 1e-300))
        sS = -2 * np.pi * rho * ((glng - g + 1) @ (self.r_s ** 2 * self.w_s))

        # ---- temperatures ----
        if vel is not None:
            v = np.asarray(vel, float)
            t_at = MASS * (v * v).sum(1) / (3 * KB)
            temp = float(t_at.mean())
        else:
            t_at, temp = None, float('nan')

        def mean(a, m):
            if a is None:
                return float('nan')
            return float(a[m].mean()) if m.any() else 0.0

        n_fcc = int((incl & (w4b < W4_SPLIT)).sum())
        cv = {
            'n_c': n_c, 'n_c2': n_c2, 'n_xtal': int(xtal.sum()), 'n_q6c': n_q6c, 'n_q6bar': float(f6.sum()),
            'n_in_q6bar': float(f6[inside].sum()), 'n_out_q6bar': float(f6[~inside].sum()), 'n_in': int(inside.sum()),
            'q6bar': float(q6b.mean()), 'q6': float(q6.mean()), 'q4bar': float(q4b.mean()), 'sS': float(sS.mean()),
            'rg': rg, 'kappa2': kappa2, 'asph': asph, 'n_surf': int(surf.sum()), 'a_hull': a_hull, 'a_ratio': a_ratio,
            'cl_q6bar': mean(q6b, incl), 'cl_q4bar': mean(q4b, incl), 'cl_w4bar': mean(w4b, incl),
            'n_fcc': n_fcc, 'n_hcp': n_c - n_fcc, 'cl_sS': mean(sS, incl), 'cl_epot': mean(e_at, incl),
            'cl_temp': mean(t_at, incl),
            'n_shell': int(shell.sum()), 'sh_q6bar': mean(q6b, shell), 'sh_sS': mean(sS, shell),
            'sh_epot': mean(e_at, shell), 'sh_temp': mean(t_at, shell),
            'epot': epot, 'temp': temp, 'volume': vol,
        }
        for k, vals in (('q6bar', q6b), ('q6', q6), ('sS', sS)):
            cen = HIST[k]
            bw = 0.5 * (cen[1] - cen[0])
            h = np.exp(-0.5 * ((vals[:, None] - cen[None]) / bw) ** 2).mean(0) / (np.sqrt(2 * np.pi) * bw)
            for b in range(5):
                cv[f'h_{k}_{b + 1}'] = float(h[b])
        cv['lambda'] = cv[self.lam]
        self.last = dict(q6=q6, q6bar=q6b, q4bar=q4b, w4bar=w4b, sS=sS, nconn=nconn, xtal=xtal, cluster=incl,
                         shell=shell, epot_atom=e_at)
        return [float(cv[k]) for k in self.names]


class LJNucleationCV(OrderParameter):
    """infretis order parameter: calculate(system) -> CV_NAMES (element 0 = lambda = n_c by default).

    toml:  [orderparameter]  class = "LJNucleationCV"  module = "../lj_orderp.py"  lam = "n_c"
    """

    def __init__(self, lam='n_c'):
        super().__init__(description=f'LJ nucleation: lambda = {lam} + structure/shape/energy CV pool',
                         velocity=False)
        self.calc = LJCalc(lam)

    def calculate(self, system):
        return self.calc.compute(np.asarray(system.pos, float), system.box, getattr(system, 'vel', None))


# ------------------------------------------------------------------------------------------------------ CLI -----
def read_g96(path):
    """(positions, velocities or None, box) of a single-frame GROMOS96 file (GROMACS / infretis)."""
    blocks, cur = {}, None
    with open(path) as f:
        for line in f:
            s = line.strip()
            if s in ('POSITION', 'VELOCITY', 'BOX', 'POSITIONRED', 'VELOCITYRED'):
                cur = s
                blocks[cur] = []
            elif s == 'END':
                cur = None
            elif cur is not None and not s.startswith('#'):
                blocks[cur].append(line)
    if 'POSITION' in blocks:
        x = np.array([[float(v) for v in ln[24:].split()[:3]] for ln in blocks['POSITION']])
        v = (np.array([[float(u) for u in ln[24:].split()[:3]] for ln in blocks['VELOCITY']])
             if 'VELOCITY' in blocks else None)
    else:
        x = np.array([[float(u) for u in ln.split()[:3]] for ln in blocks['POSITIONRED']])
        v = (np.array([[float(u) for u in ln.split()[:3]] for ln in blocks['VELOCITYRED']])
             if 'VELOCITYRED' in blocks else None)
    box = np.array([float(u) for u in blocks['BOX'][0].split()])
    return x, v, box


def frames(conf, trajs):
    """Yield (time, pos, vel or None, box) in nm, nm/ps."""
    for tr in (trajs or [conf]):
        ext = os.path.splitext(tr)[1].lower()
        if ext == '.g96':
            x, v, b = read_g96(tr)
            yield 0.0, x, v, b
            continue
        import MDAnalysis as mda
        u = mda.Universe(conf, tr) if tr != conf else mda.Universe(conf)
        for ts in u.trajectory:
            v = ts.velocities / 10.0 if ts.has_velocities else None
            yield ts.time, ts.positions / 10.0, v, ts.dimensions[:3] / 10.0


def evaluate(conf, trajs, lam='n_c', stride=1):
    calc = LJCalc(lam)
    return np.array([[t] + calc.compute(x, b, v) for k, (t, x, v, b) in enumerate(frames(conf, trajs))
                     if k % stride == 0]), calc.names


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    e = sub.add_parser('eval', help='CVs of every frame -> text table (column 0 = time in ps)')
    e.add_argument('conf')
    e.add_argument('trajs', nargs='*')
    e.add_argument('--lam', default='n_c', choices=LAMS)
    e.add_argument('--stride', type=int, default=1)
    e.add_argument('--out')
    t = sub.add_parser('timing', help='time compute() on the first frame of conf')
    t.add_argument('conf')
    t.add_argument('--n', type=int, default=20)
    a = ap.parse_args()
    if a.cmd == 'eval':
        X, names = evaluate(a.conf, a.trajs, a.lam, a.stride)
        hdr = ' '.join(['time'] + names)
        if a.out:
            np.savetxt(a.out, X, fmt='%.6g', header=hdr)
        else:
            np.savetxt(sys.stdout, X, fmt='%.6g', header=hdr, comments='')
    else:
        _, x, v, b = next(frames(a.conf, []))
        calc = LJCalc()
        calc.compute(x, b, v)
        t0 = time.perf_counter()
        for _ in range(a.n):
            calc.compute(x, b, v)
        print(f'{(time.perf_counter() - t0) / a.n * 1e3:.1f} ms per frame ({len(x)} atoms)')


if __name__ == '__main__':
    main()

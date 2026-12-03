"""Z_eq and F profiles from staple path pieces, with frame weights for equilibrium averages.

    import zeq_tools
    W_eq = zeq_tools.equilibrium_weights(d, TIS_DIR, BURN_IN_FRACTION)            # d from tis_data.prepare_data
    prof = zeq_tools.profiles(r, d, {'loader': d.path_weights, 'crossing prob.': W_eq})   # r: q per frame
    display(zeq_tools.barrier_table(prof))
    zeq_tools.plot_profiles(prof, title='...')

From the one-step increments along the pieces (steps across pieces left out): drift and D per bin of a
coordinate, Z_eq = int drift / D and F = -Z_eq + ln D (the zero-flux condition). For the true committor the
drift is 0, so Z_eq(q) = 0 and F(q) = ln D(q) + const. Error bands: bootstrap over paths (Poisson(1) weight per
group_traj, so the pieces of one path go together).

**Why reweight.** tis_data gives every ensemble the same total weight. That is fine for the committor (its
equation holds frame by frame), but Z_eq and F average the increments over all frames at a given value of the
coordinate, and those frames must be spread as in equilibrium. In equilibrium the pieces of an ensemble cut at
interface lambda_i are rarer than those cut at lambda_0 by the crossing probability P_A(lambda_i).
`equilibrium_weights` puts that factor in (forward and mirrored pieces alike, so the data need no reloading).
Curved channel with the exact committor (barrier along y 3.73 kT): loader weights 3.69, but 1.4 kT too high
at the A end; crossing-probability weights 4.04, A end right. What remains: A-side TIS samples rho_eq (1 - q),
not rho_eq, so the profiles are still somewhat off toward B.
"""
import numpy as np

try:
    import cupy as xp
except ImportError:                                     # CPU fallback
    xp = np


def _np(a):
    return a.get() if hasattr(a, 'get') else np.asarray(a)


# ------------------------------------------------------------------------------------------------
# weights
# ------------------------------------------------------------------------------------------------
def cut_interface(d, interfaces):
    """Per frame: the index of the interface its piece was cut at (the middle interface M of its ensemble).
    From the loader's d.ens_traj when present; otherwise (data loaded before ens_traj existed) the interface
    closest to the first weighted frame of the piece, which lies just past M."""
    if getattr(d, 'ens_traj', None) is not None:
        return np.maximum(d.ens_traj - 1, 0)             # ensemble column e >= 1 is cut at interface e - 1
    first = {}
    for k in np.flatnonzero(np.asarray(d.path_weights) > 0):   # first weighted frame of every piece
        first.setdefault(int(d.i_traj[k]), k)
    pieces = np.array(sorted(first))
    lam0 = np.asarray(d.lam)[[first[p] for p in pieces]]
    idx = np.abs(lam0[:, None] - np.asarray(interfaces)[None, :]).argmin(1)
    per_piece = np.zeros(int(d.i_traj.max()) + 1, int)
    per_piece[pieces] = idx
    return per_piece[d.i_traj]


def equilibrium_weights(d, tis_dir, burn_in_fraction=0.1, data_file=None, toml_file=None):
    """Frame weights for Z_eq / F: the pieces of each ensemble are rescaled so that their summed path weight is
    P_A(M), the crossing probability of the interface they were cut at (inftools' iSTAR analysis of the run).
    The sum is over pieces, not frames: a long piece keeps its extra frames. Mean 1 over the weighted frames.
    data_file / toml_file: the path table and its toml (default infretis_data.txt / infretis.toml in tis_dir;
    for infinit: combo_N.txt / combo_N.toml)."""
    import infretis_data
    pcross = infretis_data.crossing_probabilities(tis_dir, burn_in_fraction, data_file=data_file, toml_file=toml_file)
    interfaces = infretis_data.read_settings(tis_dir, toml_file)['interfaces']
    cut = cut_interface(d, interfaces)
    w = np.asarray(d.path_weights, float)
    piece_w = np.zeros(int(d.i_traj.max()) + 1)
    np.maximum.at(piece_w, d.i_traj, w)                 # the weight of every piece (its history frames have 0)
    piece_cut = np.zeros(len(piece_w), int)
    piece_cut[d.i_traj] = cut
    scale = np.zeros(len(pcross))
    for k in np.unique(piece_cut):
        total = piece_w[piece_cut == k].sum()
        if total > 0:
            scale[k] = pcross[k] / total
    out = w * scale[cut]
    return out / out[w > 0].mean()


# ------------------------------------------------------------------------------------------------
# Z_eq and F
# ------------------------------------------------------------------------------------------------
def comp_zeq(r, i_traj, w, edges, min_count=20):
    """From the one-step increments of r inside the pieces (weights w; steps that start outside the edges are
    left out): drift and D per bin, Z_eq = int drift / D dr and F = -Z_eq + ln D (min 0). Bins with fewer than
    min_count steps (counted, not weighted: the weights of different ensembles differ by orders of magnitude)
    give nan."""
    r = xp.asarray(r, dtype=float)
    e = xp.asarray(edges, dtype=float)
    nb = len(edges) - 1
    dr = r[1:] - r[:-1]
    b = xp.searchsorted(e, r, side='right')[:-1] - 1
    i = xp.asarray(i_traj)
    use = (i[1:] == i[:-1]) & (b >= 0) & (b < nb) & (xp.asarray(w)[:-1] > 0)
    ww = xp.asarray(w, dtype=float)[:-1] * use
    b = xp.clip(b, 0, nb - 1)
    n = xp.bincount(b, weights=ww, minlength=nb)
    s1 = xp.bincount(b, weights=ww * dr, minlength=nb)
    s2 = xp.bincount(b, weights=ww * dr ** 2, minlength=nb)
    m = xp.bincount(b, weights=use.astype(float), minlength=nb) >= min_count
    ns = xp.where(m, n, 1.0)
    drift = s1 / ns
    D = xp.where(m, (s2 / ns - drift ** 2) / 2, xp.nan)
    zeq = xp.where(m, xp.cumsum(xp.where(m, drift / D, 0.0)) * (e[1] - e[0]), xp.nan)
    F = -zeq + xp.log(D)
    F = F - xp.nanmin(F)
    return dict(mid=_np(0.5 * (e[1:] + e[:-1])), zeq=_np(zeq), D=_np(D), F=_np(F))


def bootstrap_zeq(r, i_traj, w, group_traj, edges, n_boot=100, seed=0, min_count=20):
    """comp_zeq on all data, plus n_boot replicates with a Poisson(1) weight per path (group_traj: the pieces of
    a path go together). Adds 'zeq_boot', 'F_boot' (n_boot x bins) and the barrier max F with its 95% interval."""
    res = comp_zeq(r, i_traj, w, edges, min_count)
    _, inv = np.unique(np.asarray(group_traj), return_inverse=True)
    rng = np.random.default_rng(seed)
    w = np.asarray(w, float)
    Z, F = [], []
    for _ in range(n_boot):
        rb = comp_zeq(r, i_traj, w * rng.poisson(1.0, inv.max() + 1)[inv], edges, min_count)
        Z.append(rb['zeq'])
        F.append(rb['F'])
    res['zeq_boot'], res['F_boot'] = np.array(Z), np.array(F)
    top = np.nanmax(res['F_boot'], axis=1)
    res['barrier'] = (float(np.nanmax(res['F'])), float(np.percentile(top, 2.5)), float(np.percentile(top, 97.5)))
    return res


def plot_band(ax, res, key, label, color=None):
    """res[key] ('F' or 'zeq') against the bin centres, with its 95% bootstrap band."""
    line, = ax.plot(res['mid'], res[key], color=color, label=label)
    boot = res[key + '_boot']
    ax.fill_between(res['mid'], np.nanpercentile(boot, 2.5, axis=0), np.nanpercentile(boot, 97.5, axis=0),
                    color=line.get_color(), alpha=0.2)


# ------------------------------------------------------------------------------------------------
# one call per fit: profiles along q, q_n and lambda for several weightings, a table and a figure
# ------------------------------------------------------------------------------------------------
def natural_coordinate(r, d, w, dt=1.0):
    """q_n of r (optimalrcs.plots.transform_q2qn, D = 1), scaled to [0, 1]."""
    import cupy as cp
    import optimalrcs
    qn = optimalrcs.plots.transform_q2qn(cp.asarray(r), i_traj=cp.asarray(d.i_traj), t_traj=cp.asarray(d.t_traj),
                                        w_traj=cp.asarray(w), dt_sim=dt)
    qn = np.asarray(qn, float)
    return (qn - qn.min()) / (qn.max() - qn.min())


def profiles(r, d, weightings, nbins=60, n_boot=100):
    """For every weighting (name -> frame weights): bootstrap Z_eq and F along q (= r), q_n and lambda.
    q and q_n are binned on [0, 1], lambda between its lowest and highest value outside A and B.
    Returns {weighting: {'q': res, 'qn': res, 'lam': res}} (res from bootstrap_zeq; res['x'] holds the
    coordinate per frame)."""
    free = ~(d.boundary0 | d.boundary1)
    edges = {'q': np.linspace(0, 1, nbins + 1), 'qn': np.linspace(0, 1, nbins + 1),
             'lam': np.linspace(d.lam[free].min(), d.lam[free].max(), nbins + 1)}
    out = {}
    for name, w in weightings.items():
        coords = {'q': np.asarray(r, float), 'qn': natural_coordinate(r, d, w), 'lam': np.asarray(d.lam, float)}
        out[name] = {}
        for c, x in coords.items():
            out[name][c] = bootstrap_zeq(x, d.i_traj, w, d.group_traj, edges[c], n_boot=n_boot)
            out[name][c]['x'] = x
    return out


def barrier_table(prof):
    """max F with its 95% bootstrap interval, per weighting (rows) and coordinate (columns)."""
    import pandas as pd
    rows = {name: {f'F({c})': '%.2f [%.2f, %.2f]' % p[c]['barrier'] for c in ('q', 'qn', 'lam')}
            for name, p in prof.items()}
    return pd.DataFrame(rows).T


def plot_profiles(prof, title='', lam_label='$\\lambda$', ref=None):
    """Z_eq(q) and F along q, q_n and lambda, one curve per weighting with its 95% band.
    ref: optional {'q' | 'qn' | 'lam': F per bin} drawn dashed (an exact reference on the same bins)."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 4, figsize=(20, 3.8))
    for name, p in prof.items():
        plot_band(axes[0], p['q'], 'zeq', name)
        for ax, c in zip(axes[1:], ('q', 'qn', 'lam')):
            plot_band(ax, p[c], 'F', f'{name}: {p[c]["barrier"][0]:.2f}')
    p0 = next(iter(prof.values()))
    for ax, c in zip(axes[1:], ('q', 'qn', 'lam')):
        if ref is not None and c in ref:
            ax.plot(p0[c]['mid'], ref[c], 'k--', label=f'exact: {np.nanmax(ref[c]):.2f}')
    axes[0].axhline(0, color='k', lw=0.8)
    axes[0].set(xlabel='$q$', ylabel='$Z_{eq}(q)$', title='$Z_{eq}(q)$ (0 for the true committor)')
    for ax, (c, xl) in zip(axes[1:], (('q', '$q$'), ('qn', '$q_n$ (scaled to [0, 1])'), ('lam', lam_label))):
        ax.set(xlabel=xl, ylabel='$F$ ($k_BT$)', title=f'$F$ along {xl}')
        ax.legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    return fig

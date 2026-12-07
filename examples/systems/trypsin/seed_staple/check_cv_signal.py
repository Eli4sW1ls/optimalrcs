"""Which recorded CVs predict the local outcome of a staple window beyond lambda? (run in new2026/infinit/)

For each window (L, M, R) of the seed_staple set: every crossing of M (either direction) in the unique A-started
infinit paths, after the path first reached its highest possible ensemble interface (as check_plocs.py), labelled
1 if the path then reaches R before L. Features at the crossing frame: dlam = lambda_t - lambda_{t-1} (velocity
proxy) and the 20 scalar OP_npneq CVs. Reported: single-feature AUC (in sample) and the AUC of an L2 logistic
regression on all features, 5-fold cross-validated with folds by path. AUC ~0.5 = no information beyond
lambda = M; the gap between the CV-AUC and 1 is what the pool is missing (plus noise from the dynamics)."""
import glob, sys
import numpy as np
try:
    import tomllib
except ImportError:
    import tomli as tomllib

toml = sys.argv[1] if len(sys.argv) > 1 else "../seed_staple/infretis.toml"
lv = np.array(tomllib.load(open(toml, "rb"))["simulation"]["interfaces"], float)
NAMES = ['cos_angle', 'rel_x', 'rel_y', 'rel_z', 'n_hbonds', 'd_salt', 'd_amN_OD', 'cos_tilt', 'w_site', 'w_mouth',
         'w_bridge', 'w_amidine', 'w_lig', 'rmsd_L1', 'rmsd_L2', 'rmsd_L3', 'rmsd_LL', 'd_L1_L2', 'd_L2_L3', 'd_L1_L3']
union = set()
for f in glob.glob("infretis_data_*.txt"):
    h = open(f).readline()
    if h.startswith("#intf:"):
        union |= {float(x) for x in h[6:].split(",")}
union = np.array(sorted(x for x in union if x < 15.0))

paths, seen = [], set()
for f in glob.glob("load/*/order.txt"):
    try:
        lam = np.loadtxt(f, usecols=1, comments="#", ndmin=1)
    except Exception:
        continue
    if lam.size < 3 or lam[0] > lv[0] + 1e-9 or lam.max() < 2.0:
        continue
    key = (lam.size, round(float(lam.max()), 5), round(float(lam[lam.size // 2]), 5))
    if key in seen:
        continue
    seen.add(key)
    X = np.loadtxt(f, usecols=range(1, 22), comments="#", ndmin=2)
    paths.append(X)
print(f"{len(paths)} unique A-started paths with max >= 2")


def auc(s, y):
    r = np.argsort(np.argsort(s)) + 1.0
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1)


def logit_fit(X, y, l2=1.0, it=50):
    X = np.c_[np.ones(len(X)), X]; w = np.zeros(X.shape[1])
    for _ in range(it):
        p = 1 / (1 + np.exp(-X @ w)); g = X.T @ (p - y) + l2 * np.r_[0, w[1:]]
        H = (X * (p * (1 - p))[:, None]).T @ X + l2 * np.diag(np.r_[0, np.ones(len(w) - 1)])
        w -= np.linalg.solve(H, g)
    return w


rng = np.random.default_rng(0)
for i in range(2, len(lv) - 1):
    L, M, R = lv[i - 1], lv[i], lv[i + 1]
    F, Y, G = [], [], []
    for k, X in enumerate(paths):
        lam = X[:, 0]
        if lam.max() < M:
            continue
        top = union[union <= lam.max()].max()
        t0 = int(np.argmax(lam >= top))
        t = np.arange(1, len(lam))
        c = t[(((lam[:-1] < M) & (lam[1:] >= M)) | ((lam[:-1] >= M) & (lam[1:] < M))) & (t >= t0)]
        hitR = np.flatnonzero(lam >= R); hitL = np.flatnonzero(lam <= L)
        for s in c:
            iR = np.searchsorted(hitR, s); iL = np.searchsorted(hitL, s)
            r = hitR[iR] if iR < len(hitR) else None
            l = hitL[iL] if iL < len(hitL) else None
            if r is None and l is None:
                continue
            F.append(np.r_[lam[s] - lam[s - 1], X[s, 1:]]); Y.append(1.0 if (l is None or (r is not None and r < l)) else 0.0); G.append(k)
    F, Y, G = np.array(F), np.array(Y), np.array(G)
    if len(F) > 30000:
        j = rng.choice(len(F), 30000, replace=False); F, Y, G = F[j], Y[j], G[j]
    names = ['dlam'] + NAMES
    single = sorted(((abs(auc(F[:, j], Y) - 0.5) + 0.5, n) for j, n in enumerate(names)), reverse=True)
    Z = (F - F.mean(0)) / (F.std(0) + 1e-12)
    ug = np.unique(G); rng.shuffle(ug); fold = {g: n % 5 for n, g in enumerate(ug)}
    fo = np.array([fold[g] for g in G]); pred = np.zeros(len(Y)); pred_d = np.zeros(len(Y))
    for f in range(5):
        tr, te = fo != f, fo == f
        if te.sum() == 0 or Y[tr].min() == Y[tr].max():
            continue
        w = logit_fit(Z[tr], Y[tr]); pred[te] = np.c_[np.ones(te.sum()), Z[te]] @ w
        w = logit_fit(Z[tr][:, :1], Y[tr]); pred_d[te] = np.c_[np.ones(te.sum()), Z[te][:, :1]] @ w
    print(f"\n[{L:.2f} {M:.2f} {R:.2f}]  n {len(Y)}  paths {len(ug)}  P(R first) {Y.mean():.2f}  "
          f"CV-AUC dlam only {auc(pred_d, Y):.2f}  all {auc(pred, Y):.2f}")
    print("   " + "  ".join(f"{n} {a:.2f}" for a, n in single[:6]))

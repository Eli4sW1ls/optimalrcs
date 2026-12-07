"""Local crossing probabilities of the staple windows (L, M, R) = (l_{i-1}, l_i, l_{i+1}) from the infinit paths
(run in new2026/infinit/: python check_plocs.py [toml]).

p+ = P(reach R before L | crossed M upward), p- = P(reach L before R | crossed M downward), counted on the lambda
series of the unique A-started infinit paths. A TIS path in ensemble [k+] is conditioned on max >= l_k, which biases
the future of crossings made before the path first reached l_k. So only crossings after the path first reached
l_top are used, l_top = the highest interface of any infinit iteration that lies below the path's maximum (every
ensemble the path can be in has l_k <= l_top). Paths are counted once each (no MC weights); counts are correlated.
Also: p+ and p- for half the time resolution (every 2nd frame), to see what subcycles = 100 would change."""
import glob, sys
import numpy as np
try:
    import tomllib
except ImportError:
    import tomli as tomllib

toml = sys.argv[1] if len(sys.argv) > 1 else "../seed_staple/infretis.toml"
lv = np.array(tomllib.load(open(toml, "rb"))["simulation"]["interfaces"], float)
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
    if lam.size < 3 or lam[0] > lv[0] + 1e-9:
        continue
    key = (lam.size, round(float(lam.max()), 5), round(float(lam[lam.size // 2]), 5))
    if key in seen:
        continue
    seen.add(key)
    paths.append(lam)
print(f"{len(paths)} unique A-started paths; union of infinit interfaces: {len(union)} levels up to {union.max():.3f}")


def ploc(paths, L, M, R, stride=1):
    up = [0, 0]; dn = [0, 0]; npu = set(); npd = set()
    for k, lam0 in enumerate(paths):
        lam = lam0[::stride]
        mx = lam0.max()
        top = union[union <= mx].max() if np.any(union <= mx) else lv[0]
        t0 = int(np.argmax(lam >= top)) if np.any(lam >= top) else len(lam)
        t = np.arange(1, len(lam))
        cu = t[(lam[:-1] < M) & (lam[1:] >= M) & (t >= t0)]
        cd = t[(lam[:-1] >= M) & (lam[1:] < M) & (t >= t0)]
        hitR = np.flatnonzero(lam >= R); hitL = np.flatnonzero(lam <= L)
        for c, acc, ids, want in ((cu, up, npu, "R"), (cd, dn, npd, "L")):
            for s in c:
                iR = np.searchsorted(hitR, s); iL = np.searchsorted(hitL, s)
                r = hitR[iR] if iR < len(hitR) else None
                l = hitL[iL] if iL < len(hitL) else None
                if r is None and l is None:
                    continue
                first = "R" if l is None or (r is not None and r < l) else "L"
                acc[0] += 1; acc[1] += first == want; ids.add(k)
    return up, dn, len(npu), len(npd)


print(f"\n{'L':>6} {'M':>6} {'R':>6} | {'p+':>5} {'n+':>6} {'paths':>5} | {'p-':>5} {'n-':>6} {'paths':>5} | p+ p- at 0.2 ps")
for i in range(1, len(lv) - 1):
    L, M, R = lv[i - 1], lv[i], lv[i + 1]
    up, dn, a, b = ploc(paths, L, M, R)
    up2, dn2, _, _ = ploc(paths, L, M, R, stride=2)
    f = lambda x: x[1] / x[0] if x[0] else float("nan")
    print(f"{L:6.2f} {M:6.2f} {R:6.2f} | {f(up):5.2f} {up[0]:6d} {a:5d} | {f(dn):5.2f} {dn[0]:6d} {b:5d} | {f(up2):5.2f} {f(dn2):5.2f}")

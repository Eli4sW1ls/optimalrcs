"""Interface check for seed_staple/infretis.toml on the infinit paths (run in new2026/infinit/ on the workstation:
   python check_interfaces.py). Unique paths (infinit renumbers copies), A-started; P = P(max >= b | max >= a);
   gap/rms = spacing in RMS lambda steps per frame (0.135 A at 0.1 ps); bandwidth = median interfaces crossed by
   the full A-paths reaching a (not by staple paths, which are local)."""
import glob, os, sys
import numpy as np
D = "load"
paths, seen = {}, set()
for f in glob.glob(f"{D}/*/order.txt"):
    n = int(f.split("/")[-2])
    try:
        lam = np.loadtxt(f, usecols=1, comments="#", ndmin=1)
    except Exception:
        continue
    if lam.size < 3: continue
    key = (lam.size, round(float(lam.max()), 5), round(float(lam[len(lam)//2]), 5))
    if key in seen: continue
    seen.add(key)
    trr = len(glob.glob(f"{D}/{n}/accepted/*.trr"))
    paths[n] = (lam, trr)
print("unique paths", len(paths))
A = 1.0
for name, lv in [("infinit last", [1.0,1.097,1.214,1.301,1.389,1.469,1.55,1.651,1.726,1.791,1.854,1.935,1.99,2.04,2.109,2.178,2.22,2.281,2.353,2.44,2.563,2.677,2.781,2.887,2.981,3.108,3.243,3.621,4.061,15.0]),
                 ("draft", [1.0,1.25,1.55,1.85,2.15,2.45,2.75,3.05,3.35,3.7,4.06,4.5,4.9,5.3,5.7,6.2,6.8,7.5,8.3,9.3,10.5,12.0,15.0])]:
    print(f"\n## {name}: {len(lv)} interfaces, min gap {np.min(np.diff(lv)):.3f} (rms step 0.135/frame)")
    print(f"{'a':>6} {'b':>6} {'gap/rms':>7} {'n_a':>5} {'n_b':>5} {'P':>5} {'trr_a':>5}  med_len_A-start(max in [a,b))  bandwidth")
    for i,(a, b) in enumerate(zip(lv[:-1], lv[1:])):
        ok = [(l, t) for l, t in paths.values() if l[0] <= A + 1e-9]
        na = sum(1 for l, t in ok if l.max() >= a)
        nb = sum(1 for l, t in ok if l.max() >= b)
        ta = sum(1 for l, t in ok if l.max() >= a and t > 0)
        lens = [l.size for l, t in ok if a <= l.max() < b]
        # bandwidth: median number of interfaces crossed by paths of ensemble a (max>=a)
        bw = [np.sum(np.array(lv) <= l.max()) for l, t in ok if l.max() >= a]
        print(f"{a:6.3f} {b:6.3f} {(b-a)/0.135:7.2f} {na:5d} {nb:5d} {nb/max(na,1):5.2f} {ta:5d}  {np.median(lens) if lens else float('nan'):8.0f} (n={len(lens)})  {np.median(bw):.0f}")

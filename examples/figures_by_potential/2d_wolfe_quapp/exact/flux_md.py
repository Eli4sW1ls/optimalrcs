"""Brute-force flux out of A and P(lambda_i | lambda_A) on the 2D Euler-Maruyama chain of loop/exact_wq.py,
with a learned lambda (default loop_wq2 lambda_8): flux = exits from A (s <= 0 -> s > 0) per frame with A as the last
state; P = share of exits whose excursion reaches lambda >= lambda_i before s <= 0 again. Source of flux_md.json.
    python flux_md.py <walkers> <steps> <seed>   (prints one JSON line)"""
import sys, time, json
import numpy as np
sys.path.insert(0, '/mnt/0bf0c339-34bb-4500-a5fb-f3c2a863de29/DATA/OP_improvement/optimalrcs/examples/param_lambda')
from lambda_runtime import LambdaModel
from loop import wq

L = '/mnt/0bf0c339-34bb-4500-a5fb-f3c2a863de29/DATA/OP_improvement/optimalrcs/examples/figures_by_potential/_shared/param_lambda/op_loop/loop_wq2'
m = LambdaModel(L + '/models/lambda_8.npz')
I = np.array(json.load(open(L + '/freeze.json'))['interfaces'])
MU, SIG = 0.05 / 2.5, np.sqrt(2 * 1.0 * 0.05 / 2.5)
nw, nsteps, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
rng = np.random.default_rng(seed)
x0 = np.full(nw, wq.CA[0]); x1 = np.full(nw, wq.CA[1])
for _ in range(200):                                       # relax in A (counts nothing)
    f0, f1 = wq.force2(x0, x1)
    x0 += MU * f0 + SIG * rng.standard_normal(nw); x1 += MU * f1 + SIG * rng.standard_normal(nw)
    b = wq.state_cv(x0, x1) >= 1; x0[b], x1[b] = wq.CA
s = wq.state_cv(x0, x1)
inexc = s > 0                                              # walkers currently on an excursion (started before: ignore)
valid = np.zeros(nw, bool)                                 # excursion started during the counted run
lmax = np.full(nw, -np.inf); elen = np.zeros(nw)
n_exit = 0; frames = 0; reach = np.zeros(len(I)); n_end_a = 0; len_exc = 0.0; n_ab = 0
t0 = time.time()
for step in range(nsteps):
    f0, f1 = wq.force2(x0, x1)
    x0 += MU * f0 + SIG * rng.standard_normal(nw); x1 += MU * f1 + SIG * rng.standard_normal(nw)
    s_new = wq.state_cv(x0, x1)
    frames += nw
    ex = (s <= 0) & (s_new > 0)                            # an exit: a new excursion starts at this frame
    n_exit += ex.sum()
    inexc[ex] = True; valid[ex] = True; lmax[ex] = -np.inf; elen[ex] = 0
    o = np.flatnonzero(inexc & (s_new > 0) & (s_new < 1))
    if len(o):
        lam = m(np.c_[s_new[o], x0[o], x1[o]])
        lmax[o] = np.maximum(lmax[o], lam)
    elen[inexc] += 1
    back = inexc & (s_new <= 0)
    tob = inexc & (s_new >= 1)
    lmax[tob] = np.inf
    done = back | tob
    vd = done & valid
    if vd.any():
        reach += (lmax[vd][:, None] >= I[None, :]).sum(0)
        n_end_a += back[vd].sum(); len_exc += elen[vd].sum(); n_ab += tob[vd].sum()
    inexc[done] = False; valid[done] = False
    if tob.any():                                          # restart in A
        x0[tob], x1[tob] = wq.CA; s_new[tob] = wq.state_cv(x0[tob], x1[tob])
    s = s_new
n_done = n_end_a + n_ab
res = dict(walkers=nw, steps=nsteps, seed=seed, frames=float(frames), exits=int(n_exit), flux_per_frame=n_exit / frames,
           excursions_done=int(n_done), mean_exc_len=len_exc / n_done, n_ab=int(n_ab),
           P=[float(v / n_done) for v in reach], counts=[int(v) for v in reach], interfaces=I.tolist(),
           seconds=time.time() - t0)
print(json.dumps(res))

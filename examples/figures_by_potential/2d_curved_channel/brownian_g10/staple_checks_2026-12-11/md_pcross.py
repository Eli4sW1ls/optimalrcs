import numpy as np, sys
exec(open('md_staple.py').read().split("def stop_index")[0])
tot_exit = tot_hit = 0
for rep in range(4):
    Y, X = simulate()
    for w in range(W):
        y = Y[w]
        s = np.where(y <= A, 0, np.where(y >= B, 1, -1))
        k = np.flatnonzero(s >= 0)
        st = s[k]
        # A exits: frames after a frame in A that are outside A
        ex = np.flatnonzero((y[1:] > A) & (y[:-1] <= A)) + 1
        nxt = np.searchsorted(k, ex)                     # next frame in A or B
        ok = nxt < len(k)
        tot_exit += ok.sum()
        tot_hit += np.sum(st[nxt[ok]] == 1)
    print(f'after {rep + 1} runs: A exits {tot_exit}, reached B first {tot_hit}, P(B|A exit) = {tot_hit / tot_exit:.3e} '
          f'+- {np.sqrt(tot_hit) / tot_exit:.1e}', flush=True)

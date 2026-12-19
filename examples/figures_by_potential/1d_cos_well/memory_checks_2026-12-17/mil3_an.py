import numpy as np
L=np.array([0,0.1,0.3,0.5,0.7,0.9,1.0]); R=np.load('milestone_records_wide.npy')
c=R[:,0].astype(int); ab=R[:,1]>0; qa=R[:,2]; nx=R[:,3].astype(int); up=nx>c
for cc in range(1,6):
    m=c==cc; lo,hi=L[cc-1],L[cc+1]; Lc=L[cc]
    f=(qa-lo)/(hi-lo)                                  # martingale prediction from the arrival point
    print(f'\n--- level c={cc} q={Lc}  n={m.sum()}  (martingale pred. from q_arrival; observed P(up))')
    print(' all: below n=%d P=%.3f pred=%.3f | above n=%d P=%.3f pred=%.3f   (theory at q=L: %.3f)'%(
        (m&~ab).sum(),up[m&~ab].mean(),f[m&~ab].mean(),(m&ab).sum(),up[m&ab].mean(),f[m&ab].mean(),(Lc-lo)/(hi-lo)))
    # bins in q_arrival (common for both directions)
    edges=np.quantile(qa[m],np.linspace(0,1,9))
    print(' q_arr bin            | below: n  P(up)  | above: n  P(up)  | pooled pred')
    for a,b in zip(edges[:-1],edges[1:]):
        s=m&(qa>=a)&(qa<=b); sb=s&~ab; sa=s&ab
        fmt=lambda t:('%7d %6.3f'%(t.sum(),up[t].mean())) if t.sum()>30 else '      -      -'
        print(' %.4f-%.4f | %s | %s | %.3f'%(a,b,fmt(sb),fmt(sa),f[s].mean()))
    # residual direction effect after conditioning on arrival bin (pooled over 40 bins)
    e=np.quantile(qa[m],np.linspace(0,1,41)); d=[];w=[]
    for a,b in zip(e[:-1],e[1:]):
        s=m&(qa>=a)&(qa<=b); sb=s&~ab; sa=s&ab
        if sb.sum()>30 and sa.sum()>30: d.append(up[sb].mean()-up[sa].mean()); w.append(min(sb.sum(),sa.sum()))
    d=np.array(d);w=np.array(w)
    raw=up[m&~ab].mean()-up[m&ab].mean()
    print(' direction difference of P(up): raw %.3f ; within q_arr bins %.3f (from %d bins with both directions)'%(raw,(d*w).sum()/w.sum() if len(d) else float('nan'),len(d)))

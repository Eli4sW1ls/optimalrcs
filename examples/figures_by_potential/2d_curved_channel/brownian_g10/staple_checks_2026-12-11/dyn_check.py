import numpy as np
exec(open('rpe_toy.py').read().split("def main():")[0])
data_file, _ = short_run(300)
d = load(data_file)
EX = dict(np.load(f'{FIG}/2d_curved_channel/exact/q_exact_h0.0015.npz'))
mu, kT = float(EX['mu']), float(EX['kT'])
X = d.X_all
same = (np.diff(d.i_traj) == 0) & (d.path_weights[1:] > 0) & (d.path_weights[:-1] > 0)
fwd = same & ~d.mirrored_traj[1:]
dX = (X[1:] - X[:-1])[fwd]
F = np.asarray(lgv2d_tools.cc_force(X[:-1][fwd, 0], X[:-1][fwd, 1]))
F = F.T if F.shape[0] == 2 else F
print('force array shape', F.shape)
resid = dX - mu * F
print(f'reference: mu {mu}, kT {kT}: noise RMS per coordinate sqrt(2 mu kT) = {np.sqrt(2*mu*kT):.5f}')
print(f'data: step RMS (y, x) {np.sqrt((dX**2).mean(0))}, residual after mu*F {np.sqrt((resid**2).mean(0))}')
# least squares: dX = a * F + noise  -> a estimates the mobility the data used
a = np.sum(dX * F, 0) / np.sum(F * F, 0)
print(f'fitted mobility from drift (y, x): {a}  (reference {mu})')
print(f'implied kT from noise: {(np.sqrt(((dX - a*F)**2).mean(0)))**2 / (2*a)}')

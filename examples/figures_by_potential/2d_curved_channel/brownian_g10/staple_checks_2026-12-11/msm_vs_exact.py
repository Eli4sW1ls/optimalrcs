import sys
import numpy as np
exec(open('rpe_toy.py').read().split("def main():")[0])
n_rows = int(sys.argv[1])
data_file, _ = short_run(n_rows)
d = load(data_file)
z = np.load(f'results/{n_rows}_11.npz')
qe, wA = z['qe'], z['wA']
wr = calculate_infretis_weights(data_file, f'{RUN}/infretis.toml', nskip=0)
rA = staple_rpe(wr, h5_file=H5)
edges = np.linspace(LAMBDA_A, float(rA.interfaces[-2]), 15)
with OrderSource(h5_file=H5) as src:
    hA = rA.histogram(src, edges, cols=(0,))
m = wA > 0
s = np.histogram(d.lam[m], edges, weights=wA[m])[0]
qex = np.histogram(d.lam[m], edges, weights=(wA * qe)[m])[0] / np.maximum(s, 1e-300)
fits = {k[2:]: np.histogram(d.lam[m], edges, weights=(wA * z[k])[m])[0] / np.maximum(s, 1e-300) for k in z.files if k.startswith('r_')}
print(f'{n_rows} rows: A-side committor per lambda bin (A-side RPE weights)')
print('lambda    MSM   exact ' + ' '.join(f'{k:>10}' for k in fits))
for i in range(len(edges) - 1):
    print(f'{(edges[i]+edges[i+1])/2:.3f} {hA["committor"][i]:6.3f} {qex[i]:7.3f} ' + ' '.join(f'{v[i]:10.3f}' for v in fits.values()))

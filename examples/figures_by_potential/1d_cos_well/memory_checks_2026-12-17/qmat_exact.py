import importlib.util, numpy as np, contextlib, io
spec = importlib.util.spec_from_file_location('ma', '/mnt/0bf0c339-34bb-4500-a5fb-f3c2a863de29/DATA/APPTIS/tistools/scripts/infretis_memory_analysis.py')
ma = importlib.util.module_from_spec(spec); spec.loader.exec_module(ma)
np.set_printoptions(linewidth=220, precision=3, suppress=True)
R = '/mnt/0bf0c339-34bb-4500-a5fb-f3c2a863de29/DATA/OP_improvement/optimalrcs/examples/figures_by_potential/_shared/param_lambda/op_loop'
def get(d):
    n = sum(1 for l in open(d + '/infretis_data.txt') if l.strip() and not l.startswith('#'))
    with contextlib.redirect_stdout(io.StringIO()):
        wr = ma.calculate_infretis_weights(d + '/infretis_data.txt', d + '/infretis.toml', nskip=int(0.1 * n))
        w = ma.compute_weight_matrices_weights(wr)['weight_matrix_3d']
        q_k, q_tot = ma.memory_analysis(w, tr=False)
    return wr, q_tot
wr, qt = get(R + '/loop_well_lgv_exactq/production_exactq')
q, wt = qt
print('well exact-q: interfaces (lambda)', np.round(wr['interfaces'], 3).tolist())
qlev = [0, 0.003, 0.0161, 0.084, 0.241, 0.5157, 0.6528, 1.0]
exp = {k: (qlev[k-1] - qlev[k-2]) / (qlev[k] - qlev[k-2]) for k in range(2, 8)}
print('martingale expectation P(reach k before k-2 | at k-1), exact q, continuous crossings:', {k: round(v, 3) for k, v in exp.items()})
print('forward q(i,k) (rows i = start, cols k):'); print(q[:7, :8])
print('weights:'); print(wt[:7, :8].round(0))
print('backward q(i,k) i>k:'); print(np.where(np.tril(np.ones((8, 8)), -2) > 0, q, np.nan)[:, :6])
wr2, qt2 = get(R + '/loop_z_dp/production_exactq')
q2, wt2 = qt2; print('\nBrownian Z exact-q control: interfaces', np.round(wr2['interfaces'], 3).tolist()); print(q2[:7, :9]); print(wt2[:7, :9].round(0))

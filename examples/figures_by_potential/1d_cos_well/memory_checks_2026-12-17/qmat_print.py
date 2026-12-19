import importlib.util, numpy as np, contextlib, io, sys
spec = importlib.util.spec_from_file_location('ma', '/mnt/0bf0c339-34bb-4500-a5fb-f3c2a863de29/DATA/APPTIS/tistools/scripts/infretis_memory_analysis.py')
ma = importlib.util.module_from_spec(spec); spec.loader.exec_module(ma)
np.set_printoptions(linewidth=200, precision=3, suppress=True)
for r in ('loop_well_lgv/production', 'loop_well_lgv/production_seed', 'loop_cc/production'):
    d = f'/mnt/0bf0c339-34bb-4500-a5fb-f3c2a863de29/DATA/OP_improvement/optimalrcs/examples/figures_by_potential/_shared/param_lambda/op_loop/{r}'
    n = sum(1 for l in open(d + '/infretis_data.txt') if l.strip() and not l.startswith('#'))
    with contextlib.redirect_stdout(io.StringIO()):
        wr = ma.calculate_infretis_weights(d + '/infretis_data.txt', d + '/infretis.toml', nskip=int(0.1 * n))
        w = ma.compute_weight_matrices_weights(wr)['weight_matrix_3d']
        q_k, q_tot = ma.memory_analysis(w, tr=False)
    print(r, 'interfaces', np.round(wr['interfaces'], 3).tolist())
    print(' q(i,k) forward part, rows i = start, cols k = target (only i < k-1 matter for forward index)')
    print(q_tot[0][:6, :8]); print(' weights'); print(q_tot[1][:6, :8].round(0))

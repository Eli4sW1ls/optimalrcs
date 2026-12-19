import sys, importlib.util, numpy as np, contextlib, io
spec = importlib.util.spec_from_file_location('ma', '/mnt/0bf0c339-34bb-4500-a5fb-f3c2a863de29/DATA/APPTIS/tistools/scripts/infretis_memory_analysis.py')
ma = importlib.util.module_from_spec(spec); spec.loader.exec_module(ma)
from tistools import get_transition_probs_weights
L = '/mnt/0bf0c339-34bb-4500-a5fb-f3c2a863de29/DATA/OP_improvement/optimalrcs/examples/figures_by_potential/_shared/param_lambda/op_loop/loop_well_lgv'
for name, d, nskip in (('learned λ, 20k cycles', 'production', 789), ('seed λ, trimmed 20k', 'production_seed_20k', 1161), ('seed λ, full', 'production_seed', 5806)):
    with contextlib.redirect_stdout(io.StringIO()):
        wr = ma.calculate_infretis_weights(f'{L}/{d}/infretis_data.txt', f'{L}/{d}/infretis.toml', nskip=nskip)
        w = ma.compute_weight_matrices_weights(wr)['weight_matrix_3d']
        q_k, q_tot = ma.memory_analysis(w, tr=False)
    q, qw = q_tot[0], q_tot[1]
    iv = wr['interfaces']
    dq = ma.calculate_diffusive_reference(iv, q, qw)
    n = len(iv); ii, kk = np.indices((n, n))
    m = (abs(ii - kk) > 1) & np.isfinite(q) & np.isfinite(dq) & (qw > 5)
    eff = (q - dq)[m]; ratio = (q / np.where(dq > 0, dq, np.nan))[m]; wt = qw[m]
    print(f'{name:24s} n_int {n} cells {m.sum():3d}  mean|q-qdiff| {np.average(abs(eff), weights=wt):.3f} (unweighted {abs(eff).mean():.3f})  '
          f'median ratio {np.nanmedian(ratio):.2f}  geo-mean ratio {np.exp(np.nanmean(np.log(ratio))):.2f}  frac ratio>2 {np.nanmean(ratio>2):.2f}  max {np.nanmax(ratio):.1f}')

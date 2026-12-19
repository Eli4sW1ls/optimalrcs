import importlib.util, numpy as np, contextlib, io, os
spec = importlib.util.spec_from_file_location('ma', '/mnt/0bf0c339-34bb-4500-a5fb-f3c2a863de29/DATA/APPTIS/tistools/scripts/infretis_memory_analysis.py')
ma = importlib.util.module_from_spec(spec); spec.loader.exec_module(ma)
R = '/mnt/0bf0c339-34bb-4500-a5fb-f3c2a863de29/DATA/OP_improvement/optimalrcs/examples/figures_by_potential/_shared/param_lambda/op_loop'
runs = ['loop_well_lgv/production', 'loop_well_lgv/production_seed', 'loop_well_lgv_exactq/production_exactq', 'loop_well_lgv/production_seed_20k', 'loop_cc/production', 'loop_z_dp/production_exactq']
for r in runs:
    d = f'{R}/{r}'
    if not os.path.isfile(d + '/infretis_data.txt'): continue
    n = sum(1 for l in open(d + '/infretis_data.txt') if l.strip() and not l.startswith('#'))
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            wr = ma.calculate_infretis_weights(d + '/infretis_data.txt', d + '/infretis.toml', nskip=int(0.1 * n))
            w = ma.compute_weight_matrices_weights(wr)['weight_matrix_3d']
            q_k, q_tot = ma.memory_analysis(w, tr=False)
            mi = ma.calculate_memory_effect_index_corrected(q_tot[0], q_tot[1], verbose=False)
        f, b = mi['forward_variation'], mi['backward_variation']
        fmt = lambda a: ' '.join('  - ' if not np.isfinite(v) else f'{v:4.0f}' for v in a)
        print(f'{r:38s} n_int {len(wr["interfaces"]):2d} rows {n:6d}  fwd max {np.nanmax(f):5.0f} mean {np.nanmean(f):5.0f} | bwd max {np.nanmax(b):4.0f} mean {np.nanmean(b):4.0f}')
        if r.startswith('loop_well_lgv/production') and 'seed' not in r or r.endswith('exactq'):
            print('    fwd per k:', fmt(f)); print('    bwd per k:', fmt(b))
    except Exception as e:
        print(r, 'failed', type(e).__name__, str(e)[:100])

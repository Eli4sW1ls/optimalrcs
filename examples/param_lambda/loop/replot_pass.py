"""Redraw the interface figures of pass k from its fit.json (new interfaces) and the paths of its run so far:

    python -m loop.replot_pass <config> <k>

pass_<k>/interfaces_paths*.png, planes and diagnostics as the loop writes them after the pass (loop.plots.fig_pass),
with the previous pass's set as the dotted reference. For a pass that is still running: its partial run."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from loop import env  # noqa: F401,E402
from loop import controller, manifest, plots, pool as pool_mod  # noqa: E402


def main(cfg_name, k):
    cfg = controller.load_loop_config(cfg_name)
    fit = manifest.read(os.path.join(cfg['loop_dir'], f'pass_{k}', 'fit.json'))
    st = manifest.read(os.path.join(cfg['loop_dir'], 'state.json'))
    prev_rec = next((p for p in st['passes'] if p['k'] == k - 1), None)
    prev = (dict(model=prev_rec['model'], interfaces=prev_rec['interfaces'], label=f'pass {k - 1}') if prev_rec
            else dict(model=None, interfaces=None, label='infinit (pass 0)'))
    if prev['interfaces'] is None:
        from loop import passes
        prev['interfaces'] = passes.seed_interfaces(cfg)
    note = fit['placed'].get('note', f'dp placement, {len(fit["placed"]["interfaces"])} interfaces')
    figs = plots.fig_pass(cfg, pool_mod.Pool(cfg['loop_dir']), k, fit['model'], fit['placed']['interfaces'], note, prev)
    print('\n'.join(figs))


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]))

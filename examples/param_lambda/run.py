"""Command line of the parametric-order-parameter pipeline (see common.py for the steps).

    python run.py extract  <system>     frame cache from the staple run and its q_np
    python run.py fit-qnp  <system>     NPNEq fit of q_np with load_tis_data_cupy.py (systems without one)
    python run.py screen   <system>     M2 feature ranking
    python run.py fit      <system> [--only m1|m3] [--quick | --lean] [--fresh]
    python run.py evaluate <system>
    python run.py export   <system>
    python run.py report   [<system> ...]
    python run.py natural  <system>     D(q), natural-coordinate export, predicted path lengths, interface maps
    python run.py variants <system> [--variants loss_variants] [--seeds 0 1 2]   loss variants (lean sweep)
    python run.py embed    <system>     embedded system: base frames + extra coordinates (embed.py)
    python run.py fit-qnp-embedded <system>   NPNEq on the embedded CVs (labels of an embedded system)
    python run.py loop     <loop config>  the order-parameter learning loop (configs/loop_*.toml; loop/controller.py)

<system> is a config name in configs/ (z_br, cc_br, flat1d, bumps1d). Long steps go through systemd-run, e.g.
    systemd-run --user --unit=pl-z --collect -p MemoryMax=7G -p MemorySwapMax=0 \\
        /home/elias/anaconda3/envs/test/bin/python run.py extract z_br
"""
import argparse
import os
import subprocess
import sys
import time

import common


def cmd_extract(cfg, args):
    import data
    t0 = time.time()
    data.extract(cfg)
    f = data.Frames(cfg)
    common.say(f.summary())
    common.say(f'extract done in {time.time() - t0:.0f} s')


def cmd_fit_qnp(cfg, args):
    d = cfg['data']
    fig_dir = os.path.dirname(d['q_np'])
    os.makedirs(fig_dir, exist_ok=True)
    argv = [os.path.join(common.EXAMPLES, 'load_tis_data_cupy.py'), d['tis_dir']]
    argv += list(d['loader_args']) + list(d.get('qnp_fit_args', [])) + ['--figure-dir', fig_dir]
    # load_tis_data_cupy.py draws the CV of every iteration from np.random without a seed: seed it here.
    boot = (f'import sys, runpy, numpy, cupy; numpy.random.seed({cfg["seed"]}); cupy.random.seed({cfg["seed"]}); '
            f'sys.argv = {argv!r}; runpy.run_path(sys.argv[0], run_name="__main__")')
    common.say('seed', cfg['seed'], ':', ' '.join(argv))
    subprocess.run([sys.executable, '-u', '-c', boot], check=True, cwd=common.EXAMPLES)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command')
    p.add_argument('systems', nargs='*')
    p.add_argument('--only', choices=['m1', 'm3'])
    p.add_argument('--quick', action='store_true', help='small sweep for testing the pipeline')
    p.add_argument('--lean', action='store_true', help='fit: the short M3 sweep of [m3.lean] (a few minutes)')
    p.add_argument('--fresh', action='store_true', help='fit: start a new results list (default: skip runs done)')
    p.add_argument('--variants', default='loss_variants', help='variants: configs/<name>.toml')
    p.add_argument('--seeds', type=int, nargs='+', help='variants: training seeds (default: the config seed)')
    p.add_argument('--pass0-only', action='store_true', help='loop: run and ingest pass 0 only')
    p.add_argument('--max-passes', type=int, help='loop: stop after this many passes in this call')
    p.add_argument('--prompt', action='store_true',
                   help='loop: ask for the main inputs again (loop/inputs.py; asked by default only on a fresh loop)')
    p.add_argument('--no-prompt', action='store_true', help='loop: never ask; use <loop_dir>/inputs.toml or the config')
    p.add_argument('--production', action='store_true', help='loop: run the frozen production run and its rate analysis')
    p.add_argument('--production-name', help='loop --production: the production directory to run (default: production)')
    args = p.parse_args()
    commands = {'extract': cmd_extract, 'fit-qnp': cmd_fit_qnp,
                'variants': lambda cfg, a: __import__('variants').cmd_variants(cfg, a),
                'natural': lambda cfg, a: __import__('natural').cmd_natural(cfg, a),
                'embed': lambda cfg, a: __import__('embed').cmd_embed(cfg, a),
                'fit-qnp-embedded': lambda cfg, a: __import__('embed').cmd_fit_qnp_embedded(cfg, a)}
    if args.command == 'loop':
        from loop import controller
        for name in args.systems:
            controller.cmd_loop(controller.load_loop_config(name), args)
        return
    if args.command not in commands:
        import steps
        commands[args.command] = getattr(steps, 'cmd_' + args.command.replace('-', '_'))
    if args.command == 'report':
        commands['report'](args.systems or ['z_br', 'cc_br', 'flat1d', 'bumps1d'], args)
        return
    for name in args.systems:
        commands[args.command](common.load_config(name), args)


if __name__ == '__main__':
    main()

"""The main inputs of a loop, asked for when a loop starts fresh.

`python run.py loop <config>` on a new loop directory (no state.json, no pass_0, no inputs.toml) prompts for the settings in
`SPEC` (NPNEq teacher, infinit pass 0, infretis passes and production). Each prompt shows the value the config gives (or the
code default when the config has none); an empty answer keeps it. The answers are written to <loop_dir>/inputs.toml and
applied on top of the config whenever the loop's config is loaded (`apply_saved`, from controller.load_loop_config), so a
restart, resume or any tool that loads the loop config uses the same values without asking again. At every start the values
in effect are printed with their source. `--prompt` asks again (the defaults are then the saved answers), `--no-prompt`
never asks. Without a terminal (systemd-run, nohup) nothing is asked: the defaults are used and saved.

inputs.toml holds `[teacher]`, `[pass0]`, `[run]`, `[production]`, `[stop]` tables with the answered keys and a list `unset` of
"section.key" entries the user cleared ("none"); edit it by hand to change a setting of a running loop (it overrides the
config for these keys).
"""
import os
import sys

FILE = 'inputs.toml'

# (section, key, type, code default, help). type: int, float, ints (list of int), str, or a tuple of allowed strings.
# `optional`: "none" clears the key (the code then falls back to its own behaviour, given in the help).
SPEC = [
    ('teacher', 'history_lags', 'ints', [], 'loop histories: CVs at t - lag (frames) as extra teacher inputs; none = off'),
    ('teacher', 'history_delta_t', 'ints?', [0, 1], 'NPNEq library histories: delta_t values (frames) drawn per iteration (0 = the plain (r, y) pair); none = off'),
    ('teacher', 'history_type', 'str?', 'r(t-d),y(t-d)', "library history type, e.g. 'r(t-d),y(t-d)', 'y(t-d),r(t-d)' or 'y(t-d),y(t)'; none = library default"),
    ('teacher', 'history_shift_type', 'str?', 'r(t0)', "library history shift where t - d leaves the trajectory, e.g. 'r(t0)' (the first frame); none = library default"),
    ('teacher', 'seeds', 'int', 3, 'trial fits with different random streams before the final fit (1 = off)'),
    ('teacher', 'seed_iters', 'int', 1000, 'iterations of each trial fit; the best trial (max_z_zq_stopped) is continued for the rest of the budget'),
    ('teacher', 'gamma', 'float', 0.1, 'NPNEq regularization gamma'),
    ('teacher', 'ny', 'int', 6, 'polynomial degree of the NPNEq basis'),
    ('teacher', 'envelope', ('sigmoid', 'none'), 'sigmoid', 'basis envelope: sigmoid (library) or none (uniform)'),
    ('teacher', 'envelope_scale', 'float', 0.01, 'sigmoid envelope width (fraction of the range of r)'),
    ('teacher', 'envelope_warmup', 'int', 0, 'iterations without envelope before the sigmoid starts'),
    ('teacher', 'max_iter', 'int', 3000, 'NPNEq iterations (used when iters_per_cv is none)'),
    ('teacher', 'iters_per_cv', 'float?', None, 'iterations per input CV (overrides max_iter); none = use max_iter'),
    ('pass0', 'steps_first', 'int?', None, 'infinit: cycles of the first iteration; none = steps_per_iter'),
    ('pass0', 'steps_per_iter', 'int', 100, 'infinit: cycles per iteration'),
    ('pass0', 'max_iter', 'int', 40, 'infinit: maximum iterations'),
    ('pass0', 'n_b', 'int', 20, 'infinit: stop once this many paths reached B'),
    ('run', 'workers', 'int', 1, 'infretis workers (passes, pass 0 and production)'),
    ('run', 'cycles_per_ensemble', 'int?', None, 'cycles per pass per ensemble; none = cycles_per_pass'),
    ('run', 'cycles_per_pass', 'int', 1000, 'cycles per pass (when cycles_per_ensemble is none)'),
    ('stop', 'max_passes', 'int', 5, 'learning passes before the freeze'),
    ('stop', 'stability_min_n', 'int', 100, 'stability check: ignore committor slabs with fewer frames than this'),
    ('production', 'cycles', 'int', 10000, 'production run cycles'),
]


def _path(cfg):
    return os.path.join(cfg['loop_dir'], FILE)


def _read(path):
    import tomllib
    with open(path, 'rb') as f:
        return tomllib.load(f)


def apply_saved(cfg):
    """Apply <loop_dir>/inputs.toml (if any) on top of the loaded config. Returns the saved table or None."""
    p = _path(cfg)
    if not os.path.isfile(p):
        return None
    saved = _read(p)
    for sec, key, *_ in SPEC:
        if sec in saved and key in saved[sec]:
            cfg.setdefault(sec, {})[key] = saved[sec][key]
    for item in saved.get('unset', []):
        sec, key = item.split('.', 1)
        if (sec, key) == ('teacher', 'history_delta_t'):        # absent = the default histories: "none" = off
            cfg.setdefault(sec, {})[key] = []
        else:
            cfg.get(sec, {}).pop(key, None)
    return saved


def _fmt(v):
    if v is None:
        return 'none'
    if isinstance(v, list):
        return '[' + ', '.join(str(x) for x in v) + ']' if v else '[] (off)'
    return str(v)


def _parse(txt, typ):
    """The typed value of an answer; raises ValueError. Returns ('unset', None) for "none" on optional keys."""
    t = txt.strip()
    opt = isinstance(typ, str) and typ.endswith('?')
    base = typ[:-1] if opt else typ
    if t.lower() in ('none', '-', 'off') and (opt or base == 'ints'):
        return ('unset', None) if opt else ('set', [])
    if isinstance(base, tuple):
        if t.lower() not in base:
            raise ValueError(f'one of {", ".join(base)}')
        return ('set', t.lower())
    if base == 'int':
        return ('set', int(float(t)))
    if base == 'float':
        return ('set', float(t))
    if base == 'ints':
        s = t.strip('[]').replace(',', ' ').split()
        return ('set', [int(float(x)) for x in s])
    if base == 'str':
        return ('set', t.strip('"\''))
    raise ValueError(f'unknown type {typ}')


def _current(cfg, sec, key, default):
    """(value, source) of a key in the loaded config."""
    if key in cfg.get(sec, {}):
        return cfg[sec][key], 'config'
    return default, 'default'


def table(cfg, sources):
    rows = ['loop inputs (section.key = value  [source]):']
    for sec, key, typ, default, help_ in SPEC:
        v, src = _current(cfg, sec, key, default)
        rows.append(f'  {sec + "." + key:28s} = {_fmt(v):22s} [{sources.get((sec, key), src)}]  {help_}')
    return '\n'.join(rows)


def _prompt(cfg):
    """Ask every SPEC key on the terminal. Returns (answers {(sec, key): value}, cleared {(sec, key)}, sources)."""
    print('\nMain inputs of this loop. Enter keeps the value shown; "none" clears an optional one.\n', flush=True)
    answers, cleared, sources = {}, set(), {}
    for sec, key, typ, default, help_ in SPEC:
        v, src = _current(cfg, sec, key, default)
        sources[(sec, key)] = src
        allowed = f' ({"/".join(typ)})' if isinstance(typ, tuple) else ''
        for _ in range(3):
            try:
                txt = input(f'{sec}.{key}{allowed} - {help_}\n    [{_fmt(v)}, {src}]: ')
            except EOFError:
                txt = ''
            if not txt.strip():
                answers[(sec, key)] = v
                if v is None:
                    cleared.add((sec, key))
                break
            try:
                what, val = _parse(txt, typ)
            except ValueError as e:
                print(f'    not understood ({e}); try again', flush=True)
                continue
            if what == 'unset':
                cleared.add((sec, key))
                answers[(sec, key)] = None
            else:
                answers[(sec, key)] = val
            sources[(sec, key)] = 'entered'
            break
        else:
            answers[(sec, key)] = v
            print(f'    keeping {_fmt(v)}', flush=True)
    return answers, cleared, sources


def _write(cfg, answers, cleared):
    import tomli_w
    out = {}
    for (sec, key), v in answers.items():
        if (sec, key) in cleared or v is None:
            continue
        out.setdefault(sec, {})[key] = v
    out['unset'] = sorted(f'{s}.{k}' for s, k in cleared)
    with open(_path(cfg), 'wb') as f:
        tomli_w.dump(out, f)


def fresh(cfg):
    d = cfg['loop_dir']
    return not any(os.path.exists(os.path.join(d, x)) for x in ('state.json', 'pass_0', FILE))


def resolve(cfg, args=None, log=None):
    """At the start of `run.py loop`: prompt on a fresh loop (or with --prompt), save inputs.toml, apply it, and print
    the values in effect. Returns the cfg (changed in place)."""
    import common
    want = getattr(args, 'prompt', False)
    never = getattr(args, 'no_prompt', False)
    sources = {}
    if (fresh(cfg) or want) and not never:
        if sys.stdin.isatty():
            answers, cleared, sources = _prompt(cfg)
        else:
            cur = {(s, k): _current(cfg, s, k, d) for s, k, _, d, _ in SPEC}
            answers = {sk: v for sk, (v, _) in cur.items()}
            cleared = {sk for sk, v in answers.items() if v is None}
            sources = {sk: f'{src}, no terminal' for sk, (_, src) in cur.items()}
            common.say('inputs: no terminal, nothing asked: the config / default values are used and saved', log=log)
        _write(cfg, answers, cleared)
        apply_saved(cfg)
        common.say(f'inputs: saved to {_path(cfg)}', log=log)
    elif os.path.isfile(_path(cfg)):
        saved = _read(_path(cfg))
        sources = {(s, k): FILE for s, k, *_ in SPEC if k in saved.get(s, {})}
        sources.update({tuple(x.split('.', 1)): FILE + ' (none)' for x in saved.get('unset', [])})
    common.say(table(cfg, sources), log=log)
    return cfg

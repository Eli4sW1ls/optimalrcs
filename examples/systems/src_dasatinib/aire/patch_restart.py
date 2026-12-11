#!/usr/bin/env python3
"""Carry fixed settings from infretis.toml into restart.toml (infretis resumes from restart.toml's own copy).

    python patch_restart.py infretis.toml restart.toml

Copies [runner], [engine], [orderparameter], [output], simulation.tis_set and simulation.steps; keeps the run
state ([current], the interfaces, the ensembles). Refuses if the interfaces differ (that is a new run, not a fix).
If the number of workers changed, current.wsubcycles is resized."""
import shutil
import sys

import tomli_w

try:
    import tomllib
except ImportError:                                     # pragma: no cover
    import tomli as tomllib

src, dst = sys.argv[1], sys.argv[2]
with open(src, 'rb') as f:
    a = tomllib.load(f)
with open(dst, 'rb') as f:
    b = tomllib.load(f)
if [float(x) for x in a['simulation']['interfaces']] != [float(x) for x in b['simulation']['interfaces']]:
    sys.exit('patch_restart: the interfaces differ between the two files; not patching')
for sec in ('runner', 'engine', 'orderparameter', 'output'):
    if sec in a:
        b[sec] = a[sec]
b['simulation']['tis_set'] = a['simulation']['tis_set']
b['simulation']['steps'] = a['simulation']['steps']
n = int(b['runner']['workers'])
cur = b.get('current', {})
if 'wsubcycles' in cur and len(cur['wsubcycles']) != n:
    cur['wsubcycles'] = (list(cur['wsubcycles']) + [0] * n)[:n]
shutil.copy2(dst, dst + '.before_patch')
with open(dst, 'wb') as f:
    tomli_w.dump(b, f)
print(f'patch_restart: {dst} updated from {src} (old copy: {dst}.before_patch)')

"""Plain-language overview of a pass's checks, warnings and stop decision for the loop log.

The checks of the loop report terse tuples, e.g. ('p_fw_low', 18, 0.0053) or ('duration', 12, 6657.2); this module says what
each one means, what limit it was held against and what the loop does about it, and gathers the WARNING lines of a pass
and the reasons a loop continues. Pure formatting: nothing here changes a decision.
"""
import re

import numpy as np

# kind -> (what is measured, what it means / what happens next)
FAILURES = {
    'p_fw_low': ('forward local probability of window {e}',
                 'of the paths that cross the middle interface of ensemble {e} upward, only {v:.3g} reach the next interface '
                 'before falling back (limit {lim}): the window is too wide, so few paths complete. The next pass places an '
                 'interface inside it.'),
    'p_bw_low': ('backward local probability of window {e}',
                 'of the paths that cross the middle interface of ensemble {e} downward, only {v:.3g} reach the previous '
                 'interface before turning back (limit {lim}): the window is too wide in the downhill direction.'),
    'duration': ('move duration of ensemble {e}',
                 'the 90% quantile of the time to leave the window of ensemble {e} is {v:.0f} frames, above the limit {lim} '
                 '({fac} x the duration budget {bud}): moves there are too long, typically a metastable region (trap). '
                 'The next pass splits the window.'),
    'empty_region': ('empty shooting regions of ensemble {e}',
                     '{pct:.0f}% of the accepted paths of ensemble {e} have no valid shooting point (limit {lim}): infretis '
                     'rejects those moves, so cycles are wasted. A narrower or shifted window helps.'),
    'region_frames': ('shooting-region frames of ensemble {e}',
                      'ensemble {e} has very few frames in its shooting region ({v:.3g}): few distinct shooting points.'),
    'gap': ('interface gap {e}', 'the gap between interfaces {e} and {e1} is below the spacing rule ({v:.3g} typical steps): paths '
                                 'jump over or turn after one frame.'),
    'gap_a': ('first gap', 'the first interface is too close to state A for the typical step of lambda ({v:.3g}).'),
    'gap_b': ('last gap', 'the last interface is too close to state B for the typical step of lambda ({v:.3g}).'),
    'bandwidth': ('path bandwidth', 'paths span up to {v:.3g} ensembles; above 10 infretis can no longer use the exact permanent '
                                    '(infinite swap).'),
    'frame_spacing': ('frame spacing', '{e} stored trajectory files have a time between frames ({v:.4g}) that differs from the '
                                       'configured one: durations and rates would be mis-scaled.'),
    'accepted_paths_with_empty_shooting_region': ('empty shooting regions', '{v:.0f} accepted paths have no shooting region.'),
}
# reported only (not failures): kind -> meaning
NOTES = {
    'skip_up': 'upward crossings that jump over the next interface (efficiency loss, not an error)',
    'skip_dn': 'downward crossings that jump over the next interface',
    'skip2_up': 'upward crossings that jump over the next two interfaces',
    'skip2_dn': 'downward crossings that jump over the next two interfaces',
    'gap_low': 'gap between interfaces small compared with the local step of lambda',
    'dist_a': 'distance of the first interface to A in typical steps (small = paths enter A in one frame)',
    'dist_b': 'distance of the last interface to B in typical steps',
    'single_step_turns': 'share of turns that happen one frame after a crossing',
    'region_frames': 'few frames in the shooting region',
    'empty_region': 'paths without a shooting point',
    'gap': 'interface gap', 'bandwidth': 'path bandwidth', 'gap_a': 'first gap', 'gap_b': 'last gap',
}
WARNINGS = [
    (r'figure failed', 'a diagnostic figure could not be drawn; fits, placement and run are not affected.'),
    (r'shooting-region frames failed', 'the per-ensemble shooting-region report could not be computed; reporting only.'),
    (r'fewer than \d+ accepted paths in ensembles', 'too few accepted paths in these ensembles: their estimates (local p, '
                                                    'weights) are noisy. Extend the run or accept the noise.'),
    (r'max_cycles .* reached|hard path stop .* reached', 'the pass was stopped by its cycle cap before every ensemble had enough '
                                                         'accepted paths.'),
    (r'placed set still fails', 'the interface set of this pass does not pass the spacing rules on the stored paths; it is used '
                                'anyway and the re-check of the run will show whether it matters.'),
    (r'move durations: long moves not read', 'unfinished long moves could not be read, so the duration check only sees accepted '
                                             'paths.'),
]


def _where(e):
    return f'ensemble {e}' if e is not None else ''


def describe(item, ic):
    """One sentence for a failure tuple (kind, index, value) of a re-check."""
    kind, e, v = item[0], int(item[1]), float(item[2])
    title, text = FAILURES.get(kind, (kind, 'check failed (no description).'))
    pmin = ic.get('place_p_min', ic.get('p_min', 0.1))
    bud = float(ic.get('duration_budget', 0) or 0)
    fac = float(ic.get('duration_check_factor', 2.0))
    lim = {'p_fw_low': f'{float(ic.get("p_min", 0.1)):g}', 'p_bw_low': f'{float(ic.get("p_min", 0.1)):g}',
           'duration': f'{bud * fac:g} frames', 'empty_region': f'{float(ic.get("max_empty", ic.get("eps", 0.01))):.0%}'}.get(kind, '?')
    try:
        body = text.format(e=e, e1=e + 1, v=v, pct=100 * v, lim=lim, fac=f'{fac:g}', bud=f'{bud:g}', pmin=pmin)
    except (KeyError, ValueError):
        body = text
    return f'{kind} @ {title.format(e=e, e1=e + 1)}: {body}'


def failure_report(label, recheck, ic):
    """Lines: the failures of a re-check explained, the reported-only items grouped, and what follows from them."""
    fails = list(recheck.get('fails') or [])
    notes = list(recheck.get('notes') or [])
    lines = [f'{label} CHECK SUMMARY: ' + ('all checks passed.' if not fails else f'{len(fails)} failure(s) (hard checks on the '
                                                                                  f'pass\'s own paths):')]
    for f in fails:
        lines.append('   FAILURE  ' + describe(f, ic))
    if fails:
        lines.append('   meaning: failures do not stop the loop; they mean this pass\'s interface set was not good enough on its own '
                     'data. The loop keeps learning (the stop test will say "continue") and the next pass places its interfaces '
                     'from the new data.')
    if notes:
        by = {}
        for n in notes:
            by.setdefault(n[0], []).append(n)
        lines.append(f'   REPORTED ONLY ({len(notes)} items, not failures):')
        for kind, items in by.items():
            vals = ', '.join(f'{int(i[1])}: {float(i[2]):.3g}' for i in items[:6]) + (' ...' if len(items) > 6 else '')
            lines.append(f'      {kind} ({NOTES.get(kind, "informational")}) at {vals}')
    return lines


def warning_report(warnings):
    out = []
    for w in warnings:
        txt = re.sub(r'^WARNING:?\s*', '', w.strip())
        meaning = next((m for pat, m in WARNINGS if re.search(pat, txt)), 'see the message.')
        out.append(f'   WARNING  {txt[:240]}\n            -> {meaning}')
    return out


def stop_report(rows, n_pass, max_passes, md_steps=None, max_md_steps=None):
    """Lines for the stop test. rows: (name, ok, detail, meaning)."""
    bad = [r for r in rows if not r[1]]
    head = (f'stop test: ALL CRITERIA MET: the loop stops learning after pass {n_pass} and freezes.' if not bad else
            f'stop test: CONTINUE, {len(bad)} of {len(rows)} criteria not met after pass {n_pass}:')
    lines = [head]
    for name, ok, detail, meaning in rows:
        lines.append(f'   [{"ok" if ok else "NOT MET"}] {name}: {detail}' + ('' if ok else f'\n            -> {meaning}'))
    tail = f'   budget: pass {n_pass} of at most {max_passes}'
    if md_steps is not None and max_md_steps:
        tail += f', MD steps {md_steps:.3g} of at most {max_md_steps:.3g}'
    if bad:
        done = (max_passes and n_pass >= int(max_passes)) or (md_steps is not None and max_md_steps and md_steps >= max_md_steps)
        tail += (' -> BUDGET REACHED: the loop ends here and freezes the production set despite the unmet criteria' if done
                 else ' (the loop also ends when either budget is reached, whatever the criteria)')
    lines.append(tail)
    return lines

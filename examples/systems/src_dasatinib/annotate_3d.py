"""Draw the labels of render_3d.py onto its bare PyMOL renders, at a readable size, and crop.

    ~/anaconda3/envs/test/bin/python annotate_3d.py [figures] [--pt 15]

For every <figures>/raw/<name>.json (written by render_3d.py's finish()): the PNG is placed at 200 dpi, so a
2400 px wide image is 12 in, and labels are drawn at --pt points (default 15 pt = 42 px; titles 1.15x). Columns
('L'/'R') are right/left aligned at the column edge and pushed apart vertically, rows ('T'/'B') pushed apart
horizontally, both in pixels with the measured text extents; the leader line ends next to its text. The result is
cropped to the drawn content plus a margin and written to <figures>/<name>.png.
"""
import glob
import json
import os
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DPI = 200


def color(c, pal):
    if c in pal:
        return pal[c]
    if c.startswith('0x'):
        return '#' + c[2:]
    return c


def annotate(js, pt):
    m = json.load(open(js))
    img0 = np.asarray(Image.open(m['png']).convert('RGB'))
    P = int(0.3 * max(img0.shape[:2]))                      # white margin: labels may lie outside the render
    img = np.pad(img0, ((P, P), (P, P), (0, 0)), constant_values=255)
    H, W = img.shape[:2]
    sh = lambda p: None if p is None else [p[0] + P, p[1] + P]   # noqa: E731
    for lab in m['labels']:
        lab['pos'], lab['anchor'], lab['end'] = sh(lab['pos']), sh(lab['anchor']), sh(lab['end'])
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img, extent=(0, W, H, 0), interpolation='lanczos')
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis('off')
    pal = m['palette']
    r = fig.canvas.get_renderer()
    fpx = pt * DPI / 72.0                                   # font size in pixels
    texts = []
    for lab in m['labels']:
        big = lab['role'] == 'title'
        g = lab['group']
        ha = {'L': 'right', 'R': 'left'}.get(g, 'center')
        x, y = lab['pos']
        dx = {'L': -0.35, 'R': 0.35}.get(g, 0.0) * fpx       # gap between leader end and text
        t = ax.text(x + dx, y, lab['text'], fontsize=pt * (1.15 if big else 1.0), ha=ha, va='center',
                    color=color(lab['color'], pal), fontweight='bold' if not big else 'normal',
                    family='DejaVu Sans', zorder=5,
                    bbox=None if g else dict(facecolor='white', alpha=0.85, edgecolor='none', pad=2.5))
        texts.append((t, lab))
    fig.canvas.draw()

    def ext(t):
        bb = t.get_window_extent(renderer=r)                  # display coords (origin bottom-left)
        return bb.x0, H - bb.y1, bb.x1, H - bb.y0             # to image coords (origin top-left)

    # de-overlap columns (vertical) and rows (horizontal)
    for g in ('L', 'R'):
        col = sorted([tl for tl in texts if tl[1]['group'] == g], key=lambda tl: tl[0].get_position()[1])
        gap = 1.45 * fpx
        for i in range(1, len(col)):
            y_prev = col[i - 1][0].get_position()[1]
            x, y = col[i][0].get_position()
            if y < y_prev + gap:
                col[i][0].set_position((x, y_prev + gap))
    for g in ('T', 'B'):
        row = sorted([tl for tl in texts if tl[1]['group'] == g], key=lambda tl: tl[0].get_position()[0])
        for i in range(1, len(row)):
            x0p, _, x1p, _ = ext(row[i - 1][0])
            x0, _, x1, _ = ext(row[i][0])
            if x0 < x1p + 0.8 * fpx:
                xx, yy = row[i][0].get_position()
                row[i][0].set_position((xx + x1p + 0.8 * fpx - x0, yy))
        for t, lab in row:                                    # rows: text above (T) / below (B) the leader end
            xx, yy = t.get_position()
            t.set_va('bottom' if g == 'T' else 'top')
    fig.canvas.draw()
    # leader lines: anchor -> next to the text
    for t, lab in texts:
        if lab['anchor'] is None:
            continue
        ax0, ay0 = lab['anchor']
        x0, y0, x1, y1 = ext(t)
        g = lab['group']
        if g == 'L':
            ex, ey = x1 + 0.2 * fpx, (y0 + y1) / 2
        elif g == 'R':
            ex, ey = x0 - 0.2 * fpx, (y0 + y1) / 2
        elif g == 'T':
            ex, ey = (x0 + x1) / 2, y1 + 0.15 * fpx
        elif g == 'B':
            ex, ey = (x0 + x1) / 2, y0 - 0.15 * fpx
        else:                                                 # free label: towards the nearest text edge
            ex = min(max(ax0, x0), x1)
            ey = y1 + 0.15 * fpx if ay0 > y1 else (y0 - 0.15 * fpx if ay0 < y0 else (y0 + y1) / 2)
        ax.plot([ax0, ex], [ay0, ey], color='#52514e', lw=1.4, zorder=4, solid_capstyle='round')
        ax.plot([ax0], [ay0], 'o', ms=3.5, color='#52514e', zorder=4)
    # crop to content: non-white pixels of the render plus all text boxes
    nonwhite = np.nonzero((img < 245).any(2))
    ys, xs = nonwhite
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    for t, _ in texts:
        a, b, c, d = ext(t)
        x0, y0, x1, y1 = min(x0, a), min(y0, b), max(x1, c), max(y1, d)
    pad = 0.8 * fpx
    x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
    tmp = m['out'] + '.tmp.png'
    fig.savefig(tmp, dpi=DPI, facecolor='white')
    plt.close(fig)
    im = Image.open(tmp).convert('RGB')
    sx, sy = im.size[0] / W, im.size[1] / H
    im.crop((int(x0 * sx), int(y0 * sy), int(x1 * sx), int(y1 * sy))).save(m['out'])
    os.remove(tmp)
    print(f"wrote {m['out']} ({int((x1 - x0) * sx)} x {int((y1 - y0) * sy)} px, labels {pt} pt = {fpx:.0f} px)")


if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if not x.startswith('--')]
    pt = float(sys.argv[sys.argv.index('--pt') + 1]) if '--pt' in sys.argv else 15.0
    if '--pt' in sys.argv:
        a = [x for x in a if x != str(sys.argv[sys.argv.index('--pt') + 1])]
    out = a[0] if a else os.path.join(HERE, 'figures')
    for js in sorted(glob.glob(os.path.join(out, 'raw', '*.json'))):
        annotate(js, pt)

"""Figures of the LJ nucleation system: 3D renders of states A and B, and n_c in A (liquid) and on the way to B.

  python plot_states.py --renders <dir with A_full.tga ...> [--out figures]

Inputs:  runs/liquid/cvs_prod.txt (liquid_stats.py), runs/vmd/seed.cv (vmd_prep.py on runs/seed/grow.trr),
         renders made with view_nucleation.vmd (see README "Figures").
Writes:  <out>/lj_3d_states.png, <out>/lj_states_nc.png
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
INK, INK2, GRID = '#1a1a19', '#52514e', '#e4e3df'
BLUE, RED, AQUA, ORANGE = '#2a78d6', '#e34948', '#1baf7a', '#eda100'
LAM_A, LAM_B, NC_STAR = 30, 1000, 220
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False})


def renders(rdir, out):
    panels = [('A_full', 'A: supercooled liquid (n$_c$ = 14)'), ('A_slab', 'A: 1 nm slab through the largest cluster'),
              ('B_full', 'B side: nucleus n$_c$ = 460 (t = 80 ps)'), ('B_slab', 'B side: 1 nm slab, core + interface'),
              ('B_nuc', 'B side: nucleus only (fcc / hcp)'), ('C_full', 'after B: box crystallised (t = 300 ps)')]
    fig, axs = plt.subplots(2, 3, figsize=(11, 7.6))
    for ax, (name, title) in zip(axs.ravel(), panels):
        ax.imshow(Image.open(os.path.join(rdir, name + '.tga')).convert('RGB').crop((90, 90, 1010, 1010)))
        ax.set_title(title, color=INK, fontsize=10)
        ax.axis('off')
    handles = [plt.Line2D([], [], marker='o', ls='', ms=9, color=c, label=l)
               for c, l in ((BLUE, 'nucleus, fcc-like ($\\bar w_4$ < 0)'), (RED, 'nucleus, hcp-like ($\\bar w_4$ ≥ 0)'),
                            (AQUA, 'shell (interface, < 0.5 nm from nucleus)'),
                            (ORANGE, 'other crystal-like atoms (embryos)'), ('#b8b8b3', 'liquid'))]
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, fontsize=9)
    fig.suptitle('LJ argon, 2916 atoms, 67 K, 250 bar: classes from lj_orderp.py (ten Wolde n$_c$, '
                 'Lechner–Dellago $\\bar w_4$)', color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.savefig(os.path.join(out, 'lj_3d_states.png'), dpi=150)
    plt.close(fig)


def curves(out):
    X = np.loadtxt(os.path.join(HERE, 'runs/liquid/cvs_prod.txt'))
    names = open(os.path.join(HERE, 'runs/liquid/cvs_prod.txt')).readline().lstrip('# ').split()
    t, nc = X[:, 0] / 1000, X[:, names.index('n_c')]
    G = np.loadtxt(os.path.join(HERE, 'runs/vmd/seed.cv'))
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.5), gridspec_kw=dict(width_ratios=[2.2, 1, 1.6]))
    ax = axs[0]
    ax.plot(t, nc, color=BLUE, lw=0.6)
    ax.axhline(LAM_A, color=INK2, ls='--', lw=1)
    ax.text(1.01, LAM_A, f'λ$_A$ = {LAM_A}', transform=ax.get_yaxis_transform(), ha='left', va='center',
            color=INK2)
    ax.set(xlabel='t (ns)', ylabel='n$_c$ (largest cluster)', title='State A: unbiased NPT liquid, frames every 1 ps')
    ax = axs[1]
    bins = np.arange(-0.5, nc.max() + 1.5)
    ax.hist(nc, bins=bins, color=BLUE, edgecolor='white', linewidth=0.3)
    ax.axvline(LAM_A, color=INK2, ls='--', lw=1)
    ax.set_yscale('log')
    ax.set(xlabel='n$_c$', ylabel='frames (log)', title='n$_c$ distribution in A')
    ax.text(LAM_A + 2, 400, f'P(n$_c$ > {LAM_A})\n= {np.mean(nc > LAM_A):.3f}', color=INK2, va='top')
    ax = axs[2]
    ax.plot(G[:, 0], G[:, 1], color=BLUE, lw=2, marker='o', ms=3)
    for y, lab in ((NC_STAR, f'n$_c^*$ = {NC_STAR} (paper)'), (LAM_B, f'λ$_B$ = {LAM_B}')):
        ax.axhline(y, color=INK2, ls='--', lw=1)
        ax.text(G[-1, 0], y * 1.08, lab, ha='right', va='bottom', color=INK2)
    ax.set_yscale('log')
    ax.set_yticks([200, 300, 500, 1000, 2000, 3000])
    ax.yaxis.set_major_formatter(plt.ScalarFormatter())
    ax.yaxis.set_minor_formatter(plt.NullFormatter())
    ax.set(xlabel='t (ps)', ylabel='n$_c$ (log)', title='Towards B: 350-atom fcc seed, unbiased NPT')
    for a in axs:
        a.grid(color=GRID, lw=0.6)
        a.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'lj_states_nc.png'), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--renders', required=True)
    ap.add_argument('--out', default=os.path.join(HERE, 'figures'))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    renders(a.renders, a.out)
    curves(a.out)


if __name__ == '__main__':
    main()

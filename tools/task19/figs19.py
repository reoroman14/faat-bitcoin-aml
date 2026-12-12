# -*- coding: utf-8 -*-
# Task 19: one figure per part, in the style of the paper's figures (fig_eqfpr_robustness.png, fig_attackers_defences.png of paper_v35; no
# script for them exists in tools\, so the style is taken from the images): 5.4 in wide, 400 dpi, white background, DejaVu Sans, text of at
# least 7 pt, no title, no top or right axis lines, the Okabe-Ito colours of the paper, bold panel letters.
#   python figs19.py 1|2|3 [suffix]   data\v19\fig_part<N><suffix>.png, exactly 5.4 in wide (fixed margins, no tight bounding box).
#                                     Refuses to overwrite.
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task19')
from t19 import V19, refuse_if_exists  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.labelsize': 8.5, 'xtick.labelsize': 7.5, 'ytick.labelsize': 8,
                     'legend.fontsize': 7.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.8,
                     'savefig.dpi': 400, 'savefig.facecolor': 'white', 'figure.facecolor': 'white'})
W = 5.4
ORDER = ('CS-XGBoost', 'XGBoost', 'RF', 'V2-FAAT')     # bottom to top
INK, GREY = '#000000', '#999999'
OI = {'black': '#000000', 'blue': '#0072B2', 'sky': '#56B4E9', 'orange': '#E69F00', 'verm': '#D55E00', 'pink': '#CC79A7'}


def save(fig, n):
    sfx = sys.argv[2] if len(sys.argv) > 2 else ''
    out = os.path.join(V19, f'fig_part{n}{sfx}.png')
    refuse_if_exists(out)
    fig.savefig(out, dpi=400, facecolor='white')
    print(out)


def letter(ax, s):
    ax.text(-0.02, 1.04, s, transform=ax.transAxes, fontsize=11, fontweight='bold', ha='right', va='bottom')


def dots(ax, ys, series, lv):
    # series: list of (label, frame with model, level, est, lo, hi, marker, colour, offset)
    for lab, d, mk, col, off in series:
        for j, m in enumerate(ORDER):
            q = d[(d.model == m) & (d.level == lv)]
            if not len(q):
                continue
            r = q.iloc[0]
            ax.errorbar(r.est, j + off, xerr=[[r.est - r.lo], [r.hi - r.est]], fmt=mk, color=col, ms=4.5, elinewidth=1.0, capsize=0,
                        label=lab if j == 0 else None, mec=col, mfc=col if mk not in ('o_open',) else 'white')
    ax.set_yticks(range(len(ORDER)))
    ax.set_yticklabels(ORDER)
    ax.set_ylim(-0.6, len(ORDER) - 0.4)


def part1():
    iv3 = pd.read_csv(os.path.join(V19, 'p1_intervals.csv')).rename(columns={'recall_after_strongest': 'est', 'ci_low': 'lo', 'ci_high': 'hi'})
    iv2 = pd.read_csv(os.path.join(V19, 'p2_intervals.csv'))
    iv2 = iv2[iv2.donor == 'D1'].rename(columns={'recall_after_strongest': 'est', 'ci_low': 'lo', 'ci_high': 'hi'})
    a3 = pd.read_csv(os.path.join(V19, 'p1_attacks.csv'))
    a2 = pd.read_csv(os.path.join(V19, 'p2_attacks.csv'))
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.7), sharey=True, gridspec_kw={'wspace': 0.12})
    fig.subplots_adjust(left=0.175, right=0.985, top=0.91, bottom=0.29)
    for ax, (lv, s) in zip(axes, (('1%', 'a'), ('2%', 'b'))):
        dots(ax, None, [('P2, after attack', iv2, 'o', OI['black'], 0.14), ('P3, after attack', iv3, 's', OI['blue'], -0.14)], lv)
        for off, a, col in ((0.14, a2[(a2.donor == 'D1')], OI['black']), (-0.14, a3, OI['blue'])):
            for j, m in enumerate(ORDER):
                q = a[(a.model == m) & (a.level == lv) & (a.attack == 'strongest')]
                ax.plot(q.recall_before.iloc[0], j + off, 'o' if col == OI['black'] else 's', ms=4.5, mfc='white', mec=col, mew=1.0,
                        label=('clean recall' if (j == 0 and col == OI['black']) else None))
        ax.set_xlim(-0.03, 0.9)
        ax.set_xlabel(f'Recall at validation FPR {lv}')
        letter(ax, s)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.58, 0.0), handletextpad=0.3, columnspacing=1.2)
    save(fig, 1)


def part2():
    iv = pd.read_csv(os.path.join(V19, 'p2_intervals.csv')).rename(columns={'recall_after_strongest': 'est', 'ci_low': 'lo', 'ci_high': 'hi'})
    st = {'D1': ('o', OI['black'], 0.24), 'D3': ('s', OI['blue'], 0.08), 'D4': ('^', OI['orange'], -0.08), 'D5': ('X', OI['verm'], -0.24)}
    fig, ax = plt.subplots(figsize=(W, 2.6))
    fig.subplots_adjust(left=0.175, right=0.985, top=0.97, bottom=0.17)
    dots(ax, None, [(f'{D}' + (' (same-step bound)' if D == 'D5' else ''), iv[iv.donor == D], *st[D]) for D in st], '1%')
    ax.set_xlim(-0.03, 0.8)
    ax.set_xlabel('Recall after attack at validation FPR 1% (95% cluster interval)')
    ax.legend(loc='lower right', frameon=False, handletextpad=0.3)
    save(fig, 2)


def part3():
    far = pd.read_csv(os.path.join(V19, 'p3_far.csv'))
    nat = pd.read_csv(os.path.join(V19, 'p3_natural.csv'))
    fig, axes = plt.subplots(1, 2, figsize=(W, 3.3), sharey=True, gridspec_kw={'wspace': 0.12})
    fig.subplots_adjust(left=0.175, right=0.985, top=0.93, bottom=0.38)
    groups = (('all licit addresses', 'o', OI['black'], 'unchanged: all licit addresses'),
              ('two transactions only', 'D', OI['orange'], 'unchanged: two transactions only'),
              ('at least one output to a new address', '^', OI['pink'], 'unchanged: an output to a new address'),
              ('one transaction with 3+ outputs', 'v', GREY, 'unchanged: one transaction, 3+ outputs'))
    for ax, (lv, s) in zip(axes, (('1%', 'a'), ('2%', 'b'))):
        f = far[far.group == 'all'].rename(columns={'false_alarm_rate': 'est', 'ci_low': 'lo', 'ci_high': 'hi'}).copy()
        for c in ('est', 'lo', 'hi'):
            f[c] = 100 * f[c]
        dots(ax, None, [('changed: random feasible sequence', f, 's', OI['verm'], 0.2)], lv)
        for k, (g, mk, col, lab) in enumerate(groups):
            for j, m in enumerate(ORDER):
                q = nat[(nat.group == g) & (nat.model == m) & (nat.level == lv)]
                ax.plot(100 * q.false_alarm_rate.iloc[0], j - 0.1 * k, mk, ms=4, mfc='white', mec=col, mew=1.0,
                        label=lab if j == 0 else None)
        ax.set_xlim(-3, 88)
        ax.set_xlabel(f'False-alarm rate (%)\nat validation FPR {lv}')
        letter(ax, s)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(0.53, 0.0), handletextpad=0.3, columnspacing=0.8)
    save(fig, 3)


if __name__ == '__main__':
    {'1': part1, '2': part2, '3': part3}[sys.argv[1]]()

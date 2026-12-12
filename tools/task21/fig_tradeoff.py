# -*- coding: utf-8 -*-
# Task 21: main figure, the robustness versus false-alarm trade-off of FAAT over the licit ratio on P2. Style of tools\task20\figs20.py
# (5.4 in wide, 400 dpi, white background, DejaVu Sans, text of at least 7 pt, no title, no top or right axis lines, Okabe-Ito colours).
#   x: false-alarm rate (%) on the changed licit P2 test addresses (changes with training values), mean over seeds 1-3, horizontal bars =
#      95% bootstrap interval over addresses (of the seed mean); CS-XGBoost and V2-FAAT: one model each.
#   y: recall after the strongest of S1 and S2 at K = 10 with D1 donors (seed 1), vertical bars = 95% cluster interval.
#   One marker per ratio (0, 0.10, 0.25, 0.50, 1), joined in ratio order and labelled; the selected ratio is circled; CS-XGBoost and
#   V2-FAAT separate markers. Panel (a) validation FPR 1%, panel (b) 2%.
# Inputs: data\v21\far_P2_t19.csv, robust_P2_intervals.csv, selection.csv. Output: data\v21\fig_tradeoff.png (or the path given as the
# first argument, used for previews). Refuses to overwrite.
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task21')
from far21 import selected  # noqa: E402
from t21 import RATIO_VALUE, V21, key_of, refuse_if_exists  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.labelsize': 8.5, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
                     'legend.fontsize': 7.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.8,
                     'savefig.dpi': 400, 'savefig.facecolor': 'white', 'figure.facecolor': 'white'})
W = 5.4
OI = {'black': '#000000', 'blue': '#0072B2', 'sky': '#56B4E9', 'orange': '#E69F00', 'verm': '#D55E00', 'pink': '#CC79A7'}
VARS = ('solo', 'r010', 'r025', 'r050', 'bal')
# label offsets in points (dx, dy) per ratio and panel; chosen so that no label overlaps a marker, a bar or another label
OFF = {'1%': {'solo': (6, 0, 'left', 'center'), 'r010': (6, -9, 'left', 'center'), 'r025': (-7, 7, 'right', 'center'),
              'r050': (-6, -2, 'right', 'center'), 'bal': (5, -6, 'left', 'center')},
       '2%': {'solo': (6, 0, 'left', 'center'), 'r010': (6, -9, 'left', 'center'), 'r025': (-7, 5, 'right', 'center'),
              'r050': (-6, 0, 'right', 'center'), 'bal': (5, -6, 'left', 'center')}}


def one(d, **kw):
    q = d
    for k, v in kw.items():
        q = q[q[k] == v]
    assert len(q) == 1, kw
    return q.iloc[0]


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(V21, 'fig_tradeoff.png')
    refuse_if_exists(out)
    ft = pd.read_csv(os.path.join(V21, 'far_P2_t19.csv'))
    iv = pd.read_csv(os.path.join(V21, 'robust_P2_intervals.csv'))
    sel = selected()
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.75))
    fig.subplots_adjust(left=0.085, right=0.965, bottom=0.27, top=0.93, wspace=0.28)
    for ax, lv, let in zip(axes, ('1%', '2%'), 'ab'):
        xs, ys = [], []
        for v in VARS:
            f = one(ft, model_key=f'{v}_mean', level=lv, group='all', draws_of='all addresses')
            r = one(iv, model_key=key_of(v, 2, 1), donor='D1', level=lv)
            x, y = 100 * f.false_alarm_rate, r.recall_after_strongest
            xs.append(x)
            ys.append(y)
            ax.errorbar(x, y, xerr=[[x - 100 * f.ci_low], [100 * f.ci_high - x]], yerr=[[y - r.ci_low], [r.ci_high - y]], fmt='o',
                        color=OI['blue'], ms=4.5, elinewidth=0.9, capsize=0, zorder=3)
            if v == sel:
                ax.plot(x, y, 'o', ms=10, mfc='none', mec=OI['verm'], mew=1.2, zorder=4)
            lab = {'solo': '0', 'bal': '1'}.get(v, f'{RATIO_VALUE[v]:.2f}')
            dx, dy, ha, va = OFF[lv][v]
            ax.annotate(lab, (x, y), xytext=(dx, dy), textcoords='offset points', fontsize=7.5, color=OI['blue'], ha=ha, va=va)
        ax.plot(xs, ys, '-', color=OI['blue'], lw=0.9, zorder=2)
        for k, mk, col, lab in (('csxgb', 's', OI['black'], 'CS-XGBoost'), ('v2r2', 'D', OI['orange'], 'V2-FAAT')):
            f = one(ft, model_key=k, level=lv, group='all', draws_of='all addresses')
            r = one(iv, model_key=k, donor='D1', level=lv)
            x, y = 100 * f.false_alarm_rate, r.recall_after_strongest
            ax.errorbar(x, y, xerr=[[x - 100 * f.ci_low], [100 * f.ci_high - x]], yerr=[[y - r.ci_low], [r.ci_high - y]], fmt=mk,
                        color=col, ms=4.5, elinewidth=0.9, capsize=0, zorder=3, label=lab)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 0.8)
        ax.set_xlabel(f'False-alarm rate on changed licit\naddresses at {lv} (%)')
        if let == 'a':
            ax.set_ylabel('Recall after attack (D1)')
        ax.text(-0.02, 1.02, let, transform=ax.transAxes, fontsize=11, fontweight='bold', ha='right', va='bottom')
    h = [plt.Line2D([], [], marker='o', color=OI['blue'], ms=4.5, lw=0.9, label='FAAT, licit ratio (label)'),
         plt.Line2D([], [], marker='o', ms=9, mfc='none', mec=OI['verm'], lw=0, label='Selected ratio'),
         plt.Line2D([], [], marker='s', color=OI['black'], ms=4.5, lw=0, label='CS-XGBoost'),
         plt.Line2D([], [], marker='D', color=OI['orange'], ms=4.5, lw=0, label='V2-FAAT')]
    fig.legend(handles=h, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0), handletextpad=0.4, columnspacing=1.2)
    fig.savefig(out, dpi=400, facecolor='white')
    print(out)


if __name__ == '__main__':
    main()

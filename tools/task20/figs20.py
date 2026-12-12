# -*- coding: utf-8 -*-
# Task 20: one figure per part, in the style of tools\task19\figs19.py (5.4 in wide, 400 dpi, white background, DejaVu Sans, text of at
# least 7 pt, no title, no top or right axis lines, the Okabe-Ito colours of the paper, bold panel letters).
#   python figs20.py B|C|D [suffix]   data\v20\fig_part<X><suffix>.png, exactly 5.4 in wide (fixed margins, no tight bounding box). Refuses to overwrite.
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task20')
from t20 import V20, refuse_if_exists  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.labelsize': 8.5, 'xtick.labelsize': 7.5, 'ytick.labelsize': 8,
                     'legend.fontsize': 7.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.8,
                     'savefig.dpi': 400, 'savefig.facecolor': 'white', 'figure.facecolor': 'white'})
W = 5.4
OI = {'black': '#000000', 'blue': '#0072B2', 'sky': '#56B4E9', 'orange': '#E69F00', 'verm': '#D55E00', 'pink': '#CC79A7'}
GREY = '#999999'
P2 = (('bal_r2_s1', 'V2-FAAT-bal'), ('solo_r2_s1', 'V2-FAAT-solo'), ('v2r2', 'V2-FAAT'), ('csxgb', 'CS-XGBoost'))[::-1]   # bottom to top
P3 = (('bal_r2_s1_p3', 'V2-FAAT-bal'), ('v2r2_p3', 'V2-FAAT-solo'), ('csxgb_p3', 'CS-XGBoost'))[::-1]


def save(fig, x):
    sfx = sys.argv[2] if len(sys.argv) > 2 else ''
    out = os.path.join(V20, f'fig_part{x}{sfx}.png')
    refuse_if_exists(out)
    fig.savefig(out, dpi=400, facecolor='white')
    print(out)


def letter(ax, s):
    ax.text(-0.02, 1.04, s, transform=ax.transAxes, fontsize=11, fontweight='bold', ha='right', va='bottom')


def point(ax, y, e, lo, hi, mk, col, lab, open_=False):
    ax.errorbar(e, y, xerr=[[e - lo], [hi - e]], fmt=mk, color=col, ms=4.5, elinewidth=1.0, capsize=0, label=lab, mec=col,
                mfc='white' if open_ else col)


def yaxis(ax, keys):
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([m for _, m in keys])
    ax.set_ylim(-0.6, len(keys) - 0.4)


def one(d, **kw):
    q = d
    for k, v in kw.items():
        q = q[q[k] == v]
    assert len(q) == 1, kw
    return q.iloc[0]


def partB():
    ft, fh = pd.read_csv(os.path.join(V20, 'far_P2_t19.csv')), pd.read_csv(os.path.join(V20, 'far_P2_heldout.csv'))
    nat = pd.read_csv(os.path.join(V20, 'natural_P2.csv'))
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.7), sharey=True, gridspec_kw={'wspace': 0.12})
    fig.subplots_adjust(left=0.2, right=0.985, top=0.91, bottom=0.32)
    for ax, (lv, s) in zip(axes, (('1%', 'a'), ('2%', 'b'))):
        for j, (k, m) in enumerate(P2):
            a = one(ft, model_key=k, level=lv, group='all', draws_of='all addresses')
            h = one(fh, model_key=k, level=lv, group='all', draws_of='all addresses')
            n = one(nat, model_key=k, level=lv, group='all licit addresses')
            point(ax, j + 0.17, 100 * a.false_alarm_rate, 100 * a.ci_low, 100 * a.ci_high, 's', OI['verm'],
                  'changes, training values' if j == 0 else None)
            point(ax, j - 0.0, 100 * h.false_alarm_rate, 100 * h.ci_low, 100 * h.ci_high, 'D', OI['blue'],
                  'held-out changes' if j == 0 else None)
            ax.plot(100 * n.false_alarm_rate, j - 0.17, 'o', ms=4, mfc='white', mec=OI['black'], mew=1.0,
                    label='unchanged licit addresses' if j == 0 else None)
        yaxis(ax, P2)
        ax.set_xlim(-3, 90)
        ax.set_xlabel(f'False-alarm rate (%)\nat validation FPR {lv}')
        letter(ax, s)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.59, 0.0), handletextpad=0.3, columnspacing=1.2)
    save(fig, 'B')


def partC():
    iv = pd.read_csv(os.path.join(V20, 'robust_P2_intervals.csv'))
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.7), sharey=True, gridspec_kw={'wspace': 0.12})
    fig.subplots_adjust(left=0.2, right=0.985, top=0.91, bottom=0.29)
    for ax, (lv, s) in zip(axes, (('1%', 'a'), ('2%', 'b'))):
        for j, (k, m) in enumerate(P2):
            r1, r4 = one(iv, model_key=k, donor='D1', level=lv), one(iv, model_key=k, donor='D4', level=lv)
            point(ax, j + 0.14, r1.recall_after_strongest, r1.ci_low, r1.ci_high, 'o', OI['black'], 'D1, after attack' if j == 0 else None)
            point(ax, j - 0.14, r4.recall_after_strongest, r4.ci_low, r4.ci_high, '^', OI['orange'], 'D4, after attack' if j == 0 else None)
            ax.plot(r1.recall_before, j, 'o', ms=4.5, mfc='white', mec=GREY, mew=1.0, label='clean recall' if j == 0 else None)
        yaxis(ax, P2)
        ax.set_xlim(-0.03, 0.9)
        ax.set_xlabel(f'Recall at validation FPR {lv}\n(95% cluster interval)')
        letter(ax, s)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.59, 0.0), handletextpad=0.3, columnspacing=1.2)
    save(fig, 'C')


def partD():
    iv = pd.read_csv(os.path.join(V20, 'robust_P3_intervals.csv'))
    ft, fh = pd.read_csv(os.path.join(V20, 'far_P3_t19.csv')), pd.read_csv(os.path.join(V20, 'far_P3_heldout.csv'))
    # one legend below both panels, two rows (the first version placed one legend per panel, and they overlapped)
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.9), sharey=True, gridspec_kw={'wspace': 0.12})
    fig.subplots_adjust(left=0.2, right=0.985, top=0.92, bottom=0.4)
    ax = axes[0]
    for j, (k, m) in enumerate(P3):
        r = one(iv, model_key=k, donor='D1', level='1%')
        point(ax, j, r.recall_after_strongest, r.ci_low, r.ci_high, 'o', OI['black'], 'after attack (D1)' if j == 0 else None)
        ax.plot(r.recall_before, j, 'o', ms=4.5, mfc='white', mec=GREY, mew=1.0, label='clean recall' if j == 0 else None)
    yaxis(ax, P3)
    ax.set_xlim(-0.03, 0.9)
    ax.set_xlabel('Recall at validation FPR 1%\n(95% cluster interval)')
    letter(ax, 'a')
    ax = axes[1]
    for j, (k, m) in enumerate(P3):
        a = one(ft, model_key=k, level='1%', group='all', draws_of='all addresses')
        h = one(fh, model_key=k, level='1%', group='all', draws_of='all addresses')
        point(ax, j + 0.12, 100 * a.false_alarm_rate, 100 * a.ci_low, 100 * a.ci_high, 's', OI['verm'], 'changes, training values' if j == 0 else None)
        point(ax, j - 0.12, 100 * h.false_alarm_rate, 100 * h.ci_low, 100 * h.ci_high, 'D', OI['blue'], 'held-out changes' if j == 0 else None)
    yaxis(ax, P3)
    ax.set_xlim(-3, 90)
    ax.set_xlabel('False-alarm rate (%)\nat validation FPR 1%')
    letter(ax, 'b')
    h0, l0 = axes[0].get_legend_handles_labels()
    h1, l1 = axes[1].get_legend_handles_labels()
    fig.legend(h0 + h1, l0 + l1, loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(0.59, 0.0), handletextpad=0.3,
               columnspacing=1.2)
    save(fig, 'D')


if __name__ == '__main__':
    {'B': partB, 'C': partC, 'D': partD}[sys.argv[1]]()

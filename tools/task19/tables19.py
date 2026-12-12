# -*- coding: utf-8 -*-
# Task 19: paper-ready tables (LaTeX booktabs in the format of Tables 9 and 10 of paper_v35\main.tex: three decimals, [low, high] intervals,
# FPR as a percentage with two decimals, one block per validation FPR level) and the same numbers as CSV.
#   python tables19.py 1|2|3 [suffix]   data\v19\table_part<N><suffix>.tex and .csv. Refuses to overwrite.
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task19')
from t19 import ROOT, V19, refuse_if_exists  # noqa: E402

import pandas as pd  # noqa: E402

LEVELS = ('0.5%', '1%', '2%')
LVK = {'0.5%': 'fpr0.005', '1%': 'fpr0.01', '2%': 'fpr0.02'}
TAG = 'abc'
ORDER = ('RF', 'XGBoost', 'CS-XGBoost', 'V2-FAAT')
P2NAME = {'V2-FAAT': 'V2_r2 alone', 'CS-XGBoost': 'CS-XGB', 'XGBoost': 'XGBoost', 'RF': 'RF'}


def f3(x):
    return f'{x:.3f}'


def ci(lo, hi):
    return f'[{lo:.3f}, {hi:.3f}]'


def cis(lo, hi):
    # signed interval for differences
    return f'[{lo:+.3f}, {hi:+.3f}]'.replace('+0.000', '0.000').replace('-0.000', '0.000')


def pct(x):
    return f'{100 * x:.2f}\\%'


def name(m):
    return f'\\textbf{{\\mbox{{{m}}}}}' if m == 'V2-FAAT' else (f'\\mbox{{{m}}}' if '-' in m else m)


def write(n, tex, rows):
    sfx = sys.argv[2] if len(sys.argv) > 2 else ''
    outs = [os.path.join(V19, f'table_part{n}{sfx}.tex'), os.path.join(V19, f'table_part{n}{sfx}.csv')]
    refuse_if_exists(*outs)
    with open(outs[0], 'w', encoding='utf-8', newline='\n') as h:
        h.write(tex)
    pd.DataFrame(rows).to_csv(outs[1], index=False)
    print(tex)


def part1():
    cl3 = pd.read_csv(os.path.join(V19, 'p1_clean.csv'))
    iv3 = pd.read_csv(os.path.join(V19, 'p1_intervals.csv'))
    df3 = pd.read_csv(os.path.join(V19, 'p1_differences.csv'))
    b2 = pd.read_csv(os.path.join(ROOT, 'data', 'final', 'eval', 'bootstrap_ci.csv'), keep_default_na=False)
    iv2 = pd.read_csv(os.path.join(V19, 'p2_intervals.csv'))
    iv2 = iv2[iv2.donor == 'D1']
    df2 = pd.read_csv(os.path.join(V19, 'p2_differences.csv'))
    df2 = df2[(df2.rule_a == 'D1') & (df2.rule_b == 'D1')]
    L, rows = [], []
    for i, lv in enumerate(LEVELS):
        L.append(f'\\multicolumn{{7}}{{l}}{{\\textit{{({TAG[i]}) Validation FPR {lv.replace("%", chr(92) + "%")}}}}} \\\\')
        for m in ORDER:
            q = b2[(b2.model == P2NAME[m]) & (b2.level == LVK[lv])].set_index('metric')
            f1, fpr = q.loc['F1'], q.loc['FPR']
            r2 = iv2[(iv2.model == m) & (iv2.level == lv)].iloc[0]
            c3 = cl3[(cl3.model == m) & (cl3.level == lv)].iloc[0]
            r3 = iv3[(iv3.model == m) & (iv3.level == lv)].iloc[0]
            L.append(f'{name(m)} & {f3(float(f1.estimate))} {ci(float(f1.ci_low), float(f1.ci_high))} & {pct(float(fpr.estimate))} & '
                     f'{f3(r2.recall_after_strongest)} {ci(r2.ci_low, r2.ci_high)} & {f3(c3.F1)} {ci(c3.F1_low, c3.F1_high)} & '
                     f'{pct(c3.test_FPR)} & {f3(r3.recall_after_strongest)} {ci(r3.ci_low, r3.ci_high)} \\\\')
            rows.append({'level': lv, 'model': m, 'P2_clean_F1': float(f1.estimate), 'P2_F1_low': float(f1.ci_low), 'P2_F1_high': float(f1.ci_high),
                         'P2_test_FPR': float(fpr.estimate), 'P2_recall_after': r2.recall_after_strongest, 'P2_ra_low': r2.ci_low,
                         'P2_ra_high': r2.ci_high, 'P3_clean_F1': c3.F1, 'P3_F1_low': c3.F1_low, 'P3_F1_high': c3.F1_high,
                         'P3_test_FPR': c3.test_FPR, 'P3_recall_after': r3.recall_after_strongest, 'P3_ra_low': r3.ci_low, 'P3_ra_high': r3.ci_high})
        for other in ('CS-XGBoost', 'XGBoost'):
            d2 = df2[(df2.comparison == f'V2-FAAT D1 minus {other} D1') & (df2.level == lv)].iloc[0]
            d3 = df3[(df3.comparison == f'V2-FAAT-P3 minus {other}-P3') & (df3.level == lv)].iloc[0]
            L.append(f'\\quad Difference, \\mbox{{V2-FAAT}} $-$ {name(other)} & & & {d2.difference:+.3f} {cis(d2.ci_low, d2.ci_high)} & & & '
                     f'{d3.difference:+.3f} {cis(d3.ci_low, d3.ci_high)} \\\\')
            rows.append({'level': lv, 'model': f'V2-FAAT minus {other}', 'P2_recall_after': d2.difference, 'P2_ra_low': d2.ci_low,
                         'P2_ra_high': d2.ci_high, 'P3_recall_after': d3.difference, 'P3_ra_low': d3.ci_low, 'P3_ra_high': d3.ci_high})
        if i < 2:
            L.append('\\addlinespace')
    n_ill, n_gr = int(cl3.illicit_test_rows.iloc[0]), int(cl3.linked_groups_illicit.iloc[0])
    tex = ('\\begin{table}[!htbp]\n\\centering\n'
           '\\caption{Second temporal split. P2: fit steps 1--30, validation 31--34, test 35--49 (5,023 illicit test addresses). P3: fit steps '
           f'1--20, validation 21--24, test 25--34 ({n_ill:,} illicit test addresses in {n_gr} linked groups), with the P2 hyperparameters '
           'unchanged and \\mbox{V2-FAAT} retrained by the same two FAAT rounds. Clean F1 with 95\\% bootstrap intervals (rows resampled '
           'within time steps); recall after the strongest of S1 and S2 at $K=10$ ($B=0.01$~BTC, D1 donors) on every flagged illicit test '
           'address, with 95\\% cluster intervals; differences are paired over the same resamples.}\n'
           '\\label{tab:p3split}\n\\scriptsize\n\\setlength{\\tabcolsep}{3pt}\n'
           '\\begin{tabular}{l c c c c c c}\n\\toprule\n'
           ' & \\multicolumn{3}{c}{P2 (test steps 35--49)} & \\multicolumn{3}{c}{P3 (test steps 25--34)} \\\\\n'
           '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n'
           'Model & Clean F1 [95\\% CI] & Test FPR & Recall after attack [95\\% CI] & Clean F1 [95\\% CI] & Test FPR & '
           'Recall after attack [95\\% CI] \\\\\n\\midrule\n' + '\n'.join(L) + '\n\\bottomrule\n\\end{tabular}\n\\end{table}\n')
    write(1, tex, rows)


def part2():
    iv = pd.read_csv(os.path.join(V19, 'p2_intervals.csv'))
    at = pd.read_csv(os.path.join(V19, 'p2_attacks.csv'))
    df = pd.read_csv(os.path.join(V19, 'p2_differences.csv'))
    L, rows = [], []
    rules = ('D1', 'D3', 'D4', 'D5')
    for i, lv in enumerate(LEVELS):
        L.append(f'\\multicolumn{{6}}{{l}}{{\\textit{{({TAG[i]}) Validation FPR {lv.replace("%", chr(92) + "%")}}}}} \\\\')
        for m in ORDER:
            rb = at[(at.model == m) & (at.level == lv) & (at.donor == 'D1') & (at.attack == 'strongest')].recall_before.iloc[0]
            cells, rec = [], {'level': lv, 'model': m, 'recall_before': rb}
            for D in rules:
                r = iv[(iv.model == m) & (iv.level == lv) & (iv.donor == D)].iloc[0]
                cells.append(f'{f3(r.recall_after_strongest)} {ci(r.ci_low, r.ci_high)}')
                rec.update({f'{D}': r.recall_after_strongest, f'{D}_low': r.ci_low, f'{D}_high': r.ci_high})
            L.append(f'{name(m)} & {f3(rb)} & ' + ' & '.join(cells) + ' \\\\')
            rows.append(rec)
        cells, rec = [], {'level': lv, 'model': 'V2-FAAT minus CS-XGBoost'}
        for D in rules:
            d = df[(df.model_a == 'v2r2') & (df.model_b == 'csxgb') & (df.rule_a == D) & (df.rule_b == D) & (df.level == lv)].iloc[0]
            cells.append(f'{d.difference:+.3f} {cis(d.ci_low, d.ci_high)}')
            rec.update({f'{D}': d.difference, f'{D}_low': d.ci_low, f'{D}_high': d.ci_high})
        L.append('\\quad Difference, \\mbox{V2-FAAT} $-$ \\mbox{CS-XGBoost} & & ' + ' & '.join(cells) + ' \\\\')
        rows.append(rec)
        if i < 2:
            L.append('\\addlinespace')
    tex = ('\\begin{table}[!htbp]\n\\centering\n'
           '\\caption{Held-out donor rules on the P2 test set: recall after the strongest of S1 and S2 at $K=10$ ($B=0.01$~BTC) on every '
           'flagged illicit test address (5,023 illicit addresses), with 95\\% cluster intervals; the models and thresholds are those of the '
           'main results, without retraining. D1: the transaction of the same step and shape with the closest input value (used in training); '
           'D3: one of the ten closest, drawn at random; D4: the D1 rule applied to the latest earlier time step that has a transaction of '
           'the same shape (D1 when no earlier step has one); D5: among the ten closest, the one that gives the attacked address the '
           'lowest score, chosen with the model\'s scores, an upper bound for donors of the same step only (D4 draws from other steps). '
           'Clean: recall before the attack.}\n'
           '\\label{tab:donors}\n\\scriptsize\n\\setlength{\\tabcolsep}{3pt}\n'
           '\\begin{tabular}{l c c c c c}\n\\toprule\n'
           ' & & \\multicolumn{4}{c}{Recall after attack [95\\% CI]} \\\\\n\\cmidrule(lr){3-6}\n'
           'Model & Clean & D1 & D3 & D4 & D5 \\\\\n\\midrule\n' + '\n'.join(L) + '\n\\bottomrule\n\\end{tabular}\n\\end{table}\n')
    write(2, tex, rows)


def part3():
    far = pd.read_csv(os.path.join(V19, 'p3_far.csv'))
    nat = pd.read_csv(os.path.join(V19, 'p3_natural.csv'))
    L, rows = [], []
    ops = ('A1', 'A2', 'A3', 'A4', 'A5', 'A6')
    ng = ('all licit addresses', 'two transactions only', 'one transaction with 3+ outputs', 'at least one output to a new address')

    def p(x):
        return f'{100 * x:.2f}'

    for i, lv in enumerate(LEVELS):
        L.append(f'\\multicolumn{{12}}{{l}}{{\\textit{{({TAG[i]}) Validation FPR {lv.replace("%", chr(92) + "%")}}}}} \\\\')
        for m in ORDER:
            a = far[(far.model == m) & (far.level == lv)].set_index('group')
            n = nat[(nat.model == m) & (nat.level == lv)].set_index('group')
            r = a.loc['all']
            rec = {'level': lv, 'model': m, 'after_change': r.false_alarm_rate, 'low': r.ci_low, 'high': r.ci_high}
            rec.update({o: a.loc[o].false_alarm_rate for o in ops})
            rec.update({f'unchanged: {g}': n.loc[g].false_alarm_rate for g in ng})
            rows.append(rec)
            L.append(f'{name(m)} & {p(r.false_alarm_rate)} [{p(r.ci_low)}, {p(r.ci_high)}] & ' + ' & '.join(p(a.loc[o].false_alarm_rate) for o in ops)
                     + ' & ' + ' & '.join(p(n.loc[g].false_alarm_rate) for g in ng) + ' \\\\')
        if i < 2:
            L.append('\\addlinespace')
    a0 = far.iloc[0]
    tex = ('\\begin{table}[!htbp]\n\\centering\n'
           '\\caption{False alarms on licit addresses (\\%). After change: ' + f'{int(a0.sample_addresses):,}' + ' licit P2 test addresses that '
           'no model flags at its 2\\% validation-FPR threshold, each changed by three random feasible sequences of one to three operations '
           '(task-5 values, D1 donors, same checker and fee reserve); the share of changed addresses that the model flags, with 95\\% '
           'bootstrap intervals over addresses; A1--A6: sequences that contain the operation. Unchanged: false-positive rate on all licit '
           'P2 test addresses and on three groups with the patterns that the operations create.}\n'
           '\\label{tab:falsealarm}\n\\scriptsize\n\\setlength{\\tabcolsep}{2.5pt}\n'
           '\\begin{tabular}{l c c c c c c c c c c c}\n\\toprule\n'
           ' & & \\multicolumn{6}{c}{After change, by operation} & \\multicolumn{4}{c}{Unchanged licit addresses} \\\\\n'
           '\\cmidrule(lr){3-8}\\cmidrule(lr){9-12}\n'
           'Model & After change [95\\% CI] & A1 & A2 & A3 & A4 & A5 & A6 & All & Two tx & 3+ outputs & New address \\\\\n\\midrule\n'
           + '\n'.join(L) + '\n\\bottomrule\n\\end{tabular}\n\\end{table}\n')
    write(3, tex, rows)


if __name__ == '__main__':
    {'1': part1, '2': part2, '3': part3}[sys.argv[1]]()

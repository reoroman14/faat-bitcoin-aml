# -*- coding: utf-8 -*-
# Task 20: paper-ready tables (LaTeX booktabs in the format of Tables 9 and 10 of paper_v35\main.tex: recall and F1 with three decimals and
# [low, high] intervals, FPR and false-alarm rates as percentages with two decimals, one block per validation FPR level) and the same
# numbers as CSV. The code follows tools\task19\tables19.py.
#   python tables20.py A|B|C|D|E [suffix]   data\v20\table_part<X><suffix>.tex and .csv. Refuses to overwrite.
#   B with suffix _rev1: last column = false-positive rate of unchanged licit addresses with two transactions only (the column 'Unchanged'
#   of the first version repeated the test FPR); 'task-19 changes' renamed 'changes with training values' (paper names only).
import json
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task20')
from t20 import ROOT, V19, V20, refuse_if_exists  # noqa: E402

import pandas as pd  # noqa: E402

LEVELS = ('0.5%', '1%', '2%')
LVK = {'0.5%': 'fpr0.005', '1%': 'fpr0.01', '2%': 'fpr0.02'}
TAG = 'abc'
P2KEYS = (('csxgb', 'CS-XGBoost'), ('v2r2', 'V2-FAAT'), ('solo_r2_s1', 'V2-FAAT-solo'), ('bal_r2_s1', 'V2-FAAT-bal'))
P3KEYS = (('csxgb_p3', 'CS-XGBoost'), ('v2r2_p3', 'V2-FAAT-solo'), ('bal_r2_s1_p3', 'V2-FAAT-bal'))


def f3(x):
    return f'{x:.3f}'


def ci(lo, hi):
    return f'[{lo:.3f}, {hi:.3f}]'


def sgn(x, nd=3):
    s = f'{x:+.{nd}f}'
    return s.replace('+0.' + '0' * nd, '0.' + '0' * nd).replace('-0.' + '0' * nd, '0.' + '0' * nd)


def cis(lo, hi, nd=3):
    return f'[{sgn(lo, nd)}, {sgn(hi, nd)}]'


def pct(x):
    return f'{100 * x:.2f}\\%'


def p2(x):
    return f'{100 * x:.2f}'


def pci(lo, hi):
    return f'[{100 * lo:.2f}, {100 * hi:.2f}]'


def name(m):
    return f'\\textbf{{\\mbox{{{m}}}}}' if m == 'V2-FAAT-bal' else (f'\\mbox{{{m}}}' if '-' in m else m)


def head(n, lv, i):
    return f'\\multicolumn{{{n}}}{{l}}{{\\textit{{({TAG[i]}) Validation FPR {lv.replace("%", chr(92) + "%")}}}}} \\\\'


def write(x, tex, rows):
    sfx = sys.argv[2] if len(sys.argv) > 2 else ''
    outs = [os.path.join(V20, f'table_part{x}{sfx}.tex'), os.path.join(V20, f'table_part{x}{sfx}.csv')]
    refuse_if_exists(*outs)
    with open(outs[0], 'w', encoding='utf-8', newline='\n') as h:
        h.write(tex)
    pd.DataFrame(rows).to_csv(outs[1], index=False)
    print(tex)


def info(f):
    with open(f, encoding='utf-8') as h:
        return json.load(h)


def partA():
    L, rows = [], []
    items = [('P2', 'V2-FAAT-solo', s, os.path.join(V20, 'models', f'V2_solo_r2_s{s}_info.json')) for s in (1, 2, 3)]
    items += [('P2', 'V2-FAAT-bal', s, os.path.join(V20, 'models', f'V2_bal_r2_s{s}_info.json')) for s in (1, 2, 3)]
    items += [('P3', 'V2-FAAT-bal', 1, os.path.join(V20, 'models', 'V2_bal_r2_s1_P3_info.json'))]
    for split, m, s, f in items:
        d = info(f)
        r1, r2 = d['rounds']
        th = d['thresholds']
        rec = {'split': split, 'model': m, 'seed': s, 'r1_illicit_rows': r1['illicit_rows_added'], 'r1_illicit_attacked': r1['rows_attacked'],
               'r1_new_address_rows_illicit': r1['new_address_rows_illicit'], 'r1_licit_rows': r1.get('licit_rows_added', 0),
               'r1_licit_addresses': r1.get('licit_addresses', 0), 'r1_licit_new_address_rows': r1.get('licit_new_address_rows', 0),
               'r2_illicit_rows': r2['illicit_rows_added'], 'r2_illicit_attacked': r2['rows_attacked'],
               'r2_evaded_own_threshold': r2['evaded_own_threshold'], 'r2_new_address_rows_illicit': r2['new_address_rows_illicit'],
               'r2_licit_rows': r2.get('licit_rows_added', 0), 'r2_licit_addresses': r2.get('licit_addresses', 0),
               'r2_licit_new_address_rows': r2.get('licit_new_address_rows', 0), 'training_rows': d['training_rows'],
               'training_illicit': d['training_illicit'], 'fit_seconds': d['seconds'], 'clean_val_F1': d['clean_val_F1']}
        rec.update({f'threshold_{lv}': th[LVK[lv]] for lv in LEVELS})
        rows.append(rec)
        L.append(f'{split} & {name(m)} & {s} & {rec["r1_illicit_rows"]:,} & {rec["r1_licit_rows"]:,} & {rec["r2_illicit_rows"]:,} & '
                 f'{rec["r2_licit_rows"]:,} & {rec["training_rows"]:,} & ' + ' & '.join(f'{th[LVK[lv]]:.3f}' for lv in LEVELS) + ' \\\\')
    tex = ('\\begin{table}[!htbp]\n\\centering\n'
           '\\caption{Training data of the FAAT variants. Rows added in each of the two rounds: attacked illicit rows (the attacked address '
           'and every new attacker address, from the greedy search at $K=5$ and $K=10$ on the flagged illicit fit rows) and, for '
           '\\mbox{V2-FAAT-bal}, licit rows (licit fit addresses changed by a random feasible sequence of one to three operations, the '
           'changed address and every new address), fixed at 1:1 per round. Training rows include the clean fit rows (P2: 45,571; P3: '
           'fit steps 1--20). Thresholds at validation FPR 0.5\\%, 1\\% and 2\\%, set on clean licit validation rows.}\n'
           '\\label{tab:faatbal_train}\n\\scriptsize\n\\setlength{\\tabcolsep}{3pt}\n'
           '\\begin{tabular}{l l c r r r r r c c c}\n\\toprule\n'
           ' & & & \\multicolumn{2}{c}{Round 1} & \\multicolumn{2}{c}{Round 2} & & \\multicolumn{3}{c}{Threshold} \\\\\n'
           '\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){9-11}\n'
           'Split & Model & Seed & Illicit & Licit & Illicit & Licit & Training rows & 0.5\\% & 1\\% & 2\\% \\\\\n\\midrule\n'
           + '\n'.join(L) + '\n\\bottomrule\n\\end{tabular}\n\\end{table}\n')
    write('A', tex, rows)


def far_get(far, k, lv, group='all', sub='all addresses'):
    q = far[(far.model_key == k) & (far.level == lv) & (far.group == group) & (far.draws_of == sub)]
    assert len(q) == 1, (k, lv, group, sub)
    return q.iloc[0]


def dif_get(dif, a, b, lv, sub='all addresses'):
    q = dif[(dif.model_a == a) & (dif.model_b == b) & (dif.level == lv) & (dif.draws_of == sub)]
    assert len(q) == 1, (a, b, lv)
    return q.iloc[0]


def partB():
    cl = pd.read_csv(os.path.join(V20, 'clean_P2_rev1.csv'))
    cs = pd.read_csv(os.path.join(V20, 'clean_P2_rev1_seeds.csv'))
    ft, fh = pd.read_csv(os.path.join(V20, 'far_P2_t19.csv')), pd.read_csv(os.path.join(V20, 'far_P2_heldout.csv'))
    dt, dh = (pd.read_csv(os.path.join(V20, 'far_P2_t19_differences.csv')),
              pd.read_csv(os.path.join(V20, 'far_P2_heldout_differences.csv')))
    nat = pd.read_csv(os.path.join(V20, 'natural_P2.csv'))
    L, rows = [], []
    for i, lv in enumerate(LEVELS):
        L.append(head(8, lv, i))
        for k, m in P2KEYS:
            c = cl[(cl.model_key == k) & (cl.level == lv)].iloc[0]
            a, an, h = far_get(ft, k, lv), far_get(ft, k, lv, sub='addresses not flagged before'), far_get(fh, k, lv)
            n = nat[(nat.model_key == k) & (nat.level == lv) & (nat.group == 'two transactions only')].iloc[0]
            lab = m + ('' if c.seed != c.seed else ' (seed 1)')
            L.append(f'{name(m)}{"" if c.seed != c.seed else " (seed 1)"} & {f3(c.F1)} {ci(c.F1_low, c.F1_high)} & {pct(c.test_FPR)} & '
                     f'{int(a.addresses_flagged_before)} & {p2(a.false_alarm_rate)} {pci(a.ci_low, a.ci_high)} & {p2(an.false_alarm_rate)} & '
                     f'{p2(h.false_alarm_rate)} {pci(h.ci_low, h.ci_high)} & {p2(n.false_alarm_rate)} \\\\')
            rows.append({'level': lv, 'row': lab, 'model_key': k, 'clean_F1': c.F1, 'F1_low': c.F1_low, 'F1_high': c.F1_high,
                         'test_FPR': c.test_FPR, 'AUPRC': c.AUPRC, 'sampled_flagged_before': int(a.addresses_flagged_before),
                         'far_task19': a.false_alarm_rate, 'far_task19_low': a.ci_low, 'far_task19_high': a.ci_high,
                         'far_task19_not_flagged_before': an.false_alarm_rate, 'far_task19_nfb_low': an.ci_low, 'far_task19_nfb_high': an.ci_high,
                         'far_heldout': h.false_alarm_rate, 'far_heldout_low': h.ci_low, 'far_heldout_high': h.ci_high,
                         'unchanged_two_transactions_only': n.false_alarm_rate})
        for m in ('V2-FAAT-solo', 'V2-FAAT-bal'):
            s = cs[(cs.model == m) & (cs.level == lv)].iloc[0]
            ks = [f'{m.split("-")[-1]}_r2_s{x}' for x in (1, 2, 3)]
            fa = pd.Series([far_get(ft, k, lv).false_alarm_rate for k in ks])
            fn = pd.Series([far_get(ft, k, lv, sub='addresses not flagged before').false_alarm_rate for k in ks])
            fhs = pd.Series([far_get(fh, k, lv).false_alarm_rate for k in ks])
            nb = pd.Series([far_get(ft, k, lv).addresses_flagged_before for k in ks])
            L.append(f'\\quad {name(m)}, seeds 1--3, mean (sd) & {f3(s.F1_mean)} ({s.F1_std:.3f}) & {pct(s.test_FPR_mean)} & {nb.mean():.0f} & '
                     f'{p2(fa.mean())} ({p2(fa.std())}) & {p2(fn.mean())} & {p2(fhs.mean())} ({p2(fhs.std())}) & \\\\')
            rows.append({'level': lv, 'row': f'{m}, seeds 1-3 mean', 'clean_F1': s.F1_mean, 'clean_F1_sd': s.F1_std, 'test_FPR': s.test_FPR_mean,
                         'test_FPR_sd': s.test_FPR_std, 'sampled_flagged_before': nb.mean(), 'far_task19': fa.mean(), 'far_task19_sd': fa.std(),
                         'far_task19_not_flagged_before': fn.mean(), 'far_heldout': fhs.mean(), 'far_heldout_sd': fhs.std()})
        for b, lab in (('v2r2', 'V2-FAAT'), ('csxgb', 'CS-XGBoost')):
            x, xn, y = dif_get(dt, 'bal_r2_s1', b, lv), dif_get(dt, 'bal_r2_s1', b, lv, 'addresses not flagged before'), dif_get(dh, 'bal_r2_s1', b, lv)
            L.append(f'\\quad Difference, \\mbox{{V2-FAAT-bal}} $-$ {name(lab)} & & & & {sgn(100 * x.difference, 2)} '
                     f'{cis(100 * x.ci_low, 100 * x.ci_high, 2)} & {sgn(100 * xn.difference, 2)} & {sgn(100 * y.difference, 2)} '
                     f'{cis(100 * y.ci_low, 100 * y.ci_high, 2)} & \\\\')
            rows.append({'level': lv, 'row': f'V2-FAAT-bal (seed 1) minus {lab}', 'far_task19': x.difference, 'far_task19_low': x.ci_low,
                         'far_task19_high': x.ci_high, 'far_task19_not_flagged_before': xn.difference, 'far_task19_nfb_low': xn.ci_low,
                         'far_task19_nfb_high': xn.ci_high, 'far_heldout': y.difference, 'far_heldout_low': y.ci_low, 'far_heldout_high': y.ci_high})
        if i < 2:
            L.append('\\addlinespace')
    n0 = int(ft.sample_addresses.iloc[0])
    tex = ('\\begin{table}[!htbp]\n\\centering\n'
           '\\caption{Clean performance and false alarms on changed licit P2 test addresses. Clean F1 with 95\\% bootstrap intervals (rows '
           'resampled within time steps). False-alarm rate (\\%): share of changed licit addresses that the model flags, with 95\\% bootstrap '
           f'intervals over addresses; {n0:,} licit test addresses not flagged by CS-XGBoost, XGBoost, RF or \\mbox{{V2-FAAT}} at 2\\%, '
           'each changed by three random feasible sequences of one to three operations (D1 donors, same checker and fee reserve). '
           'Training values: the operation values used in FAAT training; held-out: only values of a wider grid that are not used in '
           'training. Flagged before: sampled addresses the model flags before any change (of 2,000); Not flagged before: false-alarm '
           'rate on the draws of the other addresses. Two tx: false-positive rate on unchanged licit test addresses with two transactions '
           'only, the pattern most changes create. Differences in percentage points, paired over the same address resamples.}\n'
           '\\label{tab:faatbal_far}\n\\scriptsize\n\\setlength{\\tabcolsep}{2.5pt}\n'
           '\\begin{tabular}{l c c c c c c c}\n\\toprule\n'
           ' & & & \\multicolumn{3}{c}{Changes, training values} & Held-out changes & Unchanged \\\\\n\\cmidrule(lr){4-6}\\cmidrule(lr){7-7}\n'
           'Model & Clean F1 [95\\% CI] & Test FPR & Flagged before & False-alarm rate [95\\% CI] & Not flagged before & '
           'False-alarm rate [95\\% CI] & Two tx \\\\\n\\midrule\n' + '\n'.join(L) + '\n\\bottomrule\n\\end{tabular}\n\\end{table}\n')
    write('B', tex, rows)


def rob_get(iv, k, D, lv):
    q = iv[(iv.model_key == k) & (iv.donor == D) & (iv.level == lv)]
    assert len(q) == 1, (k, D, lv)
    return q.iloc[0]


def rdif(df, a, b, D, lv):
    q = df[(df.model_a == a) & (df.model_b == b) & (df.rule_a == D) & (df.rule_b == D) & (df.level == lv)]
    assert len(q) == 1, (a, b, D, lv)
    return q.iloc[0]


def partC():
    iv = pd.read_csv(os.path.join(V20, 'robust_P2_intervals.csv'))
    df = pd.read_csv(os.path.join(V20, 'robust_P2_differences.csv'))
    L, rows = [], []
    for i, lv in enumerate(LEVELS):
        L.append(head(4, lv, i))
        for k, m in P2KEYS:
            r1, r4 = rob_get(iv, k, 'D1', lv), rob_get(iv, k, 'D4', lv)
            lab = m + (' (seed 1)' if k.endswith('_s1') else '')
            L.append(f'{name(m)}{" (seed 1)" if k.endswith("_s1") else ""} & {f3(r1.recall_before)} & '
                     f'{f3(r1.recall_after_strongest)} {ci(r1.ci_low, r1.ci_high)} & {f3(r4.recall_after_strongest)} {ci(r4.ci_low, r4.ci_high)} \\\\')
            rows.append({'level': lv, 'row': lab, 'model_key': k, 'recall_before': r1.recall_before, 'D1': r1.recall_after_strongest,
                         'D1_low': r1.ci_low, 'D1_high': r1.ci_high, 'D4': r4.recall_after_strongest, 'D4_low': r4.ci_low, 'D4_high': r4.ci_high})
        for b, lab in (('csxgb', 'CS-XGBoost'), ('solo_r2_s1', 'V2-FAAT-solo'), ('v2r2', 'V2-FAAT')):
            x1, x4 = rdif(df, 'bal_r2_s1', b, 'D1', lv), rdif(df, 'bal_r2_s1', b, 'D4', lv)
            L.append(f'\\quad Difference, \\mbox{{V2-FAAT-bal}} $-$ {name(lab)} & & {sgn(x1.difference)} {cis(x1.ci_low, x1.ci_high)} & '
                     f'{sgn(x4.difference)} {cis(x4.ci_low, x4.ci_high)} \\\\')
            rows.append({'level': lv, 'row': f'V2-FAAT-bal minus {lab}', 'D1': x1.difference, 'D1_low': x1.ci_low, 'D1_high': x1.ci_high,
                         'D4': x4.difference, 'D4_low': x4.ci_low, 'D4_high': x4.ci_high})
        if i < 2:
            L.append('\\addlinespace')
    tex = ('\\begin{table}[!htbp]\n\\centering\n'
           '\\caption{Robustness of balanced FAAT on the P2 test set: recall after the strongest of S1 and S2 at $K=10$ ($B=0.01$~BTC) on '
           'every illicit test address that the model flags at its lowest threshold (5,023 illicit addresses), with D1 donors (used in '
           'training) and held-out D4 donors, and 95\\% cluster intervals (10,000 resamples). Clean: recall before the attack. '
           'Differences are paired over the same cluster resamples.}\n'
           '\\label{tab:faatbal_robust}\n\\footnotesize\n'
           '\\begin{tabularx}{\\textwidth}{l c C C}\n\\toprule\n'
           ' & & \\multicolumn{2}{c}{Recall after attack [95\\% cluster interval]} \\\\\n\\cmidrule(lr){3-4}\n'
           'Model & Clean & D1 & D4 \\\\\n\\midrule\n' + '\n'.join(L) + '\n\\bottomrule\n\\end{tabularx}\n\\end{table}\n')
    write('C', tex, rows)


def partD():
    cl = pd.read_csv(os.path.join(V20, 'clean_P3.csv'))
    iv = pd.read_csv(os.path.join(V20, 'robust_P3_intervals.csv'))
    df = pd.read_csv(os.path.join(V20, 'robust_P3_differences.csv'))
    ft, fh = pd.read_csv(os.path.join(V20, 'far_P3_t19.csv')), pd.read_csv(os.path.join(V20, 'far_P3_heldout.csv'))
    dt, dh = (pd.read_csv(os.path.join(V20, 'far_P3_t19_differences.csv')),
              pd.read_csv(os.path.join(V20, 'far_P3_heldout_differences.csv')))
    L, rows = [], []
    B = 'bal_r2_s1_p3'
    for i, lv in enumerate(LEVELS):
        L.append(head(6, lv, i))
        for k, m in P3KEYS:
            c = cl[(cl.model_key == k) & (cl.level == lv)].iloc[0]
            r = rob_get(iv, k, 'D1', lv)
            a, h = far_get(ft, k, lv), far_get(fh, k, lv)
            L.append(f'{name(m)} & {f3(c.F1)} {ci(c.F1_low, c.F1_high)} & {pct(c.test_FPR)} & {f3(r.recall_after_strongest)} '
                     f'{ci(r.ci_low, r.ci_high)} & {p2(a.false_alarm_rate)} {pci(a.ci_low, a.ci_high)} & '
                     f'{p2(h.false_alarm_rate)} {pci(h.ci_low, h.ci_high)} \\\\')
            rows.append({'level': lv, 'row': m, 'model_key': k, 'clean_F1': c.F1, 'F1_low': c.F1_low, 'F1_high': c.F1_high,
                         'test_FPR': c.test_FPR, 'recall_before': r.recall_before, 'recall_after': r.recall_after_strongest,
                         'ra_low': r.ci_low, 'ra_high': r.ci_high, 'far_changes': a.false_alarm_rate, 'far_low': a.ci_low,
                         'far_high': a.ci_high, 'sampled_flagged_before': int(a.addresses_flagged_before),
                         'far_heldout': h.false_alarm_rate, 'far_heldout_low': h.ci_low, 'far_heldout_high': h.ci_high})
        for b, lab in (('csxgb_p3', 'CS-XGBoost'), ('v2r2_p3', 'V2-FAAT-solo')):
            x, y, z = rdif(df, B, b, 'D1', lv), dif_get(dt, B, b, lv), dif_get(dh, B, b, lv)
            L.append(f'\\quad Difference, \\mbox{{V2-FAAT-bal}} $-$ {name(lab)} & & & {sgn(x.difference)} {cis(x.ci_low, x.ci_high)} & '
                     f'{sgn(100 * y.difference, 2)} {cis(100 * y.ci_low, 100 * y.ci_high, 2)} & {sgn(100 * z.difference, 2)} '
                     f'{cis(100 * z.ci_low, 100 * z.ci_high, 2)} \\\\')
            rows.append({'level': lv, 'row': f'V2-FAAT-bal minus {lab}', 'recall_after': x.difference, 'ra_low': x.ci_low, 'ra_high': x.ci_high,
                         'far_changes': y.difference, 'far_low': y.ci_low, 'far_high': y.ci_high, 'far_heldout': z.difference,
                         'far_heldout_low': z.ci_low, 'far_heldout_high': z.ci_high})
        if i < 2:
            L.append('\\addlinespace')
    n_ill = int(cl.illicit_test_rows.iloc[0])
    n0 = int(ft.sample_addresses.iloc[0])
    tex = ('\\begin{table}[!htbp]\n\\centering\n'
           '\\caption{Balanced FAAT on the second temporal split P3 (fit steps 1--20, validation 21--24, test 25--34; '
           f'{n_ill:,} illicit test addresses), P2 hyperparameters unchanged, seed 1. \\mbox{{V2-FAAT-solo}} on P3 is \\mbox{{V2-FAAT}} '
           'retrained on P3 by the same two FAAT rounds. Clean F1 with 95\\% bootstrap intervals (rows resampled within time steps); recall after the strongest of '
           'S1 and S2 at $K=10$ with D1 donors on every flagged illicit test address, with 95\\% cluster intervals; false-alarm rate (\\%) on '
           f'{n0:,} licit P3 test addresses not flagged by any of the three models at 2\\%, each changed three times with the operation '
           'values used in training (changes) or with held-out values of a wider grid (held-out), with 95\\% bootstrap intervals over addresses. '
           'Differences are paired over the same resamples (false alarms in percentage points).}\n'
           '\\label{tab:faatbal_p3}\n\\scriptsize\n\\setlength{\\tabcolsep}{3pt}\n'
           '\\begin{tabular}{l c c c c c}\n\\toprule\n'
           'Model & Clean F1 [95\\% CI] & Test FPR & Recall after attack [95\\% CI] & False-alarm rate, changes [95\\% CI] & '
           'False-alarm rate, held-out [95\\% CI] \\\\\n\\midrule\n' + '\n'.join(L) + '\n\\bottomrule\n\\end{tabular}\n\\end{table}\n')
    write('D', tex, rows)


def partE():
    e = pd.read_csv(os.path.join(V20, 'e_intervals.csv'))
    o14 = pd.read_csv(os.path.join(ROOT, 'data', 'v15', 'adaptive_intervals.csv'))
    o15 = pd.read_csv(os.path.join(ROOT, 'data', 'v16', 'subset_intervals.csv'))
    cols = ('recall before attack', 'strongest of S1 and S2', 'defence-aware', 'surrogate-guided', 'all attacks combined')
    L, rows = [], []
    for i, lv in enumerate(LEVELS):
        L.append(head(6, lv, i))
        q = e[e.level == lv].set_index('quantity')
        n_att = int(q.loc['all attacks combined'].attacked_rows)
        L.append(f'{name("V2-FAAT-bal")} ({n_att} flagged) & ' + ' & '.join(f'{f3(q.loc[c].estimate)} {ci(q.loc[c].ci_low, q.loc[c].ci_high)}'
                                                                      for c in cols) + ' \\\\')
        rec = {'level': lv, 'row': 'V2-FAAT-bal (seed 1)', 'attacked_rows': n_att}
        for c in cols:
            rec.update({c: q.loc[c].estimate, f'{c} low': q.loc[c].ci_low, f'{c} high': q.loc[c].ci_high})
        rows.append(rec)
        if lv == '1%':
            refs = [('V2-FAAT, earlier attacks and attacks ii, iii', o14[(o14.level == lv) & (o14.quantity == 'strongest of all attacks (b)')].iloc[0]),
                    ('V2-FAAT, all attacks', o15[(o15.level == lv) & (o15.model == 'V2_r2 alone') & (o15.set == '(d) all attacks')].iloc[0]),
                    ('V2-FAAT-x, earlier attacks and attacks ii, iii', o15[(o15.level == lv) & (o15.model == 'V2_x4') &
                                                                           (o15.set == '(b) with the task-14 attacks')].iloc[0]),
                    ('V2-FAAT-x, all attacks', o15[(o15.level == lv) & (o15.model == 'V2_x4') & (o15.set == '(d) all attacks')].iloc[0])]
            for lab, r in refs:
                L.append(f'\\quad {lab.replace("V2-FAAT-x", chr(92) + "mbox{V2-FAAT-x}").replace("V2-FAAT,", chr(92) + "mbox{V2-FAAT},")} '
                         f'& & & & & {f3(r.estimate)} {ci(r.ci_low, r.ci_high)} \\\\')
                rows.append({'level': lv, 'row': lab, 'all attacks combined': r.estimate, 'all attacks combined low': r.ci_low,
                             'all attacks combined high': r.ci_high})
        if i < 2:
            L.append('\\addlinespace')
    tex = ('\\begin{table}[!htbp]\n\\centering\n'
           '\\caption{Adaptive attacks on balanced FAAT: estimated recall after attack of \\mbox{V2-FAAT-bal} (seed 1) on a subset of 100 '
           'illicit P2 test addresses in 31 linked groups (the subset used for \\mbox{V2-FAAT}), extrapolated per time step to all '
           'flagged illicit test addresses, with 95\\% cluster intervals (10,000 resamples). All attacks at $K=10$ with D1 donors. '
           'Defence-aware: the search that ranks changes by the model\'s own feature contributions; surrogate-guided: the search guided '
           'by a neural surrogate of the model. All attacks combined: an address is evaded if any of the four attacks evades it. Rows '
           'below: the earlier values for \\mbox{V2-FAAT} and \\mbox{V2-FAAT-x} at 1\\%, which combine more attacks (S1 to S4, wide '
           'beam, a broader search and, for all attacks, a second generation of operation values).}\n'
           '\\label{tab:faatbal_adaptive}\n\\scriptsize\n\\setlength{\\tabcolsep}{3pt}\n'
           '\\begin{tabular}{l c c c c c}\n\\toprule\n'
           'Model & Clean recall & Strongest of S1, S2 & Defence-aware & Surrogate-guided & All attacks combined \\\\\n\\midrule\n'
           + '\n'.join(L) + '\n\\bottomrule\n\\end{tabular}\n\\end{table}\n')
    write('E', tex, rows)


if __name__ == '__main__':
    {'A': partA, 'B': partB, 'C': partC, 'D': partD, 'E': partE}[sys.argv[1]]()

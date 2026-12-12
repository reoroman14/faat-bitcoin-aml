# -*- coding: utf-8 -*-
# Task 21: paper-ready tables (LaTeX booktabs in the format of Tables 9 and 10 of paper_v35\main.tex: recall and F1 with three decimals and
# [low, high] intervals, FPR and false-alarm rates as percentages with two decimals, one block per validation FPR level) and the same
# numbers as CSV. The helpers are those of tools\task20\tables20.py (imported unchanged); paper names only.
#   python tables21.py A|B|C|W|D|E   data\v21\table_part<X>.tex and .csv (W: the deployment what-if table of part C, table_partC_whatif).
# Refuses to overwrite.
import json
import os
import re
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task21')
from far21 import selected  # noqa: E402
from t21 import RATIO_VALUE, ROOT, SEEDS, TABLE_NAME, V21, key_of, refuse_if_exists  # noqa: E402
import tables20 as T  # noqa: E402
from tables20 import LEVELS, LVK, ci, cis, dif_get, f3, far_get, head, p2, pci, pct, rdif, rob_get, sgn  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SEL = selected()
VARS = ('solo', 'r010', 'r025', 'r050', 'bal')


def nm(v):
    # paper name of a model in a table cell (the selected ratio in bold)
    if v in ('csxgb', 'csxgb_p3'):
        return 'CS-XGBoost'
    if v == 'v2r2':
        return '\\mbox{V2-FAAT}'
    s = {'solo': '\\mbox{V2-FAAT-solo} (ratio 0)', 'bal': '\\mbox{V2-FAAT-bal} (ratio 1)'}.get(v, f'FAAT, licit ratio {RATIO_VALUE[v]:.2f}')
    return f'\\textbf{{{s}}}' if v == SEL else s


def plain(v):
    return re.sub(r'\\(textbf|mbox)\{(.*?)\}', r'\2', nm(v)).replace('{', '').replace('}', '')


def write(x, tex, rows):
    outs = [os.path.join(V21, f'table_part{x}.tex'), os.path.join(V21, f'table_part{x}.csv')]
    refuse_if_exists(*outs)
    with open(outs[0], 'w', encoding='utf-8', newline='\n') as h:
        h.write(tex)
    pd.DataFrame(rows).to_csv(outs[1], index=False)
    print(tex)


def run_seconds(log):
    with open(log, encoding='utf-8', errors='replace') as h:
        m = re.findall(r'^done in (\d+) s', h.read(), re.M)
    return float(m[-1])


def partA():
    L, rows = [], []
    for v in ('r010', 'r025', 'r050'):
        for s in SEEDS:
            d = [json.load(open(os.path.join(V21, 'models', f'V2_{v}_r{r}_s{s}_info.json'), encoding='utf-8')) for r in (1, 2)]
            r1, r2 = d[1]['rounds']
            th = d[1]['thresholds']
            g = run_seconds(os.path.join(ROOT, 'logs', f'task21_A_run_p2_r2_{v}_s{s}.log'))
            t = d[0]['seconds'] + g + d[1]['seconds']
            rec = {'model': plain(v), 'ratio': RATIO_VALUE[v], 'seed': s, 'r1_illicit_rows': r1['illicit_rows_added'], 'r1_licit_rows': r1['licit_rows_added'],
                   'r1_licit_addresses': r1['licit_addresses'], 'r2_illicit_rows': r2['illicit_rows_added'], 'r2_licit_rows': r2['licit_rows_added'],
                   'r2_licit_addresses': r2['licit_addresses'], 'r2_attacked_rows': r2['rows_attacked'], 'training_rows': d[1]['training_rows'],
                   'training_illicit': d[1]['training_illicit'], 'fit_r1_seconds': d[0]['seconds'], 'greedy_r2_seconds': g,
                   'fit_r2_seconds': d[1]['seconds'], 'training_minutes': t / 60, 'clean_val_F1': d[1]['clean_val_F1']}
            rec.update({f'threshold_{lv}': th[LVK[lv]] for lv in LEVELS})
            rows.append(rec)
            L.append(f'{RATIO_VALUE[v]:.2f} & {s} & {rec["r1_illicit_rows"]:,} & {rec["r1_licit_rows"]:,} & {rec["r2_illicit_rows"]:,} & '
                     f'{rec["r2_licit_rows"]:,} & {rec["training_rows"]:,} & ' + ' & '.join(f'{th[LVK[lv]]:.3f}' for lv in LEVELS) +
                     f' & {t / 60:.1f} \\\\')
        if v != 'r050':
            L.append('\\addlinespace')
    tex = ('\\begin{table}[!htbp]\n\\centering\n'
           '\\caption{Training data of FAAT with a licit ratio $r$. Each build repeats the two rounds of \\mbox{V2-FAAT-bal} with '
           '$\\lfloor r \\times$ attacked illicit rows of the round$\\rfloor$ licit rows per round (licit fit addresses changed by a random '
           'feasible sequence of one to three operations; the changed address and every new address). Ratio 0 is \\mbox{V2-FAAT-solo} and '
           'ratio 1 is \\mbox{V2-FAAT-bal}. Training rows include the 45,571 clean fit rows. Thresholds at validation FPR 0.5\\%, 1\\% and '
           '2\\%, set on clean licit validation rows. Time: both fits and the round-2 attack search (six processes), in minutes.}\n'
           '\\label{tab:faatratio_train}\n\\scriptsize\n\\setlength{\\tabcolsep}{3pt}\n'
           '\\begin{tabular}{c c r r r r r c c c r}\n\\toprule\n'
           ' & & \\multicolumn{2}{c}{Round 1} & \\multicolumn{2}{c}{Round 2} & & \\multicolumn{3}{c}{Threshold} & \\\\\n'
           '\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){8-10}\n'
           'Ratio & Seed & Illicit & Licit & Illicit & Licit & Training rows & 0.5\\% & 1\\% & 2\\% & Time \\\\\n\\midrule\n'
           + '\n'.join(L) + '\n\\bottomrule\n\\end{tabular}\n\\end{table}\n')
    write('A', tex, rows)


def partB():
    fv = pd.read_csv(os.path.join(V21, 'far_val.csv'))
    sel = pd.read_csv(os.path.join(V21, 'selection.csv'))
    L, rows = [], []
    for i, lv in enumerate(LEVELS):
        L.append(head(5, lv, i))
        for k in ('csxgb', 'v2r2'):
            a = far_get(fv, k, lv)
            L.append(f'{nm(k)} & {p2(a.false_alarm_rate)} {pci(a.ci_low, a.ci_high)} & & & \\\\')
            rows.append({'level': lv, 'model': plain(k), 'seed1': a.false_alarm_rate, 'seed1_low': a.ci_low, 'seed1_high': a.ci_high})
        for v in VARS:
            c = [far_get(fv, key_of(v, 2, s), lv) for s in SEEDS]
            m = far_get(fv, f'{v}_mean', lv)
            L.append(f'{nm(v)} & ' + ' & '.join(f'{p2(x.false_alarm_rate)} {pci(x.ci_low, x.ci_high)}' for x in c) +
                     f' & {p2(m.false_alarm_rate)} {pci(m.ci_low, m.ci_high)} \\\\')
            rec = {'level': lv, 'model': plain(v), 'ratio': RATIO_VALUE[v], 'mean': m.false_alarm_rate, 'mean_low': m.ci_low, 'mean_high': m.ci_high}
            for s, x in zip(SEEDS, c):
                rec.update({f'seed{s}': x.false_alarm_rate, f'seed{s}_low': x.ci_low, f'seed{s}_high': x.ci_high})
            rows.append(rec)
        if i < 2:
            L.append('\\addlinespace')
    s = sel[sel.row == 'selected'].iloc[0]
    cs = sel[sel.row == 'reference'].iloc[0]
    n0 = int(fv.sample_addresses.iloc[0])
    rule = ('the smallest ratio whose mean validation false-alarm rate at 1\\% is not higher than that of CS-XGBoost '
            f'({100 * cs.val_far_1pct_mean:.2f}\\%)') if 'smallest' in s.rule_result else \
        f'no ratio reaches the CS-XGBoost rate ({100 * cs.val_far_1pct_mean:.2f}\\%), so the ratio with the lowest mean is taken'
    tex = ('\\begin{table}[!htbp]\n\\centering\n'
           '\\caption{Validation false-alarm rate (\\%) used to choose the licit ratio: share of changed licit validation addresses '
           f'(time steps 31--34) that the model flags. {n0:,} licit validation addresses not flagged at 2\\% by any of the compared '
           'models, each changed by three random feasible sequences of one to three operations (operation values used in training, D1 '
           'donors, same checker and fee reserve); 95\\% bootstrap intervals over addresses (10,000 resamples). Mean: mean over the three '
           f'seeds. Selected (bold): ratio {s.ratio:g}, {rule}. No test row is used.}}\n'
           '\\label{tab:faatratio_val}\n\\scriptsize\n\\setlength{\\tabcolsep}{3pt}\n'
           '\\begin{tabular}{l c c c c}\n\\toprule\n'
           'Model & Seed 1 [95\\% CI] & Seed 2 [95\\% CI] & Seed 3 [95\\% CI] & Mean [95\\% CI] \\\\\n\\midrule\n'
           + '\n'.join(L) + '\n\\bottomrule\n\\end{tabular}\n\\end{table}\n')
    write('B', tex, rows)


def partC():
    cl = pd.read_csv(os.path.join(V21, 'clean_P2.csv'))
    cs = pd.read_csv(os.path.join(V21, 'clean_P2_seeds.csv'))
    ft, fh = pd.read_csv(os.path.join(V21, 'far_P2_t19.csv')), pd.read_csv(os.path.join(V21, 'far_P2_heldout.csv'))
    dt = pd.read_csv(os.path.join(V21, 'far_P2_t19_differences.csv'))
    iv = pd.read_csv(os.path.join(V21, 'robust_P2_intervals.csv'))
    df = pd.read_csv(os.path.join(V21, 'robust_P2_differences.csv'))
    S1 = key_of(SEL, 2, 1)
    L, rows = [], []
    for i, lv in enumerate(LEVELS):
        L.append(head(7, lv, i))
        for k, v in [('csxgb', 'csxgb'), ('v2r2', 'v2r2')] + [(key_of(v, 2, 1), v) for v in VARS]:
            c = cl[(cl.model_key == k) & (cl.level == lv)].iloc[0]
            a, h = far_get(ft, k, lv), far_get(fh, k, lv)
            r1 = rob_get(iv, k, 'D1', lv)
            q4 = iv[(iv.model_key == k) & (iv.donor == 'D4') & (iv.level == lv)]
            d4 = f'{f3(q4.recall_after_strongest.iloc[0])} {ci(q4.ci_low.iloc[0], q4.ci_high.iloc[0])}' if len(q4) else '--'
            L.append(f'{nm(v)} & {f3(c.F1)} {ci(c.F1_low, c.F1_high)} & {pct(c.test_FPR)} & {p2(a.false_alarm_rate)} {pci(a.ci_low, a.ci_high)} & '
                     f'{p2(h.false_alarm_rate)} {pci(h.ci_low, h.ci_high)} & {f3(r1.recall_after_strongest)} {ci(r1.ci_low, r1.ci_high)} & {d4} \\\\')
            rows.append({'level': lv, 'model': plain(v), 'ratio': RATIO_VALUE.get(v, np.nan), 'seed': 1 if v in VARS else np.nan, 'clean_F1': c.F1,
                         'F1_low': c.F1_low, 'F1_high': c.F1_high, 'test_FPR': c.test_FPR, 'AUPRC': c.AUPRC, 'far_changes': a.false_alarm_rate,
                         'far_changes_low': a.ci_low, 'far_changes_high': a.ci_high, 'far_heldout': h.false_alarm_rate, 'far_heldout_low': h.ci_low,
                         'far_heldout_high': h.ci_high, 'recall_before': r1.recall_before, 'recall_after_D1': r1.recall_after_strongest,
                         'D1_low': r1.ci_low, 'D1_high': r1.ci_high, 'recall_after_D4': q4.recall_after_strongest.iloc[0] if len(q4) else np.nan,
                         'D4_low': q4.ci_low.iloc[0] if len(q4) else np.nan, 'D4_high': q4.ci_high.iloc[0] if len(q4) else np.nan})
        L.append('\\quad Seeds 1--3, mean (sd): & & & & & & \\\\')
        for v in VARS:
            s = cs[(cs.model == TABLE_NAME[v]) & (cs.level == lv)].iloc[0]
            a, h = far_get(ft, f'{v}_mean', lv), far_get(fh, f'{v}_mean', lv)
            sd = np.std([far_get(ft, key_of(v, 2, x), lv).false_alarm_rate for x in SEEDS], ddof=1)
            L.append(f'\\quad {nm(v)} & {f3(s.F1_mean)} ({s.F1_std:.3f}) & {pct(s.test_FPR_mean)} & {p2(a.false_alarm_rate)} ({p2(sd)}) '
                     f'{pci(a.ci_low, a.ci_high)} & {p2(h.false_alarm_rate)} {pci(h.ci_low, h.ci_high)} & & \\\\')
            rows.append({'level': lv, 'model': plain(v) + ', seeds 1-3 mean', 'ratio': RATIO_VALUE[v], 'clean_F1': s.F1_mean, 'clean_F1_sd': s.F1_std,
                         'test_FPR': s.test_FPR_mean, 'far_changes': a.false_alarm_rate, 'far_changes_sd': sd, 'far_changes_low': a.ci_low,
                         'far_changes_high': a.ci_high, 'far_heldout': h.false_alarm_rate, 'far_heldout_low': h.ci_low, 'far_heldout_high': h.ci_high})
        for b in ('csxgb', 'v2r2', key_of('solo', 2, 1)):
            if b == S1:
                continue
            bv = b.split('_')[0] if b.startswith('solo') else b
            x1 = rdif(df, S1, b, 'D1', lv)
            fa = dif_get(dt, S1, b, lv) if b in ('csxgb', 'v2r2') else None
            ftxt = f'{sgn(100 * fa.difference, 2)} {cis(100 * fa.ci_low, 100 * fa.ci_high, 2)}' if fa is not None else ''
            L.append(f'\\quad Difference, selected $-$ {re.sub(r" [(]ratio 0[)]", "", nm(bv))} & & & {ftxt} & & '
                     f'{sgn(x1.difference)} {cis(x1.ci_low, x1.ci_high)} & \\\\')
            rows.append({'level': lv, 'model': f'selected ({plain(SEL)}) minus {plain(bv)}', 'recall_after_D1': x1.difference, 'D1_low': x1.ci_low,
                         'D1_high': x1.ci_high, 'far_changes': fa.difference if fa is not None else np.nan,
                         'far_changes_low': fa.ci_low if fa is not None else np.nan, 'far_changes_high': fa.ci_high if fa is not None else np.nan})
        if i < 2:
            L.append('\\addlinespace')
    n0 = int(ft.sample_addresses.iloc[0])
    n_ill = int(cl.illicit_test_rows.iloc[0])
    tex = ('\\begin{table}[!htbp]\n\\centering\n'
           '\\caption{The licit ratio on the P2 test set (seed 1; selected ratio in bold). Clean F1 with 95\\% bootstrap intervals (rows '
           f'resampled within time steps, {n_ill:,} illicit test addresses). False-alarm rate (\\%): share of changed licit test addresses '
           f'that the model flags ({n0:,} licit test addresses, each changed three times, with the operation values used in training or with '
           'held-out values of a wider grid), 95\\% bootstrap intervals over addresses. Recall after the strongest of S1 and S2 at $K=10$ '
           '($B=0.01$~BTC) on every flagged illicit test address, with D1 donors (used in training) and held-out D4 donors, 95\\% cluster '
           'intervals (10,000 resamples); -- : not run. Seed means: interval of the seed mean over the same address resamples. '
           'Differences paired over the same resamples (false alarms in percentage points).}\n'
           '\\label{tab:faatratio_test}\n\\scriptsize\n\\setlength{\\tabcolsep}{2.5pt}\n'
           '\\begin{tabular}{l c c c c c c}\n\\toprule\n'
           ' & & & \\multicolumn{2}{c}{False-alarm rate [95\\% CI]} & \\multicolumn{2}{c}{Recall after attack [95\\% CI]} \\\\\n'
           '\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\n'
           'Model & Clean F1 [95\\% CI] & Test FPR & Training values & Held-out & D1 & D4 \\\\\n\\midrule\n'
           + '\n'.join(L) + '\n\\bottomrule\n\\end{tabular}\n\\end{table}\n')
    write('C', tex, rows)


def partW():
    w = pd.read_csv(os.path.join(V21, 'whatif.csv'))
    ps = sorted(w.p_changed.unique())
    L, rows = [], []
    for k in w.model_key.unique():
        q = w[w.model_key == k].set_index('p_changed')
        v = 'csxgb' if k == 'csxgb' else ('v2r2' if k == 'v2r2' else k.split('_')[0])
        L.append(f'{nm(v)} & ' + ' & '.join(pct(q.loc[p].FPR_p) for p in ps) + ' \\\\')
        rows.append({'model': plain(v), **{f'p={p:g}': q.loc[p].FPR_p for p in ps}, **{f'p={p:g} low': q.loc[p].FPR_p_low for p in ps},
                     **{f'p={p:g} high': q.loc[p].FPR_p_high for p in ps}, 'note': 'what-if: p is not measured'})
    tex = ('\\begin{table}[!htbp]\n\\centering\n'
           '\\caption{What-if: expected false-positive rate at validation FPR 1\\% if a share $p$ of licit addresses changed their pattern '
           'as in the test changes with training values, $(1-p)\\,\\mathrm{FPR}_\\mathrm{test} + p\\,\\mathrm{FAR}_\\mathrm{changed}$ '
           '(seed 1). The share $p$ is not measured; the table is a what-if, not an estimate.}\n'
           '\\label{tab:faatratio_whatif}\n\\footnotesize\n'
           '\\begin{tabular}{l ' + 'c ' * len(ps) + '}\n\\toprule\n'
           'Model & ' + ' & '.join(f'$p={100 * p:g}\\%$' for p in ps) + ' \\\\\n\\midrule\n'
           + '\n'.join(L) + '\n\\bottomrule\n\\end{tabular}\n\\end{table}\n')
    write('C_whatif', tex, rows)


def partD():
    cl = pd.read_csv(os.path.join(V21, 'clean_P3.csv'))
    iv = pd.read_csv(os.path.join(V21, 'robust_P3_intervals.csv'))
    df = pd.read_csv(os.path.join(V21, 'robust_P3_differences.csv'))
    ft, fh = pd.read_csv(os.path.join(V21, 'far_P3_t19.csv')), pd.read_csv(os.path.join(V21, 'far_P3_heldout.csv'))
    dt, dh = pd.read_csv(os.path.join(V21, 'far_P3_t19_differences.csv')), pd.read_csv(os.path.join(V21, 'far_P3_heldout_differences.csv'))
    S3 = key_of(SEL, 2, 1, 'P3')
    keys = [('csxgb_p3', 'csxgb'), ('v2r2_p3', 'solo'), (S3, SEL), (key_of('bal', 2, 1, 'P3'), 'bal')]
    L, rows = [], []
    for i, lv in enumerate(LEVELS):
        L.append(head(6, lv, i))
        for k, v in keys:
            c = cl[(cl.model_key == k) & (cl.level == lv)].iloc[0]
            r = rob_get(iv, k, 'D1', lv)
            a, h = far_get(ft, k, lv), far_get(fh, k, lv)
            L.append(f'{nm(v)} & {f3(c.F1)} {ci(c.F1_low, c.F1_high)} & {pct(c.test_FPR)} & {f3(r.recall_after_strongest)} '
                     f'{ci(r.ci_low, r.ci_high)} & {p2(a.false_alarm_rate)} {pci(a.ci_low, a.ci_high)} & {p2(h.false_alarm_rate)} {pci(h.ci_low, h.ci_high)} \\\\')
            rows.append({'level': lv, 'model': plain(v), 'model_key': k, 'clean_F1': c.F1, 'F1_low': c.F1_low, 'F1_high': c.F1_high,
                         'test_FPR': c.test_FPR, 'recall_before': r.recall_before, 'recall_after': r.recall_after_strongest, 'ra_low': r.ci_low,
                         'ra_high': r.ci_high, 'far_changes': a.false_alarm_rate, 'far_low': a.ci_low, 'far_high': a.ci_high,
                         'far_heldout': h.false_alarm_rate, 'far_heldout_low': h.ci_low, 'far_heldout_high': h.ci_high})
        for b, bv in keys:
            if b == S3:
                continue
            x, y, z = rdif(df, S3, b, 'D1', lv), dif_get(dt, S3, b, lv), dif_get(dh, S3, b, lv)
            L.append(f'\\quad Difference, selected $-$ {re.sub(r" [(]ratio [01][)]", "", nm(bv))} & & & {sgn(x.difference)} {cis(x.ci_low, x.ci_high)} & '
                     f'{sgn(100 * y.difference, 2)} {cis(100 * y.ci_low, 100 * y.ci_high, 2)} & {sgn(100 * z.difference, 2)} '
                     f'{cis(100 * z.ci_low, 100 * z.ci_high, 2)} \\\\')
            rows.append({'level': lv, 'model': f'selected minus {plain(bv)}', 'recall_after': x.difference, 'ra_low': x.ci_low, 'ra_high': x.ci_high,
                         'far_changes': y.difference, 'far_low': y.ci_low, 'far_high': y.ci_high, 'far_heldout': z.difference,
                         'far_heldout_low': z.ci_low, 'far_heldout_high': z.ci_high})
        if i < 2:
            L.append('\\addlinespace')
    n_ill, n0 = int(cl.illicit_test_rows.iloc[0]), int(ft.sample_addresses.iloc[0])
    tex = ('\\begin{table}[!htbp]\n\\centering\n'
           '\\caption{The selected licit ratio (bold) on the second temporal split P3 (fit steps 1--20, validation 21--24, test 25--34; '
           f'{n_ill:,} illicit test addresses), P2 hyperparameters unchanged, seed 1. Clean F1 with 95\\% bootstrap intervals; recall after '
           'the strongest of S1 and S2 at $K=10$ with D1 donors on every flagged illicit test address, 95\\% cluster intervals; false-alarm '
           f'rate (\\%) on {n0:,} licit P3 test addresses not flagged at 2\\%, each changed three times with the operation values used in '
           'training (changes) or with held-out values (held-out), 95\\% bootstrap intervals over addresses. Differences paired over the '
           'same resamples (false alarms in percentage points).}\n'
           '\\label{tab:faatratio_p3}\n\\scriptsize\n\\setlength{\\tabcolsep}{3pt}\n'
           '\\begin{tabular}{l c c c c c}\n\\toprule\n'
           'Model & Clean F1 [95\\% CI] & Test FPR & Recall after attack [95\\% CI] & False-alarm rate, changes [95\\% CI] & '
           'False-alarm rate, held-out [95\\% CI] \\\\\n\\midrule\n' + '\n'.join(L) + '\n\\bottomrule\n\\end{tabular}\n\\end{table}\n')
    write('D', tex, rows)


def partE():
    e = pd.read_csv(os.path.join(V21, 'e_intervals.csv'))
    e20 = pd.read_csv(os.path.join(ROOT, 'data', 'v20', 'e_intervals.csv'))
    o14 = pd.read_csv(os.path.join(ROOT, 'data', 'v15', 'adaptive_intervals.csv'))
    o15 = pd.read_csv(os.path.join(ROOT, 'data', 'v16', 'subset_intervals.csv'))
    cols = ('recall before attack', 'strongest of S1 and S2', 'defence-aware', 'surrogate-guided', 'all attacks combined')
    L, rows = [], []
    for i, lv in enumerate(LEVELS):
        L.append(head(6, lv, i))
        for lab, src, v in ((nm(SEL), e, SEL), (nm('bal'), e20, 'bal')):
            q = src[src.level == lv].set_index('quantity')
            n_att = int(q.loc['all attacks combined'].attacked_rows)
            L.append(f'{lab} ({n_att} flagged) & ' + ' & '.join(f'{f3(q.loc[c].estimate)} {ci(q.loc[c].ci_low, q.loc[c].ci_high)}' for c in cols) + ' \\\\')
            rec = {'level': lv, 'model': plain(v), 'attacked_rows': n_att}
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
                rows.append({'level': lv, 'model': lab, 'all attacks combined': r.estimate, 'all attacks combined low': r.ci_low,
                             'all attacks combined high': r.ci_high})
        if i < 2:
            L.append('\\addlinespace')
    tex = ('\\begin{table}[!htbp]\n\\centering\n'
           '\\caption{Adaptive attacks on the selected licit ratio (bold, seed 1) and on \\mbox{V2-FAAT-bal}: estimated recall after attack on '
           'the subset of 100 illicit P2 test addresses used for \\mbox{V2-FAAT}, extrapolated per time step to all flagged illicit test '
           'addresses, with 95\\% cluster intervals (10,000 resamples). All attacks at $K=10$ with D1 donors. Defence-aware: the search that '
           'ranks changes by the model\'s own feature contributions; surrogate-guided: the search guided by a neural surrogate of the model. '
           'All attacks combined: an address is evaded if any of the four attacks evades it. Rows below: the earlier values for '
           '\\mbox{V2-FAAT} and \\mbox{V2-FAAT-x} at 1\\%, which combine more attacks.}\n'
           '\\label{tab:faatratio_adaptive}\n\\scriptsize\n\\setlength{\\tabcolsep}{3pt}\n'
           '\\begin{tabular}{l c c c c c}\n\\toprule\n'
           'Model & Clean recall & Strongest of S1, S2 & Defence-aware & Surrogate-guided & All attacks combined \\\\\n\\midrule\n'
           + '\n'.join(L) + '\n\\bottomrule\n\\end{tabular}\n\\end{table}\n')
    write('E', tex, rows)


def partO():
    # part C2/C3 (supplementary): false alarms by operation (task-19 changes, P2, seed 1) and false-positive rate of unchanged licit
    # test addresses in the natural groups with the patterns that the operations create
    far = pd.read_csv(os.path.join(V21, 'far_P2_t19.csv'))
    nat = pd.read_csv(os.path.join(V21, 'natural_P2.csv'))
    ops = ('A1', 'A2', 'A3', 'A4', 'A5', 'A6')
    ng = ('all licit addresses', 'two transactions only', 'one transaction with 3+ outputs', 'at least one output to a new address')
    keys = [('csxgb', 'csxgb'), ('v2r2', 'v2r2')] + [(v, key_of(v, 2, 1)) for v in VARS]
    L, rows = [], []

    def q(x):
        return f'{100 * x:.2f}'

    for i, lv in enumerate(LEVELS):
        L.append(f'\\multicolumn{{12}}{{l}}{{\\textit{{({"abc"[i]}) Validation FPR {lv.replace("%", chr(92) + "%")}}}}} \\\\')
        for v, k in keys:
            a = far[(far.model_key == k) & (far.level == lv) & (far.draws_of == 'all addresses')].set_index('group')
            n = nat[(nat.model_key == k) & (nat.level == lv)].set_index('group')
            r = a.loc['all']
            rec = {'level': lv, 'model': plain(v), 'model_key': k, 'after_change': r.false_alarm_rate, 'low': r.ci_low, 'high': r.ci_high}
            rec.update({o: a.loc[o].false_alarm_rate for o in ops})
            rec.update({f'unchanged: {g}': n.loc[g].false_alarm_rate for g in ng})
            rows.append(rec)
            L.append(f'{nm(v)} & {q(r.false_alarm_rate)} [{q(r.ci_low)}, {q(r.ci_high)}] & ' + ' & '.join(q(a.loc[o].false_alarm_rate) for o in ops)
                     + ' & ' + ' & '.join(q(n.loc[g].false_alarm_rate) for g in ng) + ' \\\\')
        if i < 2:
            L.append('\\addlinespace')
    a0 = far.iloc[0]
    tex = ('\\begin{table}[!htbp]\n\\centering\n'
           '\\caption{False alarms on licit P2 test addresses by licit ratio (\\%, seed 1; selected ratio in bold). After change: '
           + f'{int(a0.sample_addresses):,}' + ' licit test addresses, each changed by three random feasible sequences of one to three '
           'operations (values used in training, D1 donors); share of changed addresses flagged, 95\\% bootstrap intervals over addresses; '
           'A1--A6: sequences that contain the operation. Unchanged: false-positive rate on all licit test addresses and on three groups '
           'with the patterns that the operations create.}\n'
           '\\label{tab:faatratio_ops}\n\\scriptsize\n\\setlength{\\tabcolsep}{2.5pt}\n'
           '\\begin{tabular}{l c c c c c c c c c c c}\n\\toprule\n'
           ' & & \\multicolumn{6}{c}{After change, by operation} & \\multicolumn{4}{c}{Unchanged licit addresses} \\\\\n'
           '\\cmidrule(lr){3-8}\\cmidrule(lr){9-12}\n'
           'Model & After change [95\\% CI] & A1 & A2 & A3 & A4 & A5 & A6 & All & Two tx & 3+ outputs & New address \\\\\n\\midrule\n'
           + '\n'.join(L) + '\n\\bottomrule\n\\end{tabular}\n\\end{table}\n')
    write('C_ops', tex, rows)


if __name__ == '__main__':
    {'A': partA, 'B': partB, 'C': partC, 'W': partW, 'O': partO, 'D': partD, 'E': partE}[sys.argv[1]]()

# -*- coding: utf-8 -*-
# Task 4, step 7: markdown tables for the report (validation table, summary table, extra groups, per-step F1,
# causal construction per step). Output: tools\task04\out\md_tables.md
import os

import numpy as np
import pandas as pd

OUT = r'D:\BitcoinAML_SGNN\tools\task04\out'
REPORTS = r'D:\BitcoinAML_SGNN\reports'
lines = []


def md(df):
    cols = list(df.columns)
    s = ['| ' + ' | '.join(str(c) for c in cols) + ' |', '|' + '---|' * len(cols)]
    for _, r in df.iterrows():
        s.append('| ' + ' | '.join(str(r[c]) for c in cols) + ' |')
    return '\n'.join(s)


def g(v, nd=6):
    # compact number format: integers without decimals, otherwise up to nd significant digits
    if isinstance(v, (int, np.integer)):
        return f'{v:,}'
    if np.isnan(v):
        return 'nan'
    if float(v).is_integer() and abs(v) >= 1:
        return f'{int(v):,}'
    return f'{v:.{nd}g}'


# ---- validation table
v = pd.read_csv(os.path.join(OUT, 'validation_table.csv'))
ex = pd.read_csv(os.path.join(OUT, 'validation_examples.csv'))
vt = pd.DataFrame({'#': range(1, len(v) + 1), 'feature': v['feature'],
                   'exact': v['exact_share'].map(lambda x: f'{x:.6f}'),
                   'within tol': v['within_tol_share'].map(lambda x: f'{x:.6f}'),
                   'mismatches': v['mismatches'].map(lambda x: f'{x:,}'),
                   'Pearson r': v['pearson'].map(lambda x: f'{x:.6f}'),
                   'max abs diff': v['max_abs_diff'].map(g)})
lines += ['## validation table', md(vt), '']
exs = []
for f, gdf in ex.groupby('feature', sort=False):
    exs.append({'feature': f, 'examples (address: built / Elliptic++)': '; '.join(
        f'`{r.address}`: {g(r.built)} / {g(r.elliptic)}' for r in gdf.itertuples())})
lines += ['## validation examples', md(pd.DataFrame(exs)), '']

# ---- summary table (transposed for readability)
s = pd.read_csv(os.path.join(REPORTS, 'task_04_summary.csv'), encoding='utf-8-sig').set_index('model')
rows = []
for col in s.columns:
    if '(task 3 whole-history)' not in col:
        continue
    base = col.replace(' (task 3 whole-history)', '')
    group, metric = base.rsplit(' ', 1)
    r = {'group': group, 'metric': metric}
    for m in s.index:
        r[f'{m}: task 3 / task 4'] = f'{s.at[m, col]} / **{s.at[m, base + " (task 4 causal)"]}**'
    rows.append(r)
lines += ['## summary (transposed)', md(pd.DataFrame(rows)), '']

# ---- other metrics and the new-address group
lg = pd.read_csv(os.path.join(OUT, 'summary_long_task04.csv'))
rows = []
for group in ['test_all', 'test_new', 'steps_35_42', 'steps_43_49']:
    for model in ['SGNN', 'RF', 'XGBoost', 'cost-sensitive XGBoost']:
        r = {'group': group, 'model': model}
        for k in ['F1', 'AUPRC', 'accuracy', 'AUC_hard']:
            vals = []
            for feats in ['whole-history (task 3)', 'causal (task 4)']:
                x = lg[(lg.group == group) & (lg.model == model) & (lg.features == feats) & (lg.metric == k)].iloc[0]
                vals.append(f'{x["mean"]:.4f}' if np.isnan(x['std']) else f'{x["mean"]:.4f}±{x["std"]:.4f}')
            r[f'{k} (t3 / t4)'] = ' / '.join(vals)
        x = lg[(lg.group == group) & (lg.model == model)].iloc[0]
        r['rows (illicit)'] = f'{int(x["rows"]):,} ({int(x["illicit"]):,})'
        rows.append(r)
lines += ['## all groups, more metrics', md(pd.DataFrame(rows)), '']

# ---- per step
ps = pd.read_csv(os.path.join(OUT, 'per_step_task04.csv'))
pt = pd.DataFrame({'step': ps['time_step'], 'test rows (illicit)': [f'{a:,} ({b:,})' for a, b in zip(ps.test_rows, ps.test_illicit)],
                   'SGNN F1 t3 / t4': [f'{a:.3f} / {b:.3f}' for a, b in zip(ps.SGNN_F1_whole, ps.SGNN_F1_causal)],
                   'RF F1 t3 / t4': [f'{a:.3f} / {b:.3f}' for a, b in zip(ps.RF_F1_whole_mean, ps.RF_F1_causal_mean)],
                   'XGB F1 t3 / t4': [f'{a:.3f} / {b:.3f}' for a, b in zip(ps.XGB_F1_whole_mean, ps['XGB_F1_causal_mean'])],
                   'CS-XGB F1 t3 / t4': [f'{a:.3f} / {b:.3f}' for a, b in zip(ps['CS-XGB_F1_whole_mean'], ps['CS-XGB_F1_causal_mean'])]})
lines += ['## per step', md(pt), '']

# ---- causal construction per step
c = pd.read_csv(r'D:\BitcoinAML_SGNN\data\causal_features\causal_build_per_step.csv')
lines += ['## causal per step', md(c), '']
with open(os.path.join(OUT, 'md_tables.md'), 'w', encoding='utf-8') as f:
    f.write('\n'.join(lines))
print('\n'.join(lines))

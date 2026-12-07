# -*- coding: utf-8 -*-
# Task 3: markdown versions of the summary table and of the full metric table, for the report.
import pandas as pd

OUT = r'D:\BitcoinAML_SGNN\tools\task03\out'
s = pd.read_csv(r'D:\BitcoinAML_SGNN\reports\task_03_summary.csv', encoding='utf-8-sig')
models = s['model'].tolist()
lines = ['| column | metric | ' + ' | '.join(models) + ' |', '|---|---|' + '---|' * len(models)]
for c in s.columns[1:]:
    group, metric = c.rsplit(' ', 1)
    lines.append(f'| {group} | {metric} | ' + ' | '.join(str(v) for v in s[c]) + ' |')
print('\n'.join(lines))
print()
long = pd.read_csv(OUT + r'\summary_long.csv')
order = {'SGNN': 0, 'RF': 1, 'XGBoost': 2, 'cost-sensitive XGBoost': 3}
gorder = {('P1', 'test_all'): 0, ('P2', 'test_all'): 1, ('P2', 'test_new'): 2, ('P2', 'steps_35_42'): 3, ('P2', 'steps_43_49'): 4}
rows = []
for (model, protocol, group), g in long.groupby(['model', 'protocol', 'group']):
    r = {'o': (gorder[(protocol, group)], order[model]), 'group': f'{protocol} {group}', 'model': model,
         'rows (illicit)': f'{int(g.rows.iloc[0])} ({int(g.illicit.iloc[0])})'}
    for _, x in g.iterrows():
        r[x.metric] = f'{x["mean"]:.4f}' if pd.isna(x['std']) else f'{x["mean"]:.4f} ± {x["std"]:.4f}'
    rows.append(r)
t = pd.DataFrame(rows).sort_values('o').drop(columns='o')
cols = ['group', 'model', 'rows (illicit)', 'precision', 'recall', 'F1', 'accuracy', 'AUPRC', 'AUC_hard']
print('| ' + ' | '.join(cols) + ' |')
print('|' + '---|' * len(cols))
for _, r in t.iterrows():
    print('| ' + ' | '.join(str(r[c]) for c in cols) + ' |')

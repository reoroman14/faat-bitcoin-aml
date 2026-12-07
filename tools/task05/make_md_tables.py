# -*- coding: utf-8 -*-
# Task 5: render the report tables as markdown from the analysis csv files. Output: tools\task05\out\md_tables.md
import json
import os

import pandas as pd

OUT = r'D:\BitcoinAML_SGNN\tools\task05\out'
lines = []


def md(df, flt=None):
    df = df.copy()
    for c in df.columns:
        if flt and c in flt:
            df[c] = df[c].map(lambda x: flt[c](x) if pd.notna(x) else 'nan')
    s = ['| ' + ' | '.join(map(str, df.columns)) + ' |', '|' + '---|' * len(df.columns)]
    for _, r in df.iterrows():
        s.append('| ' + ' | '.join(str(r[c]) for c in df.columns) + ' |')
    return '\n'.join(s)


pct = lambda x: f'{100 * x:.1f}%'
f4 = lambda x: f'{x:.4f}'
f6 = lambda x: f'{x:.6f}'

m = pd.read_csv(os.path.join(OUT, 'summary_main.csv'))
cols = {'model': 'model', 'K': 'K', 'B_BTC': 'B (BTC)', 'attacked_rows': 'attacked rows',
        'attack_success_rate': 'attack success', 'recall_before': 'recall before', 'recall_after': 'recall after',
        'mean_extra_fee_BTC': 'mean fee (BTC)', 'median_extra_fee_BTC': 'median fee (BTC)',
        'mean_new_txs': 'mean new txs', 'mean_new_addresses': 'mean new addr',
        'unconstrained_succ_5feat': 'unc. 5f', 'unconstrained_succ_10feat': 'unc. 10f', 'unconstrained_succ_20feat': 'unc. 20f'}


def summ(path, title):
    d = pd.read_csv(path).rename(columns=cols)[list(cols.values())]
    flt = {'B (BTC)': lambda x: f'{x:.4f}', 'attack success': pct, 'recall before': f4, 'recall after': f4,
           'mean fee (BTC)': f6, 'median fee (BTC)': f6, 'mean new txs': lambda x: f'{x:.2f}',
           'mean new addr': lambda x: f'{x:.2f}', 'unc. 5f': pct, 'unc. 10f': pct, 'unc. 20f': pct}
    return [f'## {title}', md(d, flt), '']


lines += summ(os.path.join(OUT, 'summary_main.csv'), 'main summary (all P2 test steps 35-49)')
lines += summ(os.path.join(OUT, 'summary_steps_35_42.csv'), 'steps 35-42')
lines += summ(os.path.join(OUT, 'summary_steps_43_49.csv'), 'steps 43-49')

op = pd.read_csv(os.path.join(OUT, 'op_usage.csv'))
op.columns = ['model', 'K', 'n success'] + list(op.columns[3:])
lines += ['## operation usage in successful attacks (share)',
          md(op, {c: pct for c in ['A1', 'A2', 'A3', 'A4', 'A5', 'A6']}), '']

tr = pd.read_csv(os.path.join(OUT, 'transfer.csv')).rename(
    columns={'n_success_source': 'XGBoost successes', 'transfer_success': 'transfer success'})
lines += ['## transfer of successful XGBoost attacks', md(tr, {'transfer success': pct}), '']

sens = pd.read_csv(os.path.join(OUT, 'sensitivity.csv'))
piv = sens.pivot_table(index=['model', 'K'], columns='run', values='success').reset_index()
piv = piv.rename(columns={'main_all': 'main', 'sens_keep_changed_tx_features': 'keep changed-tx features',
                          'sens_strict_no_reserve': 'strict, no fee reserve'})
lines += ['## sensitivity: attack success rate by variant',
          md(piv, {c: pct for c in ['main', 'keep changed-tx features', 'strict, no fee reserve']}), '']

don = pd.read_csv(os.path.join(OUT, 'donor_stats.csv'))
lines += ['## donor imputation statistics', md(don, {'exact_shape_share': pct}), '']

fc = pd.read_csv(os.path.join(OUT, 'feature_changes.csv'))
wallet = set(json.load(open(os.path.join(OUT, 'wallet_names.json')))) if os.path.exists(os.path.join(OUT, 'wallet_names.json')) else None
fcw = fc[fc.feature.isin(wallet)].head(15) if wallet else fc.head(15)
lines += ['## wallet (address) features changed most in successful attacks',
          md(fcw.rename(columns={'changed_share': 'changed in share of successes'}), {'changed in share of successes': pct}), '']

with open(os.path.join(OUT, 'md_tables.md'), 'w', encoding='utf-8') as f:
    f.write('\n'.join(lines))
print('wrote md_tables.md')

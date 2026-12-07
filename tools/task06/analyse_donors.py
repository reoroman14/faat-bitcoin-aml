# -*- coding: utf-8 -*-
# Task 6, steps 1-2: compare the three donor rules for the tree attacks and give the D1 donor-label statistics.
# D0 = task-5 main run (data\attacks\main_all, identical to a D0 re-run - checked on a 50-row pilot, 0 differences);
# D1 = data\attacks_task06\trees_D1; D2 = data\attacks_task06\trees_D2.
# For each model x budget, overall and for steps 35-42 and 43-49: attack success, recall before/after, mean/median
# extra fee, mean new txs/addresses, and operation usage. Plus: how often the D1 donor is labelled illicit/licit/
# unknown (the D1 donor can be any transaction, including an illicit one; D0 excludes illicit by construction).
# Output: tools\task06\out\donors_*.csv (refuses to overwrite the main comparison file). Printed summary.
import json
import os
import sys

os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')

import numpy as np
import pandas as pd

OUT = r'D:\BitcoinAML_SGNN\tools\task06\out'
os.makedirs(OUT, exist_ok=True)
MAIN = r'D:\BitcoinAML_SGNN\data\attacks\main_all\attacks.csv'
T06 = r'D:\BitcoinAML_SGNN\data\attacks_task06'
SCORES = r'D:\BitcoinAML_SGNN\data\attacks\models\p2_scores.csv'
MODELS = ['RF', 'XGB', 'CS-XGB']
LABEL = {'RF': 'RF', 'XGB': 'XGBoost', 'CS-XGB': 'cost-sensitive XGBoost'}
BUDGETS = [2, 5, 10]
OPS = ['A1', 'A2', 'A3', 'A4', 'A5', 'A6']

if os.path.exists(os.path.join(OUT, 'donors_comparison.csv')):
    sys.exit(f'refusing to run: {os.path.join(OUT, "donors_comparison.csv")} exists')

p2 = pd.read_csv(SCORES)
ptest = p2[p2.split == 'test']
ill = ptest[ptest.y == 1]
N_ILL = {'all': len(ill), '35_42': int((ill.step <= 42).sum()), '43_49': int((ill.step >= 43).sum())}
flagged = {m: {'all': int((ill[f'flag_{m}'] == 1).sum()),
               '35_42': int(((ill[f'flag_{m}'] == 1) & (ill.step <= 42)).sum()),
               '43_49': int(((ill[f'flag_{m}'] == 1) & (ill.step >= 43)).sum())} for m in MODELS}

runs = {'D0': MAIN, 'D1': os.path.join(T06, 'trees_D1', 'attacks.csv'),
        'D2': os.path.join(T06, 'trees_D2', 'attacks.csv')}
att = {}
for mode, path in runs.items():
    a = pd.read_csv(path)
    a['rng'] = np.where(a['step'] <= 42, '35_42', '43_49')
    att[mode] = a


def rows_for(rng):
    out = []
    for m in MODELS:
        for mode in ('D0', 'D1', 'D2'):
            a = att[mode]
            a = a[a.model == m] if rng == 'all' else a[(a.model == m) & (a.rng == rng)]
            for K in BUDGETS:
                s = a[a.K == K]
                n = len(s)
                ns = int(s.success.sum())
                fee = s.loc[s.success, 'extra_fee_sat'] / 1e8
                out.append({'model': LABEL[m], 'donor': mode, 'K': K, 'attacked_rows': n,
                            'attack_success': ns / n if n else np.nan,
                            'recall_before': flagged[m][rng] / N_ILL[rng],
                            'recall_after': (flagged[m][rng] - ns) / N_ILL[rng],
                            'mean_fee_BTC': fee.mean() if ns else 0.0, 'median_fee_BTC': fee.median() if ns else 0.0,
                            'mean_new_txs': s.loc[s.success, 'n_new_tx'].mean() if ns else 0.0,
                            'mean_new_addr': s.loc[s.success, 'new_addresses'].map(
                                lambda z: len(json.loads(z))).mean() if ns else 0.0})
    return pd.DataFrame(out)


comp = rows_for('all')
comp.to_csv(os.path.join(OUT, 'donors_comparison.csv'), index=False)
rows_for('35_42').to_csv(os.path.join(OUT, 'donors_comparison_35_42.csv'), index=False)
rows_for('43_49').to_csv(os.path.join(OUT, 'donors_comparison_43_49.csv'), index=False)

# operation usage per model x donor x K (share of successful attacks using each op)
op_rows = []
for m in MODELS:
    for mode in ('D0', 'D1', 'D2'):
        a = att[mode]
        for K in BUDGETS:
            s = a[(a.model == m) & (a.K == K) & a.success]
            rec = {'model': LABEL[m], 'donor': mode, 'K': K, 'n_success': len(s)}
            cnt = {op: 0 for op in OPS}
            for ops in s['ops']:
                for op in set(x['op'] for x in json.loads(ops)):
                    cnt[op] += 1
            for op in OPS:
                rec[op] = cnt[op] / len(s) if len(s) else 0.0
            op_rows.append(rec)
pd.DataFrame(op_rows).to_csv(os.path.join(OUT, 'donors_op_usage.csv'), index=False)

# D1 donor label statistics: label of the chosen donor (primary donor_txId) of each new/changed transaction
tf = np.load(r'D:\BitcoinAML_SGNN\data\attacks\cache\tx_features.npz', allow_pickle=False)
cls = pd.Series(tf['tx_class'], index=tf['txId'])   # 1 illicit, 2/0 licit, 3 unknown
lab_rows = []
for mode in ('D1', 'D2'):
    d = pd.read_csv(os.path.join(T06, f'trees_{mode}', 'donors.csv'))
    use = d[d.donor_txId >= 0].copy()
    use['lab'] = use['donor_txId'].map(cls).values
    n = len(use)
    counts = use['lab'].value_counts().to_dict()
    lab_rows.append({'donor': mode, 'n_donor_lookups': n,
                     'illicit_share': counts.get(1, 0) / n, 'licit_share': (counts.get(2, 0) + counts.get(0, 0)) / n,
                     'unknown_share': counts.get(3, 0) / n,
                     'n_illicit': counts.get(1, 0), 'n_licit': counts.get(2, 0) + counts.get(0, 0),
                     'n_unknown': counts.get(3, 0)})
lab = pd.DataFrame(lab_rows)
lab.to_csv(os.path.join(OUT, 'donors_label_stats.csv'), index=False)

pd.set_option('display.width', 200, 'display.max_columns', 40)
print('=== donor comparison (all test steps), attack success ===')
piv = comp.pivot_table(index=['model', 'K'], columns='donor', values='attack_success')
print(piv.to_string())
print('\n=== D1/D2 donor label statistics (primary donor of each new/changed tx) ===')
print(lab.to_string(index=False))
print('\ndone')

# -*- coding: utf-8 -*-
# Task 6, step 8: assemble reports\task_06_summary.csv and print the report tables.
# One row per target model x budget (RF, XGBoost, cost-sensitive XGBoost, SGNN) x (K=2,5,10). Columns:
#   attack_success_D0/D1/D2  - tree attack success under each donor rule (blank for SGNN);
#   direct_success_SGNN      - SGNN direct-attack success, D1 donors (blank for the trees);
#   transfer_from_RF/XGB/CS  - share of that tree model's successful D1 attacks that also evade SGNN (SGNN rows only);
#   recall_before/after      - for the trees the main-rule D1 recall on illicit P2 test rows; for SGNN the recall
#                              before and after the direct attack (recall_after over the whole test set is estimated
#                              from the sampled success rate, see note);
#   mean_extra_fee_BTC       - mean extra fee of the successful attacks of that model/budget under the main rule.
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
import numpy as np
import pandas as pd

T06 = r'D:\BitcoinAML_SGNN\data\attacks_task06'
OUT = r'D:\BitcoinAML_SGNN\tools\task06\out'
REPORTS = r'D:\BitcoinAML_SGNN\reports'
BUDGETS = [2, 5, 10]
TREE = {'RF': 'RF', 'XGBoost': 'XGB', 'cost-sensitive XGBoost': 'CS-XGB'}
SGNN_RECALL_BEFORE = None  # read from transfer.csv


def main():
    comp = pd.read_csv(os.path.join(OUT, 'donors_comparison.csv'))   # model(long),donor,K,...
    tr = pd.read_csv(os.path.join(T06, 'transfer', 'transfer.csv'))  # source_model,K,share_evade_sgnn,recall_*
    rb = float(tr['recall_before'].iloc[0])
    # direct SGNN results (sampled)
    direct = []
    for K in BUDGETS:
        a = pd.read_csv(os.path.join(T06, f'direct_K{K}', 'attacks.csv'))
        direct.append({'K': K, 'n': len(a), 'success': a.success.mean(),
                       'fee_BTC': (a.loc[a.success, 'extra_fee_sat'] / 1e8).mean() if a.success.any() else 0.0,
                       'flagged_rate': (a.flagged_initial.mean())})
    direct = pd.DataFrame(direct).set_index('K')

    rows = []
    # tree rows
    for long, short in TREE.items():
        for K in BUDGETS:
            c = {d: comp[(comp.model == long) & (comp.donor == d) & (comp.K == K)].iloc[0] for d in ('D0', 'D1', 'D2')}
            rows.append({'model': short, 'K': K,
                         'attack_success_D0': c['D0'].attack_success, 'attack_success_D1': c['D1'].attack_success,
                         'attack_success_D2': c['D2'].attack_success, 'direct_success_SGNN': np.nan,
                         'transfer_from_RF': np.nan, 'transfer_from_XGB': np.nan, 'transfer_from_CS-XGB': np.nan,
                         'recall_before': c['D1'].recall_before, 'recall_after': c['D1'].recall_after,
                         'mean_extra_fee_BTC': c['D1'].mean_fee_BTC})
    # SGNN rows
    for K in BUDGETS:
        tk = {m: tr[(tr.source_model == m) & (tr.K == K)].iloc[0] for m in ('RF', 'XGB', 'CS-XGB')}
        ds = direct.loc[K]
        rows.append({'model': 'SGNN', 'K': K,
                     'attack_success_D0': np.nan, 'attack_success_D1': np.nan, 'attack_success_D2': np.nan,
                     'direct_success_SGNN': ds.success,
                     'transfer_from_RF': tk['RF'].share_evade_sgnn, 'transfer_from_XGB': tk['XGB'].share_evade_sgnn,
                     'transfer_from_CS-XGB': tk['CS-XGB'].share_evade_sgnn,
                     'recall_before': rb, 'recall_after': rb * (1.0 - ds.success),
                     'mean_extra_fee_BTC': ds.fee_BTC})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(REPORTS, 'task_06_summary.csv'), index=False)
    pd.set_option('display.width', 240, 'display.max_columns', 40, 'display.float_format', lambda v: f'{v:.4f}')
    print(df.to_string(index=False))
    print('\nSGNN recall_before', rb)
    print('direct SGNN sampled rows/budget:', dict(direct['n']))
    print('wrote', os.path.join(REPORTS, 'task_06_summary.csv'))


if __name__ == '__main__':
    main()

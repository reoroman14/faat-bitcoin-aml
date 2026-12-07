# -*- coding: utf-8 -*-
# Task 7, step 8: reports\task_07_summary.csv - one row per model; columns: clean F1, clean AUPRC, clean false-positive
# rate (P2 test, all rows), recall after the direct attack at K = 2, 5, 10, attack success at K = 2, 5, 10, mean extra
# fee of the successful attacks at K = 10 (BTC), and a note on the attacked rows. Values come from
# data\rse\eval\clean_metrics.csv, direct_table.csv and ablation_table.csv (the ablation rows are K = 10 only, on the
# 1,000-row stratified sample of illicit test rows). Refuses to overwrite.
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from rse.common import ROOT, RSE_DATA, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = os.path.join(ROOT, 'reports', 'task_07_summary.csv')
EV = os.path.join(RSE_DATA, 'eval')


def main():
    refuse_if_exists(OUT)
    cl = pd.read_csv(os.path.join(EV, 'clean_metrics.csv'))
    cl = cl[cl.group == 'all'].set_index('model')
    dt = pd.read_csv(os.path.join(EV, 'direct_table.csv'))
    dt = dt[dt.group == 'all']
    ab = pd.read_csv(os.path.join(EV, 'ablation_table.csv'))
    ab = ab[ab.group == 'all']
    rows = [('RSE (main)', 'RSE (main)', 'RSE (main)', None,
             'direct attack on every RSE-flagged illicit test row'),
            ('RSE (main), XGBoost meta', 'RSE (main), XGBoost meta', None, None, 'clean only'),
            ('RSE clean (no augmentation)', 'RSE clean (no augmentation)', None,
             'RSE without augmentation (clean RSE)', 'K=10 only, 1,000-row stratified sample'),
            ('RSE without V1', 'RSE without V1', None, 'RSE without V1', 'K=10 only, 1,000-row stratified sample'),
            ('RSE without V2', 'RSE without V2', None, 'RSE without V2', 'K=10 only, 1,000-row stratified sample'),
            ('RSE without V3', 'RSE without V3', None, 'RSE without V3', 'K=10 only, 1,000-row stratified sample'),
            ('OR rule (SGNN | RF | CS-XGB)', 'OR rule (SGNN | RF | CS-XGB)', None, 'OR rule (SGNN | RF | CS-XGB)',
             'K=10 only, 1,000-row stratified sample'),
            ('SGNN (direct attack on corrected graph, task 7)', 'SGNN', 'SGNN (direct, corrected graph, task 7)', None,
             'task-6 1,499-row sample re-attacked on the corrected graph'),
            ('SGNN (task 6 direct attack)', 'SGNN', 'SGNN (task 6 direct, task-6 graph)', None,
             'task 6, 1,499-row sample'),
            ('RF', 'RF', 'RF (task 6, D1)', None, 'task 6 D1, all flagged rows'),
            ('XGBoost', 'XGBoost', 'XGBoost (task 6, D1)', None, 'task 6 D1, all flagged rows'),
            ('cost-sensitive XGBoost', 'cost-sensitive XGBoost', 'cost-sensitive XGBoost (task 6, D1)', None,
             'task 6 D1, all flagged rows')]
    out = []
    for label, clean_key, direct_key, abl_key, note in rows:
        rec = {'model': label}
        c = cl.loc[clean_key]
        rec.update({'clean_F1': c.F1, 'clean_AUPRC': c.AUPRC, 'clean_FPR_licit': c.FPR_licit,
                    'clean_precision': c.precision, 'clean_recall': c.recall})
        for K in (2, 5, 10):
            rec[f'recall_after_K{K}'] = np.nan
            rec[f'attack_success_K{K}'] = np.nan
        rec['mean_extra_fee_K10_BTC'] = np.nan
        src = None
        if direct_key is not None:
            src = dt[dt.model == direct_key]
        elif abl_key is not None:
            src = ab[ab.model == abl_key]
        if src is not None:
            for r in src.itertuples():
                rec[f'recall_after_K{r.K}'] = r.recall_after
                rec[f'attack_success_K{r.K}'] = r.attack_success
                if r.K == 10:
                    # the fee is a mean over successful attacks: empty (NaN) when no attack succeeded
                    rec['mean_extra_fee_K10_BTC'] = r.mean_fee_BTC if r.attack_success > 0 else np.nan
        rec['attack_note'] = note
        out.append(rec)
    pd.DataFrame(out).to_csv(OUT, index=False)
    print(pd.DataFrame(out).to_string(index=False))


if __name__ == '__main__':
    main()

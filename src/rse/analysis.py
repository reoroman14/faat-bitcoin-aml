# -*- coding: utf-8 -*-
# Task 7: metrics and attack tables (same definitions as tasks 5 and 6).
#  clean_metrics: illicit-class precision, recall, F1, AUPRC (average precision of the score) and the false-positive
#    rate on licit rows, at the model's own threshold.
#  attack_table: per budget and step group, the task-5 main-table columns. Fee, new transactions and new addresses
#    are averaged over SUCCESSFUL attacks (task 5 / task 6). recall before = flagged illicit rows / illicit rows of the
#    group; recall after = (flagged - evaded) / illicit rows. When only a sample of the flagged rows was attacked, the
#    evaded count is estimated per step as (success rate of the step's sampled rows) x (flagged rows of the step).
#  op_usage: share of successful attacks that use each operation A1-A6.
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

GROUPS = {'all': (35, 49), 'steps_35_42': (35, 42), 'steps_43_49': (43, 49)}


def clean_metrics(y, score, thr):
    y = np.asarray(y).astype(int)
    pred = np.asarray(score) >= thr
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {'rows': len(y), 'illicit': int(y.sum()), 'licit': int((y == 0).sum()), 'TP': tp, 'FP': fp,
            'precision': p, 'recall': r, 'F1': 2 * p * r / (p + r) if p + r else 0.0,
            'AUPRC': float(average_precision_score(y, score)), 'FPR_licit': fp / int((y == 0).sum())}


def attack_table(att, flagged_steps, ill_steps, model_label):
    # att: attacks.csv of one model (all budgets); flagged_steps / ill_steps: Series step -> number of flagged /
    # illicit test rows (all illicit P2 test rows of the step)
    out = []
    for K, a in att.groupby('K'):
        for g, (lo, hi) in GROUPS.items():
            s = a[(a.step >= lo) & (a.step <= hi)]
            fl = flagged_steps[(flagged_steps.index >= lo) & (flagged_steps.index <= hi)]
            il = ill_steps[(ill_steps.index >= lo) & (ill_steps.index <= hi)]
            rate = s.groupby('step').success.mean()
            evaded = float((rate.reindex(fl.index).fillna(0.0) * fl).sum())
            succ = s[s.success]
            fee = succ.extra_fee_sat / 1e8
            out.append({'model': model_label, 'K': int(K), 'B_BTC': float(a.B_sat.iloc[0]) / 1e8, 'group': g,
                        'attacked_rows': len(s), 'flagged_rows': int(fl.sum()),
                        'attack_success': float(s.success.mean()) if len(s) else np.nan,
                        'recall_before': fl.sum() / il.sum(), 'recall_after': (fl.sum() - evaded) / il.sum(),
                        'mean_fee_BTC': float(fee.mean()) if len(succ) else 0.0,
                        'median_fee_BTC': float(fee.median()) if len(succ) else 0.0,
                        'mean_new_txs': float(succ.n_new_tx.mean()) if len(succ) else 0.0,
                        'mean_new_addr': float(succ.new_addresses.map(lambda z: len(json.loads(z))).mean())
                        if len(succ) else 0.0,
                        'mean_queries': float(s.queries.mean()) if len(s) else np.nan})
    return pd.DataFrame(out)


def op_usage(att, model_label):
    out = []
    for K, a in att.groupby('K'):
        s = a[a.success]
        ops = s.ops.map(lambda z: {o['op'] for o in json.loads(z)})
        rec = {'model': model_label, 'K': int(K), 'n_success': len(s)}
        for o in ('A1', 'A2', 'A3', 'A4', 'A5', 'A6'):
            rec[o] = float(ops.map(lambda x: o in x).mean()) if len(s) else 0.0
        out.append(rec)
    return pd.DataFrame(out)

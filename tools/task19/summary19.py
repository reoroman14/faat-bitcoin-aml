# -*- coding: utf-8 -*-
# Task 19: reports\task_19_summary.csv, one row per part, split or rule, model and level, built from the saved result files of
# parts 1-3 (no new computation). Columns: clean F1 and test FPR (P2 rows: the main-results values of data\final\eval\bootstrap_ci.csv
# as copied into table_part1.csv; P3 rows: p1_clean.csv), recall before and after the strongest of S1 and S2 at K=10 with the 95%
# cluster interval (parts 1 and 2), false-alarm rate after the change with its 95% bootstrap interval over addresses (part 3).
# interval_of says which value the interval belongs to. Refuses to overwrite.
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task19')
from t19 import ROOT, V19, refuse_if_exists  # noqa: E402

import pandas as pd  # noqa: E402

out = os.path.join(ROOT, 'reports', 'task_19_summary.csv')
refuse_if_exists(out)
t1 = pd.read_csv(os.path.join(V19, 'table_part1.csv'))
c3 = pd.read_csv(os.path.join(V19, 'p1_clean.csv'))
a1 = pd.read_csv(os.path.join(V19, 'p1_attacks.csv'))
i1 = pd.read_csv(os.path.join(V19, 'p1_intervals.csv'))
a2 = pd.read_csv(os.path.join(V19, 'p2_attacks.csv'))
i2 = pd.read_csv(os.path.join(V19, 'p2_intervals.csv'))
far = pd.read_csv(os.path.join(V19, 'p3_far.csv'))
far = far[far.group == 'all']
MODELS, LEVELS = ('V2-FAAT', 'CS-XGBoost', 'XGBoost', 'RF'), ('0.5%', '1%', '2%')


def one(d, **q):
    for k, v in q.items():
        d = d[d[k] == v]
    assert len(d) == 1, (q, len(d))
    return d.iloc[0]


rows = []
for m in MODELS:
    for lv in LEVELS:
        c = one(c3, model=m, level=lv)
        a = one(a1, model=m, level=lv, attack='strongest')
        i = one(i1, model=m, level=lv)
        rows.append({'part': 1, 'split_or_rule': 'P3, D1', 'model': m + ('-P3' if m == 'V2-FAAT' else ' (P3)'), 'level': lv,
                     'clean_F1': c.F1, 'test_FPR': c.test_FPR, 'recall_before': a.recall_before, 'recall_after': i.recall_after_strongest,
                     'interval_low': i.ci_low, 'interval_high': i.ci_high, 'interval_of': 'recall after attack (cluster)',
                     'false_alarm_rate': None})
for D in ('D1', 'D3', 'D4', 'D5'):
    for m in MODELS:
        for lv in LEVELS:
            p = one(t1, model=m, level=lv)
            a = one(a2, model=m, level=lv, donor=D, attack='strongest')
            i = one(i2, model=m, level=lv, donor=D)
            rows.append({'part': 2, 'split_or_rule': f'P2, {D}', 'model': m, 'level': lv, 'clean_F1': p.P2_clean_F1, 'test_FPR': p.P2_test_FPR,
                         'recall_before': a.recall_before, 'recall_after': i.recall_after_strongest, 'interval_low': i.ci_low,
                         'interval_high': i.ci_high, 'interval_of': 'recall after attack (cluster)', 'false_alarm_rate': None})
for m in MODELS:
    for lv in LEVELS:
        p = one(t1, model=m, level=lv)
        f = one(far, model=m, level=lv)
        rows.append({'part': 3, 'split_or_rule': 'P2 licit, random 1-3 operations, D1', 'model': m, 'level': lv, 'clean_F1': p.P2_clean_F1,
                     'test_FPR': p.P2_test_FPR, 'recall_before': None, 'recall_after': None, 'interval_low': f.ci_low,
                     'interval_high': f.ci_high, 'interval_of': 'false-alarm rate (bootstrap over addresses)',
                     'false_alarm_rate': f.false_alarm_rate})
d = pd.DataFrame(rows)
d.to_csv(out, index=False)
print(d.round(4).to_string())

# -*- coding: utf-8 -*-
# Task 20: reports\task_20_summary.csv, one row per part, split, model, seed and validation FPR level, from the saved outputs in data\v20\.
# Columns: clean F1 (and interval), test FPR, recall before, recall after the strongest of S1 and S2 with D1 donors (and cluster interval),
# false-alarm rate on the changed licit addresses (task-19 changes on P2, new changes on P3, both with the task-5 values; and interval).
# Part B also gives the held-out changes in rows with part 'B (held-out changes)'. Values that were not computed are left empty.
# Usage: python summary20.py   (refuses to overwrite)
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task20')
from t20 import ROOT, V20, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = os.path.join(ROOT, 'reports', 'task_20_summary.csv')


def main():
    refuse_if_exists(OUT)
    rows = []
    for split, part in (('P2', 'B'), ('P3', 'D')):
        cl = pd.read_csv(os.path.join(V20, 'clean_P2_rev1.csv' if split == 'P2' else 'clean_P3.csv'))
        iv = pd.read_csv(os.path.join(V20, f'robust_{split}_intervals.csv'))
        iv = iv[iv.donor == 'D1']
        for ch, ptag in (('t19', part), ('heldout', f'{part} (held-out changes)')):
            fa = pd.read_csv(os.path.join(V20, f'far_{split}_{ch}.csv'))
            fa = fa[(fa.group == 'all') & (fa.draws_of == 'all addresses')]
            for _, c in cl.iterrows():
                r = {'part': ptag, 'split': split, 'model': c.model, 'seed': '' if c.seed != c.seed else int(c.seed), 'level': c.level,
                     'clean_F1': c.F1, 'clean_F1_low': c.F1_low, 'clean_F1_high': c.F1_high, 'test_FPR': c.test_FPR}
                q = iv[(iv.model_key == c.model_key) & (iv.level == c.level)]
                if len(q):
                    q = q.iloc[0]
                    r.update(recall_before=q.recall_before, recall_after=q.recall_after_strongest, recall_after_low=q.ci_low,
                             recall_after_high=q.ci_high)
                f = fa[(fa.model_key == c.model_key) & (fa.level == c.level)].iloc[0]
                r.update(false_alarm_rate=f.false_alarm_rate, false_alarm_low=f.ci_low, false_alarm_high=f.ci_high)
                rows.append(r)
    d = pd.DataFrame(rows)
    cols = ['part', 'split', 'model', 'seed', 'level', 'clean_F1', 'clean_F1_low', 'clean_F1_high', 'test_FPR', 'recall_before', 'recall_after',
            'recall_after_low', 'recall_after_high', 'false_alarm_rate', 'false_alarm_low', 'false_alarm_high']
    d = d.reindex(columns=cols)
    d.to_csv(OUT, index=False)
    print(d.round(4).to_string())
    print(OUT, len(d), 'rows', int(np.isnan(d.recall_after.astype(float)).sum()), 'rows without an attack run (seeds 2 and 3)')


if __name__ == '__main__':
    main()

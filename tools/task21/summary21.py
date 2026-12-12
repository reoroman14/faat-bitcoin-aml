# -*- coding: utf-8 -*-
# Task 21: reports\task_21_summary.csv. One row per part, split, model, ratio, seed and level; columns: clean F1, test FPR, recall before,
# recall after (D1, strongest of S1 and S2; part E: all attacks combined), its interval, false-alarm rate (task-19 changes, test; part B:
# validation changes), its interval, validation false-alarm rate. Empty cell = not computed for that row (see the report).
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task21')
from far21 import selected  # noqa: E402
from t21 import RATIO_VALUE, ROOT, SEEDS, TABLE_NAME, V21, key_of, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COLS = ['part', 'split', 'model', 'ratio', 'seed', 'level', 'clean_F1', 'test_FPR', 'recall_before', 'recall_after', 'recall_after_low',
        'recall_after_high', 'false_alarm_rate', 'false_alarm_low', 'false_alarm_high', 'val_false_alarm_rate']


def get(d, **kw):
    q = d
    for k, v in kw.items():
        q = q[q[k] == v]
    return q.iloc[0] if len(q) == 1 else None


def main():
    out = os.path.join(ROOT, 'reports', 'task_21_summary.csv')
    refuse_if_exists(out)
    sel = selected()
    fv = pd.read_csv(os.path.join(V21, 'far_val.csv'))
    rows = []
    P2 = [('csxgb', 'CS-XGBoost', np.nan, np.nan), ('v2r2', 'V2-FAAT', np.nan, np.nan)]
    P2 += [(key_of(v, 2, s), TABLE_NAME[v], RATIO_VALUE[v], s) for v in ('solo', 'r010', 'r025', 'r050', 'bal') for s in SEEDS]
    P2 += [(f'{v}_mean', TABLE_NAME[v], RATIO_VALUE[v], 'mean 1-3') for v in ('solo', 'r010', 'r025', 'r050', 'bal')]
    cl = pd.read_csv(os.path.join(V21, 'clean_P2.csv'))
    cs = pd.read_csv(os.path.join(V21, 'clean_P2_seeds.csv'))
    ft = pd.read_csv(os.path.join(V21, 'far_P2_t19.csv'))
    iv = pd.read_csv(os.path.join(V21, 'robust_P2_intervals.csv'))
    for k, m, r, s in P2:
        for lv in ('0.5%', '1%', '2%'):
            v = get(fv, model_key=k, level=lv, group='all', draws_of='all addresses')
            rows.append({'part': 'B', 'split': 'P2 validation', 'model': m, 'ratio': r, 'seed': s, 'level': lv,
                         'false_alarm_rate': v.false_alarm_rate, 'false_alarm_low': v.ci_low, 'false_alarm_high': v.ci_high,
                         'val_false_alarm_rate': v.false_alarm_rate})
            c = get(cl, model_key=k, level=lv)
            if c is None and str(s).startswith('mean'):
                c0 = get(cs, model=m, level=lv)
                c = pd.Series({'F1': c0.F1_mean, 'test_FPR': c0.test_FPR_mean})
            f = get(ft, model_key=k, level=lv, group='all', draws_of='all addresses')
            q = get(iv, model_key=k, donor='D1', level=lv)
            rows.append({'part': 'C', 'split': 'P2', 'model': m, 'ratio': r, 'seed': s, 'level': lv, 'clean_F1': c.F1, 'test_FPR': c.test_FPR,
                         'recall_before': q.recall_before if q is not None else np.nan, 'recall_after': q.recall_after_strongest if q is not None else np.nan,
                         'recall_after_low': q.ci_low if q is not None else np.nan, 'recall_after_high': q.ci_high if q is not None else np.nan,
                         'false_alarm_rate': f.false_alarm_rate, 'false_alarm_low': f.ci_low, 'false_alarm_high': f.ci_high,
                         'val_false_alarm_rate': v.false_alarm_rate})
    if os.path.exists(os.path.join(V21, 'robust_P3_intervals.csv')):
        cl3 = pd.read_csv(os.path.join(V21, 'clean_P3.csv'))
        f3 = pd.read_csv(os.path.join(V21, 'far_P3_t19.csv'))
        iv3 = pd.read_csv(os.path.join(V21, 'robust_P3_intervals.csv'))
        for k in cl3.model_key.unique():
            for lv in ('0.5%', '1%', '2%'):
                c, f, q = get(cl3, model_key=k, level=lv), get(f3, model_key=k, level=lv, group='all', draws_of='all addresses'), \
                    get(iv3, model_key=k, donor='D1', level=lv)
                rows.append({'part': 'D', 'split': 'P3', 'model': c.model, 'ratio': c.ratio, 'seed': 1, 'level': lv, 'clean_F1': c.F1,
                             'test_FPR': c.test_FPR, 'recall_before': q.recall_before, 'recall_after': q.recall_after_strongest,
                             'recall_after_low': q.ci_low, 'recall_after_high': q.ci_high, 'false_alarm_rate': f.false_alarm_rate,
                             'false_alarm_low': f.ci_low, 'false_alarm_high': f.ci_high})
    if os.path.exists(os.path.join(V21, 'e_intervals.csv')):
        e = pd.read_csv(os.path.join(V21, 'e_intervals.csv'))
        for lv in ('0.5%', '1%', '2%'):
            b, a = get(e, level=lv, quantity='recall before attack'), get(e, level=lv, quantity='all attacks combined')
            rows.append({'part': 'E', 'split': 'P2 subset of 100', 'model': TABLE_NAME[sel], 'ratio': RATIO_VALUE[sel], 'seed': 1, 'level': lv,
                         'recall_before': b.estimate, 'recall_after': a.estimate, 'recall_after_low': a.ci_low, 'recall_after_high': a.ci_high})
    d = pd.DataFrame(rows, columns=COLS)
    d.to_csv(out, index=False)
    print(f'{len(d)} rows -> {out}')


if __name__ == '__main__':
    main()

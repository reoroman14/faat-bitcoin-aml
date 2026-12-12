# -*- coding: utf-8 -*-
# Task 21, part C6: deployment what-if table (no new run). For a share p of licit addresses that change their pattern in the way of the
# task-19 changes (p is NOT measured; the table is a what-if):
#   FPR(p) = (1 - p) x test FPR on unchanged licit test rows + p x false-alarm rate on the changed licit test addresses (task-19 changes)
# at validation FPR 1%, p = 0, 1%, 5%, 10%, 25%. Interval for FPR(p): the same linear combination of the two interval ends (the two
# sources are resampled independently, so this is only a rough band). Models (seed 1): CS-XGBoost, V2-FAAT, V2-FAAT-solo, the selected ratio
# r*, V2-FAAT-bal. Inputs: data\v21\clean_P2.csv, far_P2_t19.csv. Output: data\v21\whatif.csv. Refuses to overwrite.
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task21')
from far21 import selected  # noqa: E402
from t21 import TABLE_NAME, V21, key_of, refuse_if_exists  # noqa: E402

import pandas as pd  # noqa: E402

PS = (0.0, 0.01, 0.05, 0.10, 0.25)


def main():
    out = os.path.join(V21, 'whatif.csv')
    refuse_if_exists(out)
    cl = pd.read_csv(os.path.join(V21, 'clean_P2.csv'))
    fa = pd.read_csv(os.path.join(V21, 'far_P2_t19.csv'))
    v = selected()
    keys = [('csxgb', 'CS-XGBoost'), ('v2r2', 'V2-FAAT'), (key_of('solo', 2, 1), TABLE_NAME['solo'])]
    if v not in ('solo', 'bal'):
        keys.append((key_of(v, 2, 1), TABLE_NAME[v] + ' (selected)'))
    keys.append((key_of('bal', 2, 1), TABLE_NAME['bal'] + (' (selected)' if v == 'bal' else '')))
    rec = []
    for k, n in keys:
        c = cl[(cl.model_key == k) & (cl.level == '1%')].iloc[0]
        f = fa[(fa.model_key == k) & (fa.level == '1%') & (fa.group == 'all') & (fa.draws_of == 'all addresses')].iloc[0]
        for p in PS:
            rec.append({'model': n, 'model_key': k, 'level': '1%', 'p_changed': p, 'test_FPR_unchanged': c.test_FPR,
                        'false_alarm_rate_changed': f.false_alarm_rate, 'FPR_p': (1 - p) * c.test_FPR + p * f.false_alarm_rate,
                        'FPR_p_low': (1 - p) * c.test_FPR_low + p * f.ci_low, 'FPR_p_high': (1 - p) * c.test_FPR_high + p * f.ci_high,
                        'note': 'what-if: p is not measured'})
    d = pd.DataFrame(rec)
    d.to_csv(out, index=False)
    print(d.pivot_table(index='model', columns='p_changed', values='FPR_p', sort=False).mul(100).round(2).to_string())


if __name__ == '__main__':
    main()

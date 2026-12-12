# -*- coding: utf-8 -*-
# Task 19, part 3, extra diagnostic (not asked for by the task; reported as such): which block of features of the changed
# licit row raises the scores. For each draw in data\v19\p3_draws, three rows are scored by the four P2 models:
#   changed      the changed row as saved (X)
#   address only the unchanged row (X0) with only the 55 address features taken from X
#   tx only      the unchanged row (X0) with only the 182 transaction-mean features taken from X
# False-alarm rate = share of draws scored at or above the model's validation-FPR threshold (0.5%, 1%, 2%).
# No interval: this is a descriptive split, not a main result.
# Output: data\v19\p3_ablation.csv
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task19')
from t19 import LV, LVTXT, REG, V19, load_model, refuse_if_exists, thresholds  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

out = os.path.join(V19, 'p3_ablation.csv')
refuse_if_exists(out)
z = np.load(os.path.join(V19, 'p3_draws', 'rows.npz'))
X, X0 = z['X'], z['X0']
A = X0.copy()
A[:, :55] = X[:, :55]
T = X0.copy()
T[:, 55:] = X[:, 55:]
rec = []
for k in ('v2r2', 'csxgb', 'xgb', 'rf'):
    m = load_model(k, 4)
    th = thresholds(k)
    for name, M in (('unchanged', X0), ('changed', X), ('address features only changed', A), ('transaction features only changed', T)):
        s = m.score(M)
        for lv in LV:
            rec.append({'model': REG[k][0], 'rows': name, 'level': LVTXT[lv], 'draws': len(M), 'false_alarm_rate': float((s >= th[lv]).mean())})
d = pd.DataFrame(rec)
d.to_csv(out, index=False)
print(d.pivot_table(index=['level', 'rows'], columns='model', values='false_alarm_rate').round(4).to_string())

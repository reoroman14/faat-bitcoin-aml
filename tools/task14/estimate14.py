# -*- coding: utf-8 -*-
# Task 14: run-time estimate of every full run from the 5-row pilot. Usage: python estimate14.py <workers>
# estimate = mean seconds per row (per worker process) x 100 rows / workers + the longest pilot row (uneven end) + 30 s of start-up
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task14')
from t14 import ATTACKS  # noqa: E402

import pandas as pd  # noqa: E402

w, tot = int(sys.argv[1]), 0
for run in ('p1_v2r2', 'p2_v2r2', 'p3_v2r2', 'p3_csxgb'):
    s = pd.read_csv(os.path.join(ATTACKS, 'pilot_' + run, 'attacks.csv')).seconds
    e = s.mean() * 100 / w + s.max() + 30
    tot += e
    print(f'{run}: pilot {len(s)} rows, {s.mean():.0f} s per row (max {s.max():.0f}); 100 rows, {w} workers -> {e / 60:.0f} min')
print(f'ESTIMATE everything: {tot / 3600:.2f} h (limit 8 h)')

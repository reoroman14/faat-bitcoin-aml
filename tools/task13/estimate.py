# -*- coding: utf-8 -*-
# Task 13: run-time estimate of every full run from the 10-row pilot. Usage: python estimate.py <workers>
# estimate = mean seconds per attacked row (per worker process) x rows / workers + 30 s of start-up per run
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task13')
from t13 import ATTACKS, TARGETS, V14  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

w = int(sys.argv[1])
n = lambda f: len(pd.read_csv(os.path.join(TARGETS, f)))  # noqa: E731
tot = {}
for part, run, f in [('1', 'v2r2_S1', 'full_v2r2.csv'), ('1', 'v2r2_S2', 'full_v2r2.csv'), ('1', 'csxgb_S1', 'full_csxgb.csv'),
                     ('1', 'csxgb_S2', 'full_csxgb.csv'), ('2a', 'wide_v2r2', 'samp_v2r2.csv'),
                     ('2a', 'wide_csxgb', 'samp_csxgb.csv'), ('2b', 's4', 'samp_s4.csv')]:
    if run == 's4':
        s = np.load(os.path.join(V14, 'work', 'pilot_s4_scores.npz'))['seconds']
    else:
        s = pd.read_csv(os.path.join(ATTACKS, f'pilot_{run}', 'attacks.csv')).seconds.values
    e = s.mean() * n(f) / w + 30
    tot[part] = tot.get(part, 0) + e
    print(f'part {part} {run}: pilot {len(s)} rows, {s.mean():.2f} s per row (max {s.max():.1f}); {n(f)} rows, {w} workers -> '
          f'{e / 60:.1f} min')
for p, e in tot.items():
    print(f'ESTIMATE part {p}: {e / 60:.0f} min')
print(f'ESTIMATE everything: {sum(tot.values()) / 3600:.2f} h')

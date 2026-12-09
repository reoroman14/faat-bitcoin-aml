# -*- coding: utf-8 -*-
# Task 15: the check_v2r2_* runs against the saved attacks on V2_r2 alone (tasks 8, 13, 14): lowest score, queries, operations, fee.
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task15')
from t15 import ATTACKS16, ROBUST, V14, V15  # noqa: E402

import pandas as pd  # noqa: E402

OLD = {'S1': (ROBUST, 'attacks', 'v2r2_S1_K10'), 'S2': (ROBUST, 'attacks', 'v2r2_S2_K10'), 'S3': (ROBUST, 'attacks', 'v2r2_S3_K10'),
       'wide': (V14, 'attacks', 'wide_v2r2'), 'S4': (V14, 'attacks', 's4_v2r2_K10'), 'p1': (V15, 'attacks', 'p1_v2r2'),
       'p2': (V15, 'attacks', 'p2_v2r2'), 'p3': (V15, 'attacks', 'p3_v2r2')}
bad = 0
for k, p in OLD.items():
    a = pd.read_csv(os.path.join(ATTACKS16, f'check_v2r2_{k}', 'attacks.csv'))
    b = pd.read_csv(os.path.join(*p, 'attacks.csv'))
    on = ['step', 'address'] + (['level'] if k == 'S4' else [])
    m = a.merge(b, on=on, suffixes=('', '_old'))
    assert len(m) == len(a)
    x = {c: int((m[c] != m[c + '_old']).sum()) for c in ('score_min', 'queries', 'ops', 'extra_fee_sat')}
    bad += sum(x.values())
    print(f'{k}: {len(m)} attacks, differing: {x}; largest score difference {(m.score_min - m.score_min_old).abs().max():.1e}')
print('PASS' if bad == 0 else 'DIFFERENCES FOUND')

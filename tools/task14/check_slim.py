# -*- coding: utf-8 -*-
# Task 14: the runner with slim.pkl reproduces the saved task-13 wide-beam attacks (width 32, patience 8, 40 depths) exactly.
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task14')
from t14 import ATTACKS, V14  # noqa: E402

import pandas as pd  # noqa: E402

a = pd.read_csv(os.path.join(ATTACKS, 'check_wide_v2r2', 'attacks.csv')).set_index(['step', 'address'])
b = pd.read_csv(os.path.join(V14, 'attacks', 'wide_v2r2', 'attacks.csv')).set_index(['step', 'address']).loc[a.index]
cols = ('score_min', 'queries', 'extra_fee_sat', 'n_new_tx', 'iterations', 'stop', 'ops', 'new_addresses')
bad = {c: int((a[c] != b[c]).sum()) for c in cols}
print('SLIM CHECK:', len(a), 'rows; differing values', bad, 'PASS' if not any(bad.values()) else 'FAIL')

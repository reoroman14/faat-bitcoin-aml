# -*- coding: utf-8 -*-
# Task 5: cache the 182 transaction features after SGNN's csv round trip (attack.local_rebuild.csv_round_trip, shown
# in tools\task05\test_local_rebuild.py to equal the DataFrame round trip), so that every worker loads them in seconds.
# Output: data\attacks\cache\tx_features_X_roundtrip.npy (refuses to run if it exists).
import os
import sys

import numpy as np

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from attack.data import CACHE  # noqa: E402
from attack.local_rebuild import csv_round_trip  # noqa: E402

OUT = os.path.join(CACHE, 'tx_features_X_roundtrip.npy')
if os.path.exists(OUT):
    sys.exit(f'refusing to run: {OUT} exists')
X = np.load(os.path.join(CACHE, 'tx_features.npz'))['X']
R = csv_round_trip(X)
np.save(OUT, R)
print(f'saved {OUT}: {R.shape}, values changed by the round trip {np.mean((R != X) & ~np.isnan(X)):.6f}')

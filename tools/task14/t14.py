# -*- coding: utf-8 -*-
# Task 14 shared paths and settings (constants, thresholds and the memory watch of task 13 are imported, read only). CPU only.
import os
import sys

for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
sys.dont_write_bytecode = True
sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task14')
sys.path.insert(1, r'D:\BitcoinAML_SGNN\tools\task13')
sys.path.insert(2, r'D:\BitcoinAML_SGNN\tools\task09')
from t13 import (B_SAT, FINAL, K, LV, LVTXT, MIN_GB, MODELS, MemWatch, REVIEW, ROBUST, ROOT, all_thresholds, free_ram,  # noqa: E402,F401
                 refuse_if_exists)

V14 = os.path.join(ROOT, 'data', 'v14')
V15 = os.path.join(ROOT, 'data', 'v15')
ATTACKS = os.path.join(V15, 'attacks')
WORK = os.path.join(V15, 'work')
SUBSET = os.path.join(V15, 'subset.csv')
RSE = os.path.join(ROOT, 'data', 'rse')
TARGET = 'V2_r2 alone'


def thresholds(label):
    # level -> threshold (own + the three validation-FPR levels) of the model
    th = all_thresholds()
    q = th[th.spec == MODELS[label][1]]
    assert len(q) == 4, label
    return {r.level: float(r.threshold) for r in q.itertuples()}


def feature_names():
    # 55 address features + 182 transaction features (mean over the address's transactions of the step)
    import numpy as np
    from features.address_features import FEATURE_NAMES
    z = np.load(os.path.join(ROOT, 'data', 'attacks', 'cache', 'tx_features.npz'), allow_pickle=False)
    cols = [str(c) for c in z['columns']]
    assert len(cols) == 182
    return list(FEATURE_NAMES) + ['txmean_' + c for c in cols]

# -*- coding: utf-8 -*-
# Task 21: shared evaluation helpers. tools\task20\ev20.py and tools\task19\ev19.py are imported unchanged (Recall, strongest, load_run,
# address_weights, flagged_targets); the score cache of ev19 is set to data\v21\scores in memory (ev20 had set it to data\v20\scores), so
# nothing is written to data\v19 or data\v20. The cached task-20 scores (data\v20\scores) are only read, for the reuse check.
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task21')
import t21  # noqa: E402
from t21 import LV, LVTXT, REG, SEEDS, TARGETS21, V20, V21, key_of, refuse_if_exists, thresholds  # noqa: E402,F401
import ev19  # noqa: E402
import ev20  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ev19.SCORES = os.path.join(V21, 'scores')
base, model_scores, strongest, Recall = ev19.base, ev19.model_scores, ev19.strongest, ev19.Recall
load_run, address_weights = ev20.load_run, ev20.address_weights

VARIANTS = ('solo', 'r010', 'r025', 'r050', 'bal')


def p2_models(seeds=SEEDS):
    # key -> (paper name, licit ratio or None, seed or None), in ratio order
    m = {'csxgb': ('CS-XGBoost', None, None), 'v2r2': ('V2-FAAT', None, None)}
    for v in VARIANTS:
        for s in seeds:
            m[key_of(v, 2, s)] = (t21.TABLE_NAME[v], t21.RATIO_VALUE[v], s)
    return m


def flagged_targets(tag, key, mask):
    # every illicit row in `mask` that the model flags at the lowest of its three validation-FPR thresholds (task 13, part 1)
    return ev20.flagged_targets(tag, key, mask, out_dir=TARGETS21)

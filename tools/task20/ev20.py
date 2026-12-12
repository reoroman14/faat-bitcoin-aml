# -*- coding: utf-8 -*-
# Task 20: shared evaluation helpers. tools\task19\ev19.py is imported unchanged (Recall, strongest, load_run); the score cache is kept in
# data\v20\scores (ev19's cache folder is set to it in memory, so nothing is written to data\v19).
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task20')
sys.path.insert(1, r'D:\BitcoinAML_SGNN\tools\task09')
import t20  # noqa: E402
from t20 import ATTACKS20, LV, LVTXT, REG, SEEDS, TARGETS20, V19, V20, key_of, load_model, refuse_if_exists, thresholds  # noqa: E402,F401
import ev19  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ev19.SCORES = os.path.join(V20, 'scores')
base, model_scores, strongest, Recall = ev19.base, ev19.model_scores, ev19.strongest, ev19.Recall

# models of the comparison (P2): key -> (paper name, seed)
P2_MODELS = {'csxgb': ('CS-XGBoost', None), 'v2r2': ('V2-FAAT', None)}
for _v, _n in (('solo', 'V2-FAAT-solo'), ('bal', 'V2-FAAT-bal')):
    for _s in SEEDS:
        P2_MODELS[key_of(_v, 2, _s)] = (_n, _s)
P3_MODELS = {'csxgb_p3': ('CS-XGBoost', None), 'v2r2_p3': ('V2-FAAT-solo', None), key_of('bal', 2, 1, 'P3'): ('V2-FAAT-bal', 1)}


def flagged_targets(tag, key, mask, out_dir=TARGETS20):
    # every illicit row in `mask` that the model flags at the lowest of its three validation-FPR thresholds (task 13, part 1)
    out = os.path.join(out_dir, f'{tag}_{key}.csv')
    refuse_if_exists(out)
    os.makedirs(out_dir, exist_ok=True)
    c, s, th = base(), model_scores(key), thresholds(key)
    lo = min(th[lv] for lv in LV)
    m = mask & (c['y'] == 1) & (s >= lo)
    df = pd.DataFrame({'step': c['step'][m].astype('int64'), 'address': c['address'][m], 'tree_index': c['tree_index'][m],
                       'score_clean': s[m]})
    df.to_csv(out, index=False)
    print(f'{tag} {REG[key][0]} ({key}): lowest validation-FPR threshold {lo:.6f}; {len(df)} of {int((mask & (c["y"] == 1)).sum())} illicit rows')
    return df


def load_run(path, tg):
    a = pd.read_csv(os.path.join(path, 'attacks.csv')).set_index('tree_index')
    assert a.index.is_unique and set(a.index) == set(tg.tree_index) and (a.K == 10).all(), path
    return a.loc[tg.tree_index.values]


def address_weights(codes, n_boot=10000, seed=1):
    # bootstrap over addresses (task 19 part 3): resample the addresses with replacement; every draw of an address keeps its weight
    na = int(codes.max()) + 1
    rng = np.random.RandomState(seed)
    W = np.empty((n_boot, len(codes)), dtype=np.float32)
    for i in range(n_boot):
        W[i] = np.bincount(rng.randint(0, na, na), minlength=na)[codes]
    return W

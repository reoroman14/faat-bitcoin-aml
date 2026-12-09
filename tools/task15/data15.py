# -*- coding: utf-8 -*-
# Task 15: scores and thresholds of all models (src\final\evalcommon.Data) with V2_x4 added, and the linked group of every test row
# (tools\task09\bootstrap_cluster.clusters).
import os

import numpy as np

from t15 import MODELS, MODELS16, ROBUST, booster, thresholds


def load(cluster=True):
    from final.evalcommon import Data
    from rse.rows import base
    d = Data()
    z = np.load(os.path.join(ROBUST, 'eval', 'base_scores.npz'), allow_pickle=True)
    d.address = z['address']
    c = base()
    assert (c['tree_index'] == d.tree_index).all() and (c['y'] == d.y_all).all()
    for sh in ('v2x3', 'v2x4'):
        lab, f = MODELS[sh]
        if os.path.exists(f) and os.path.exists(f.replace('.json', '_info.json')):
            d.scores[lab] = booster(sh, 16).inplace_predict(c['X']).astype(np.float64)
            d.thr.update({(lab, k): v for k, v in thresholds(sh).items()})
    s = booster('v2r2', 16).inplace_predict(c['X']).astype(np.float64)
    assert (s == d.scores['V2_r2 alone']).all()     # the same rows as the saved scores
    if not cluster:
        return d, None
    from bootstrap_cluster import clusters
    return d, clusters(d.step, d.address[d.test])

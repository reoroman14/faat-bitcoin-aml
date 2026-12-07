# -*- coding: utf-8 -*-
# Task 8, step 4: the task-7 round-1 refit (tools\task07\build_round.py) with a sample weight w on the attacked rows.
# Copied from src\rse\views.fit_meta / best_threshold and tools\task07\build_round.main with these changes only
# (recorded in reports\task_08_changes.md):
#   - V2 is fitted with sample_weight = 1 on clean rows and w on attacked rows; scale_pos_weight = licit weight /
#     illicit weight of that weighted training set = licit / (clean illicit + w x attacked rows), which is the task-7
#     definition (licit/illicit ratio of the augmented set) for w = 1;
#   - the meta-learner (standardised LR) is fitted with the same weights (clean validation rows 1, attacked rows w),
#     in the 5 out-of-fold fits and in the final fit; the threshold is the F1-optimal threshold of the WEIGHTED
#     out-of-fold predictions (precision_recall_curve with sample_weight). For w = 1 every weight is 1 and the result
#     is the task-7 RSE_r1.
import numpy as np
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import StratifiedGroupKFold

from rse.common import SEED
from rse.views import make_lr


def best_threshold_w(y, prob, w=None):
    precision, recall, thresholds = precision_recall_curve(y, prob, sample_weight=w)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    k = int(np.argmax(f1[:-1]))
    return float(thresholds[k]), float(f1[k])


def fit_meta_weighted(F, y, groups, w):
    oof = np.zeros(len(y), dtype=np.float64)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for tr, te in cv.split(F, y, groups):
        m = make_lr()
        m.fit(F[tr], y[tr], logisticregression__sample_weight=w[tr])
        oof[te] = m.predict_proba(F[te])[:, 1]
    thr, f1 = best_threshold_w(y, oof, w)
    m = make_lr()
    m.fit(F, y, logisticregression__sample_weight=w)
    return m, thr, oof, f1

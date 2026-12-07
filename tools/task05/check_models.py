# -*- coding: utf-8 -*-
# Task 5, step 1 (check): load the three saved models of data\attacks\models\, score the P2 validation and test rows,
# and check (a) the scores equal those saved by train_models.py in p2_scores.csv (within 1e-6, same decisions), (b) the cost-sensitive XGBoost
# threshold recomputed from the loaded model equals the saved one and task 4's, and (c) every P2 test metric of every
# report group equals task 4's seed-1 value (tools\task04\out\tree_metrics_causal.csv). Task 4 stored its metrics in
# a csv and pandas' csv parser may change the last bit of a 17-digit value, so (c) uses |difference| <= 1e-12.
# (train_models.py compared bit for bit and therefore printed "DIFFERENT" for differences of 1.1e-16; its outputs
# were kept, not overwritten.) Output: data\attacks\models\models_check.json (refuses to run if it exists).
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task05')
from attack.data import load_tree_data, p2_selectors  # noqa: E402
from attack.models import load_models  # noqa: E402

OUT = r'D:\BitcoinAML_SGNN\data\attacks\models\models_check.json'
if os.path.exists(OUT):
    sys.exit(f'refusing to run: {OUT} exists')
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_recall_curve,  # noqa: E402
                             precision_score, recall_score, roc_auc_score)


def metrics(y, prob, pred):
    out = {'rows': len(y), 'illicit': int((y == 1).sum()),
           'precision': precision_score(y, pred, zero_division=0), 'recall': recall_score(y, pred, zero_division=0),
           'F1': f1_score(y, pred, zero_division=0), 'accuracy': accuracy_score(y, pred)}
    out['AUPRC'] = average_precision_score(y, prob) if out['illicit'] > 0 else np.nan
    out['AUC_hard'] = roc_auc_score(y, pred) if 0 < out['illicit'] < len(y) else np.nan
    return out


d = load_tree_data()
sel = p2_selectors(d)
y, st = d['y'].astype(int), d['step']
yt, stt = y[sel['test']], st[sel['test']]
steps_all = np.load(r'D:\BitcoinAML_SGNN\tools\task03\out\address_steps.npz', allow_pickle=False)
seen = set(steps_all['address'][steps_all['step'] <= 34].tolist())
is_new = np.array([a not in seen for a in d['address'][sel['test']]])
groups = {'test_all': np.ones(len(yt), dtype=bool), 'test_new': is_new,
          'steps_35_42': (stt >= 35) & (stt <= 42), 'steps_43_49': (stt >= 43) & (stt <= 49)}
saved = pd.read_csv(r'D:\BitcoinAML_SGNN\data\attacks\models\p2_scores.csv')
ref = pd.read_csv(r'D:\BitcoinAML_SGNN\tools\task04\out\tree_metrics_causal.csv')
ref = ref[(ref.protocol == 'P2') & (ref.seed == 1)]
models = load_models()
res = {}
for name, m in models.items():
    pv = m.score(d['X'][sel['val']])
    pt = m.score(d['X'][sel['test']])
    # XGBoost scores are float32; p2_scores.csv holds their shortest decimal form, hence a 1e-6 tolerance
    allp = np.concatenate([pv, pt]).astype(np.float64)
    same_scores = bool(np.abs(allp - saved[f'score_{name}'].values).max() <= 1e-6
                       and np.array_equal((allp >= m.threshold).astype(int), saved[f'flag_{name}'].values))
    if name == 'CS-XGB':
        pr, rc, th = precision_recall_curve(y[sel['val']], pv)
        f1 = 2 * pr * rc / np.maximum(pr + rc, 1e-12)
        thr = float(th[int(np.argmax(f1[:-1]))])
    else:
        thr = 0.5
    r = ref[ref.model == name]
    diffs = []
    for g, gm in groups.items():
        mm = metrics(yt[gm], pt[gm], (pt[gm] >= m.threshold).astype(int))
        rr = r[r.group == g].iloc[0]
        diffs += [abs(float(v) - float(rr[k])) for k, v in mm.items()]
    res[name] = {'scores_equal_saved': same_scores, 'threshold_saved': m.threshold, 'threshold_recomputed': thr,
                 'threshold_task4': float(r['threshold'].iloc[0]),
                 'threshold_equal': thr == m.threshold == float(r['threshold'].iloc[0]),
                 'max_abs_metric_diff_to_task4': max(diffs), 'metrics_equal_task4_1e-12': max(diffs) <= 1e-12,
                 'n_metrics': len(diffs), 'flagged_illicit_test_rows': int(((pt >= m.threshold) & (yt == 1)).sum())}
    print(name, res[name])
res['all_ok'] = all(v['scores_equal_saved'] and v['threshold_equal'] and v['metrics_equal_task4_1e-12']
                    for v in res.values())
print('all checks passed:', res['all_ok'])
with open(OUT, 'w', encoding='utf-8') as f:
    json.dump(res, f, indent=1)

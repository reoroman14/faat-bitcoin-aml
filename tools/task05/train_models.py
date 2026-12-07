# -*- coding: utf-8 -*-
# Task 5, step 1: retrain RF, XGBoost and cost-sensitive XGBoost on P2 with the task-4 causal features
# (tools\task04\out\tree_data_causal.npz, P2 fit rows), seed 1, with the grid point each model selected in task 4 for
# seed 1 (tools\task04\out\tree_metrics_causal.csv), the same model settings as tools\task04\tree_baselines.py, and
# the task-4 decision thresholds (0.5 for RF and XGBoost; for cost-sensitive XGBoost the validation-optimal
# threshold, recomputed the same way and checked against task 4). The P2 test metrics of every report group must
# equal the task-4 seed-1 values.
# Outputs (data\attacks\models\, refuses to run if the folder holds any of them):
#   RF.joblib, XGB.json, CS-XGB.json   the models
#   models.json                        parameters, thresholds, seed, checks
#   p2_scores.csv                      per P2 validation/test row: tree-data index, split, address, step, label,
#                                      score and decision of every model
import ast
import json
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from attack.data import load_tree_data, p2_selectors  # noqa: E402

OUT = r'D:\BitcoinAML_SGNN\data\attacks\models'
T4 = r'D:\BitcoinAML_SGNN\tools\task04\out\tree_metrics_causal.csv'
SEED = 1
FILES = ['RF.joblib', 'XGB.json', 'CS-XGB.json', 'models.json', 'p2_scores.csv']
os.makedirs(OUT, exist_ok=True)
for f in FILES:
    if os.path.exists(os.path.join(OUT, f)):
        sys.exit(f'refusing to run: {os.path.join(OUT, f)} exists')


def metrics(y, prob, pred):
    # identical to tools\task04\tree_baselines.metrics
    out = {'rows': len(y), 'illicit': int((y == 1).sum()),
           'precision': precision_score(y, pred, zero_division=0), 'recall': recall_score(y, pred, zero_division=0),
           'F1': f1_score(y, pred, zero_division=0), 'accuracy': accuracy_score(y, pred)}
    out['AUPRC'] = average_precision_score(y, prob) if out['illicit'] > 0 else np.nan
    out['AUC_hard'] = roc_auc_score(y, pred) if 0 < out['illicit'] < len(y) else np.nan
    return out


def best_threshold(y, prob):
    # identical to tools\task04\tree_baselines.best_threshold
    precision, recall, thresholds = precision_recall_curve(y, prob)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    k = int(np.argmax(f1[:-1]))
    return float(thresholds[k]), float(f1[k])


def make_model(name, params, seed, spw):
    # identical to tools\task04\tree_baselines.make_model
    if name == 'RF':
        return RandomForestClassifier(n_estimators=300, max_features='sqrt', n_jobs=24, random_state=seed, **params)
    extra = {'scale_pos_weight': spw} if name == 'CS-XGB' else {}
    return xgb.XGBClassifier(n_estimators=400, subsample=0.8, colsample_bytree=0.8, tree_method='hist',
                             n_jobs=16, random_state=seed, eval_metric='logloss', **params, **extra)


t0 = time.time()
d = load_tree_data()
sel = p2_selectors(d)
X, y, steps = d['X'], d['y'].astype(int), d['step']
Xf, yf = X[sel['fit']], y[sel['fit']]
Xv, yv = X[sel['val']], y[sel['val']]
Xt, yt, st = X[sel['test']], y[sel['test']], steps[sel['test']]
spw = float((yf == 0).sum()) / float((yf == 1).sum())
steps_all = np.load(r'D:\BitcoinAML_SGNN\tools\task03\out\address_steps.npz', allow_pickle=False)
seen = set(steps_all['address'][steps_all['step'] <= 34].tolist())
is_new = np.array([a not in seen for a in d['address'][sel['test']]])
groups = {'test_all': np.ones(len(yt), dtype=bool), 'test_new': is_new,
          'steps_35_42': (st >= 35) & (st <= 42), 'steps_43_49': (st >= 43) & (st <= 49)}
print(f'P2 fit rows {len(yf):,} (illicit {yf.sum():,}), val {len(yv):,}, test {len(yt):,} (illicit {yt.sum():,}); '
      f'scale_pos_weight {spw:.6f}', flush=True)
ref = pd.read_csv(T4)
ref = ref[(ref.protocol == 'P2') & (ref.seed == SEED)]
meta = {'seed': SEED, 'data': r'tools\task04\out\tree_data_causal.npz', 'scale_pos_weight': spw, 'models': {}}
scores = pd.DataFrame({'tree_index': np.concatenate([np.where(sel['val'])[0], np.where(sel['test'])[0]])})
scores['split'] = ['val'] * int(sel['val'].sum()) + ['test'] * int(sel['test'].sum())
scores['address'] = d['address'][scores.tree_index]
scores['step'] = d['step'][scores.tree_index]
scores['y'] = y[scores.tree_index]
all_ok = True
for name, fname in [('RF', 'RF.joblib'), ('XGB', 'XGB.json'), ('CS-XGB', 'CS-XGB.json')]:
    r = ref[ref.model == name]
    params = ast.literal_eval(r['params'].iloc[0])
    model = make_model(name, params, SEED, spw)
    model.fit(Xf, yf)
    pv = model.predict_proba(Xv)[:, 1]
    thr = best_threshold(yv, pv)[0] if name == 'CS-XGB' else 0.5
    pt = model.predict_proba(Xt)[:, 1]
    yhat = (pt >= thr).astype(int)
    diffs = {}
    for gname, g in groups.items():
        m = metrics(yt[g], pt[g], yhat[g])
        rr = r[r.group == gname].iloc[0]
        for k, v in m.items():
            diffs[f'{gname}.{k}'] = abs(float(v) - float(rr[k]))
    max_diff = max(diffs.values())
    thr_diff = abs(thr - float(r['threshold'].iloc[0]))
    ok = max_diff == 0.0 and thr_diff == 0.0
    all_ok &= ok
    m_all = metrics(yt, pt, yhat)
    print(f'{name}: params {params} threshold {thr!r} (task 4: {float(r["threshold"].iloc[0])!r}) | test F1 '
          f'{m_all["F1"]:.6f} P {m_all["precision"]:.6f} R {m_all["recall"]:.6f} AUPRC {m_all["AUPRC"]:.6f} | '
          f'max |difference| to task 4 over {len(diffs)} group metrics: {max_diff:.3g} -> {"EQUAL" if ok else "DIFFERENT"} '
          f'| flagged illicit test rows {int(((yhat == 1) & (yt == 1)).sum()):,} ({time.time() - t0:.0f} s)', flush=True)
    if name == 'RF':
        model.set_params(n_jobs=1)
        joblib.dump(model, os.path.join(OUT, fname), compress=3)
    else:
        model.save_model(os.path.join(OUT, fname))
    meta['models'][name] = {'params': params, 'threshold': thr, 'file': fname, 'test_metrics': m_all,
                            'max_abs_diff_to_task4': max_diff, 'equal_to_task4': ok}
    p_all = np.concatenate([pv, pt])
    scores[f'score_{name}'] = p_all
    scores[f'flag_{name}'] = (p_all >= thr).astype(int)
scores.to_csv(os.path.join(OUT, 'p2_scores.csv'), index=False)
meta['all_equal_to_task4'] = bool(all_ok)
with open(os.path.join(OUT, 'models.json'), 'w', encoding='utf-8') as f:
    json.dump(meta, f, indent=1, default=float)
print(f'all models equal to task 4 seed 1: {all_ok}; done {time.time() - t0:.0f} s')

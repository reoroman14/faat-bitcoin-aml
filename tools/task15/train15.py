# -*- coding: utf-8 -*-
# Task 15, step 1: FAAT rounds 3 and 4 (tools\task07\build_round.py, the V2 part only).
#   python train15.py check        refit V2_r2 from the saved task-7 rows and compare with the saved model
#   python train15.py targets <r>  (r = 3, 4) the illicit fit / validation rows that the current model (V2_r2, V2_x3) flags at its own
#                                  threshold (task 7): data\v16\targets\x<r>_fit.csv, x<r>_val.csv; x<r>_beam.csv = 1,000 of the fit rows
#                                  (src\rse\rows.stratified, by step, seed 1)
#   python train15.py fit <r>      training rows = clean fit rows + task-7 rounds 1 and 2 + the final rows (attacked address and every new
#                                  address, label illicit) of every fit-step attack of rounds 3..r with at least one operation, from the
#                                  runs x<k>_fit (greedy, K = 5 and 10) and x<k>_beam; same hyperparameters, seed and scale_pos_weight
#                                  rule as V2_r2; thresholds: own = validation F1, and validation FPR 0.5%, 1%, 2% (task 8, step 3).
# The validation-step attacks (x<r>_val) are only reported: task 7 gave them to the meta-learner, which is not used here.
# Output: data\v16\models\V2_x<r>.json, V2_x<r>_info.json, data\v16\round<r>.csv, round<r>_mix.csv. Refuses to overwrite.
import importlib.util
import json
import os
import sys
import time

# XGBoost's row sampling depends on the number of threads: 16, as when V2_r2 was trained (with 1 thread the refit differs)
os.environ['OMP_NUM_THREADS'] = '16'
from collections import Counter  # noqa: E402

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task15')
from t15 import ATTACKS16, LV, MODELS, MODELS16, ROOT, RSE, TARGETS16, V16, booster, refuse_if_exists, thresholds  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xgboost as xgb  # noqa: E402
from rse.rows import base, stratified  # noqa: E402
from rse.views import V2_PARAMS, best_threshold  # noqa: E402

TASK7 = [os.path.join(RSE, 'attacks', r) for r in ('r1_v2_fit', 'r1_rse_fit', 'r2_v2_fit', 'r2_rse_fit')]
PREV = {3: 'v2r2', 4: 'v2x3'}
BEAM_N = 1000


def fpr_threshold():
    sp = importlib.util.spec_from_file_location('thr8', os.path.join(ROOT, 'tools', 'task08', 'thresholds.py'))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m.fpr_threshold


def final_rows(d):
    a = pd.read_csv(os.path.join(d, 'attacks.csv'))
    z = np.load(os.path.join(d, 'rows.npz'))
    ids = a.loc[a.iterations >= 1, 'attack_id'].values
    m = (z['role'] >= 0) & np.isin(z['attack_id'], ids)
    return z['X'][m], a


def train(dirs):
    c = base()
    fit = c['split'] == 'fit'
    Xa = np.vstack([final_rows(d)[0] for d in dirs])
    X = np.vstack([c['X'][fit], Xa])
    y = np.concatenate([c['y'][fit].astype(int), np.ones(len(Xa), dtype=int)])
    spw = float((y == 0).sum()) / float((y == 1).sum())
    m = xgb.XGBClassifier(**V2_PARAMS, scale_pos_weight=spw)
    m.fit(X, y)
    return m, spw, int(fit.sum()), len(Xa)


def targets(r):
    c = base()
    outs = [os.path.join(TARGETS16, f'x{r}_{k}.csv') for k in ('fit', 'val', 'beam')]
    refuse_if_exists(*outs)
    os.makedirs(TARGETS16, exist_ok=True)
    sh = PREV[r]
    s, t = booster(sh, 16).inplace_predict(c['X']).astype(np.float64), thresholds(sh)['own']
    for k, o in zip(('fit', 'val'), outs):
        m = (c['split'] == k) & (c['y'] == 1)
        f = m & (s >= t)
        df = pd.DataFrame({'step': c['step'][f].astype(int), 'address': c['address'][f], 'split': k, 'tree_index': c['tree_index'][f],
                           'score': s[f]})
        df.to_csv(o, index=False)
        print(f'round {r}, {MODELS[sh][0]}, threshold {t:.4f}: {k} illicit rows {m.sum()}, flagged {len(df)}')
        if k == 'fit':
            b = stratified(df, BEAM_N, 1)
            b.to_csv(outs[2], index=False)
            print(f'beam sample: {len(b)} rows')


def fit(r):
    t0 = time.time()
    name = f'V2_x{r}'
    f, fi = os.path.join(MODELS16, name + '.json'), os.path.join(MODELS16, name + '_info.json')
    outs = [os.path.join(V16, f'round{r}.csv'), os.path.join(V16, f'round{r}_mix.csv')]
    refuse_if_exists(f, fi, *outs)
    os.makedirs(MODELS16, exist_ok=True)
    runs = [f'x{k}_{p}' for k in range(3, r + 1) for p in ('fit', 'beam')]
    m, spw, n0, na = train(TASK7 + [os.path.join(ATTACKS16, x) for x in runs])
    m.save_model(f)
    c = base()
    val, y = c['split'] == 'val', c['y'].astype(int)
    pv = m.get_booster().inplace_predict(c['X'][val]).astype(np.float64)
    own, f1 = best_threshold(y[val], pv)
    lic, thr = pv[y[val] == 0], {'own': own}
    ft = fpr_threshold()
    for lv in LV:
        thr[lv] = ft(lic, float(lv[3:]))
    info = {'model': name, 'round': r, 'fit_rows_clean': n0, 'fit_rows_augmented': na, 'scale_pos_weight': spw, 'threshold': own,
            'clean_val_F1': f1, 'seed': 1, 'thresholds': thr, 'val_FPR': {k: float((lic >= t).mean()) for k, t in thr.items()},
            'val_recall': {k: float((pv[y[val] == 1] >= t).mean()) for k, t in thr.items()}}
    with open(fi, 'w', encoding='utf-8') as h:
        json.dump(info, h, indent=1)
    rec, mix = [], []
    for p in ('fit', 'beam', 'val'):
        d = os.path.join(ATTACKS16, f'x{r}_{p}')
        X, a = final_rows(d)
        for K, g in list(a.groupby('K')) + [('all', a)]:
            z = np.load(os.path.join(d, 'rows.npz'))
            ids = g.loc[g.iterations >= 1, 'attack_id'].values
            rec.append({'round': r, 'run': f'x{r}_{p}', 'model_attacked': MODELS[PREV[r]][0],
                        'use': 'not added (validation steps)' if p == 'val' else 'added to the training data', 'K': K, 'attacks': len(g),
                        'rows_attacked': g.tree_index.nunique(), 'evaded_own_threshold': int((g.score_min < g.threshold).sum()),
                        'attacks_with_operations': len(ids), 'feature_rows': int(((z['role'] >= 0) & np.isin(z['attack_id'], ids)).sum()),
                        'mean_operations': g.loc[g.iterations >= 1, 'iterations'].mean(), 'mean_seconds': g.seconds.mean()})
        ops = [o for x in a.loc[a.iterations >= 1, 'ops'] for o in json.loads(x)]
        n, e = Counter(o['op'] for o in ops), Counter(o['op'] for o in ops if 'ext' in o)
        for k in ('A1', 'A2', 'A3', 'A4', 'A5', 'A6'):
            mix.append({'round': r, 'run': f'x{r}_{p}', 'operation': k, 'count': n[k], 'share': n[k] / max(len(ops), 1), 'extended_values': e[k],
                        'share_extended': e[k] / n[k] if n[k] else np.nan})
        mix.append({'round': r, 'run': f'x{r}_{p}', 'operation': 'all', 'count': len(ops), 'share': 1.0, 'extended_values': sum(e.values()),
                    'share_extended': sum(e.values()) / max(len(ops), 1)})
    pd.DataFrame(rec).to_csv(outs[0], index=False)
    pd.DataFrame(mix).to_csv(outs[1], index=False)
    print(json.dumps(info, indent=1))
    print(pd.DataFrame(rec).to_string())
    print(pd.DataFrame(mix).round(3).to_string(), f'\n{time.time() - t0:.0f} s')


def check():
    m, spw, n0, na = train(TASK7)
    X = base()['X']
    d = np.abs(m.get_booster().inplace_predict(X) - booster('v2r2', 16).inplace_predict(X)).max()
    print(f'V2_r2 refitted: {n0} + {na} rows, scale_pos_weight {spw}; largest score difference to the saved model on {len(X)} rows: {d}')


if __name__ == '__main__':
    {'check': lambda: check(), 'targets': lambda: targets(int(sys.argv[2])), 'fit': lambda: fit(int(sys.argv[2]))}[sys.argv[1]]()

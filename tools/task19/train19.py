# -*- coding: utf-8 -*-
# Task 19, part 1: the P3 split (fit steps 1-20, validation 21-24, test 25-34) and its models. No retuning: the P2 hyperparameters of task 5
# (data\attacks\models\models.json) and the V2 settings of task 7 (src\rse\views.V2_PARAMS) are used unchanged.
#   python train19.py features      rebuild the 55 causal address features of every labelled row of steps 1-34 with the task-4 builder
#                                   (build_address_features(edges, cutoff=t, cutoff_on='time_step')), exactly as for P2, and compare with
#                                   the rows used for P2 (the 182 per-step transaction means do not depend on the split). Output:
#                                   data\v19\p3_features_check.csv
#   python train19.py clean         XGBoost, RF and CS-XGBoost on the P3 fit rows (task-5 code copied: make_model, thresholds 0.5 / 0.5 /
#                                   validation-F1); thresholds at validation FPR 0.5%, 1%, 2% on the clean licit validation rows (task 8).
#                                   The clean V2 model of task 7 is CS-XGBoost (same parameters and scale_pos_weight rule), so V2 round 0
#                                   on P3 is CS-XGBoost-P3. Check first: the same code on P2 gives the saved P2 models exactly.
#   python train19.py targets <r>   illicit fit rows (steps 1-20) that the round-(r-1) model flags at its own threshold (task 7)
#   python train19.py faat <r>      V2 round r on P3: clean P3 fit rows + the final rows (attacked address and every new address, label
#                                   illicit) of every attack with at least one operation in the greedy runs p3_r1..p3_r<r> (K = 5 and 10,
#                                   D1); scale_pos_weight recomputed; own threshold = validation F1; validation-FPR thresholds as above.
# Output: data\v19\models\*.json|joblib, *_info.json, data\v19\targets\p3_r<r>_fit.csv. Refuses to overwrite.
import ast
import json
import os
import sys
import time

# XGBoost's row sampling depends on the number of threads: 16, as when the P2 models were trained
os.environ['OMP_NUM_THREADS'] = '16'
sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task19')
from t19 import ATTACKS19, ATTACK_MODELS, LV, MODELS19, P3, ROOT, RSE, TARGETS19, V19, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FILES = {'XGB': 'XGB_P3.json', 'RF': 'RF_P3.joblib', 'CS-XGB': 'CSXGB_P3.json'}
ROUND_FILE = {0: 'CSXGB_P3.json', 1: 'V2_r1_P3.json', 2: 'V2_r2_P3.json'}


def fpr_threshold():
    import importlib.util
    sp = importlib.util.spec_from_file_location('thr8', os.path.join(ROOT, 'tools', 'task08', 'thresholds.py'))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m.fpr_threshold


def split_masks(step, s):
    return {k: (step >= a) & (step <= b) for k, (a, b) in s.items()}


def make_model(name, params, seed, spw):
    # copy of tools\task05\train_models.make_model (RF n_jobs 24 -> 16; the forest does not depend on n_jobs)
    import xgboost as xgb
    from sklearn.ensemble import RandomForestClassifier
    if name == 'RF':
        return RandomForestClassifier(n_estimators=300, max_features='sqrt', n_jobs=16, random_state=seed, **params)
    extra = {'scale_pos_weight': spw} if name == 'CS-XGB' else {}
    return xgb.XGBClassifier(n_estimators=400, subsample=0.8, colsample_bytree=0.8, tree_method='hist',
                             n_jobs=16, random_state=seed, eval_metric='logloss', **params, **extra)


def thresholds_for(own, pv, yv):
    ft = fpr_threshold()
    lic = pv[yv == 0]
    thr = {'own': float(own)}
    for lv in LV:
        thr[lv] = ft(lic, float(lv[3:]))
    return thr, {k: float((lic >= t).mean()) for k, t in thr.items()}, {k: float((pv[yv == 1] >= t).mean()) for k, t in thr.items()}


def features():
    out = os.path.join(V19, 'p3_features_check.csv')
    refuse_if_exists(out)
    from features.address_features import FEATURE_NAMES, build_address_features
    from features.raw_edges import load_elliptic_edges
    from rse.rows import base
    t0 = time.time()
    c = base()
    edges = load_elliptic_edges()
    rec = []
    for t in range(1, 35):
        k = np.where(c['step'] == t)[0]
        addrs = c['address'][k].astype(str)
        f = build_address_features(edges, cutoff=t, cutoff_on='time_step', addresses=addrs)
        assert list(f.index) == list(addrs) and list(f.columns) == FEATURE_NAMES
        old = c['X'][k, :55]
        d = np.abs(f.values - old)
        rel = d <= 1e-9 * np.abs(old) + 1e-12
        rec.append({'step': t, 'P3_split': next(s for s, (a, b) in P3.items() if a <= t <= b), 'rows': len(k),
                    'illicit': int((c['y'][k] == 1).sum()), 'rows_identical': int((d == 0).all(axis=1).sum()),
                    'rows_equal_1e-9': int(rel.all(axis=1).sum()), 'max_abs_diff': float(d.max())})
        print(rec[-1], flush=True)
    r = pd.DataFrame(rec)
    os.makedirs(V19, exist_ok=True)
    r.to_csv(out, index=False)
    print(f'{r.rows.sum()} rows of steps 1-34; identical {r.rows_identical.sum()}; equal within 1e-9 {r["rows_equal_1e-9"].sum()}; '
          f'largest difference {r.max_abs_diff.max():.3g}; {time.time() - t0:.0f} s')


def clean():
    import joblib
    from attack.data import load_tree_data, p2_selectors
    outs = [os.path.join(MODELS19, f) for f in FILES.values()] + [os.path.join(MODELS19, os.path.splitext(f)[0] + '_info.json')
                                                                     for f in FILES.values()]
    refuse_if_exists(*outs)
    os.makedirs(MODELS19, exist_ok=True)
    from rse.views import best_threshold
    t0 = time.time()
    meta = json.load(open(os.path.join(ATTACK_MODELS, 'models.json'), encoding='utf-8'))
    d = load_tree_data()
    sel = p2_selectors(d)
    lab = sel['fit'] | sel['val'] | sel['test']
    # labelled rows only (the other tree rows are unlabelled addresses), in the order of the tree data
    X, y, step = d['X'][lab], d['y'][lab].astype(int), d['step'][lab]
    assert (sel['fit'][lab] == ((step >= 1) & (step <= 30))).all() and (sel['test'][lab] == (step >= 35)).all()
    # check: the copied code on P2 reproduces the saved XGBoost and CS-XGBoost models (the forest is checked by its saved scores)
    m2 = split_masks(step, {'fit': (1, 30), 'val': (31, 34), 'test': (35, 49)})
    spw2 = float((y[m2['fit']] == 0).sum()) / float((y[m2['fit']] == 1).sum())
    assert spw2 == meta['scale_pos_weight']
    import xgboost as xgb
    for name in ('XGB', 'CS-XGB'):
        m = make_model(name, meta['models'][name]['params'], 1, spw2).fit(X[m2['fit']], y[m2['fit']])
        old = xgb.XGBClassifier()
        old.load_model(os.path.join(ATTACK_MODELS, meta['models'][name]['file']))
        diff = np.abs(m.predict_proba(X)[:, 1] - old.predict_proba(X)[:, 1]).max()
        print(f'P2 check {name}: largest score difference to the saved model {diff:.3g}', flush=True)
        assert diff == 0.0
    m3 = split_masks(step, P3)
    yf, yv = y[m3['fit']], y[m3['val']]
    spw = float((yf == 0).sum()) / float((yf == 1).sum())
    print(f'P3: fit rows {m3["fit"].sum()} (illicit {yf.sum()}), validation {m3["val"].sum()} (illicit {yv.sum()}), test {m3["test"].sum()} '
          f'(illicit {y[m3["test"]].sum()}); scale_pos_weight {spw:.6f} (P2 {spw2:.6f})', flush=True)
    for name, fname in FILES.items():
        params = meta['models'][name]['params']
        m = make_model(name, params, 1, spw).fit(X[m3['fit']], yf)
        pv = m.predict_proba(X[m3['val']])[:, 1].astype(np.float64)
        own = best_threshold(yv, pv)[0] if name == 'CS-XGB' else 0.5
        thr, vfpr, vrec = thresholds_for(own, pv, yv)
        if name == 'RF':
            m.set_params(n_jobs=1)
            joblib.dump(m, os.path.join(MODELS19, fname), compress=3)
        else:
            m.save_model(os.path.join(MODELS19, fname))
        info = {'model': name, 'split': 'P3', 'fit_steps': P3['fit'], 'val_steps': P3['val'], 'params': params, 'seed': 1,
                'scale_pos_weight': spw if name == 'CS-XGB' else None, 'threshold': own, 'thresholds': thr, 'val_FPR': vfpr,
                'val_recall': vrec, 'note': 'P2 hyperparameters unchanged (no retuning)'}
        with open(os.path.join(MODELS19, os.path.splitext(fname)[0] + '_info.json'), 'w', encoding='utf-8') as h:
            json.dump(info, h, indent=1)
        print(json.dumps(info), f'{time.time() - t0:.0f} s', flush=True)


def load_round(r, nthread=16):
    from rse.views import load_booster
    f = os.path.join(MODELS19, ROUND_FILE[r])
    info = json.load(open(os.path.splitext(f)[0] + '_info.json', encoding='utf-8'))
    return load_booster(f, nthread), info['thresholds']


def targets(r):
    from rse.rows import base
    out = os.path.join(TARGETS19, f'p3_r{r}_fit.csv')
    refuse_if_exists(out)
    os.makedirs(TARGETS19, exist_ok=True)
    c = base()
    b, th = load_round(r - 1)
    s = b.inplace_predict(c['X']).astype(np.float64)
    m = (c['step'] >= P3['fit'][0]) & (c['step'] <= P3['fit'][1]) & (c['y'] == 1)
    f = m & (s >= th['own'])
    df = pd.DataFrame({'step': c['step'][f].astype(int), 'address': c['address'][f], 'split': 'fit', 'tree_index': c['tree_index'][f],
                       'score': s[f]})
    df.to_csv(out, index=False)
    print(f'round {r}: model {ROUND_FILE[r - 1]}, own threshold {th["own"]:.6f}; illicit fit rows {m.sum()}, flagged {len(df)}')


def final_rows(d):
    a = pd.read_csv(os.path.join(d, 'attacks.csv'))
    z = np.load(os.path.join(d, 'rows.npz'))
    ids = a.loc[a.iterations >= 1, 'attack_id'].values
    m = (z['role'] >= 0) & np.isin(z['attack_id'], ids)
    return z['X'][m], a


def faat(r):
    import xgboost as xgb
    from rse.rows import base
    from rse.views import V2_PARAMS, best_threshold
    f = os.path.join(MODELS19, ROUND_FILE[r])
    fi = os.path.splitext(f)[0] + '_info.json'
    refuse_if_exists(f, fi)
    c = base()
    m3 = split_masks(c['step'], P3)
    runs = [os.path.join(ATTACKS19, f'p3_r{k}') for k in range(1, r + 1)]
    Xa, rec = [], []
    for d in runs:
        x, a = final_rows(d)
        Xa.append(x)
        for K, g in a.groupby('K'):
            rec.append({'run': os.path.basename(d), 'K': int(K), 'attacks': len(g), 'rows_attacked': g.tree_index.nunique(),
                        'evaded_own_threshold': int((g.score_min < g.threshold).sum()), 'with_operations': int((g.iterations >= 1).sum())})
        rec.append({'run': os.path.basename(d), 'K': 'all', 'feature_rows_added': len(x)})
    Xa = np.vstack(Xa)
    X = np.vstack([c['X'][m3['fit']], Xa])
    y = np.concatenate([c['y'][m3['fit']].astype(int), np.ones(len(Xa), dtype=int)])
    spw = float((y == 0).sum()) / float((y == 1).sum())
    m = xgb.XGBClassifier(**V2_PARAMS, scale_pos_weight=spw)
    m.fit(X, y)
    m.save_model(f)
    yv = c['y'][m3['val']].astype(int)
    pv = m.get_booster().inplace_predict(c['X'][m3['val']]).astype(np.float64)
    own, f1 = best_threshold(yv, pv)
    thr, vfpr, vrec = thresholds_for(own, pv, yv)
    info = {'model': f'V2_r{r}_P3', 'split': 'P3', 'round': r, 'fit_rows_clean': int(m3['fit'].sum()), 'fit_rows_augmented': len(Xa),
            'scale_pos_weight': spw, 'threshold': own, 'clean_val_F1': f1, 'seed': 1, 'thresholds': thr, 'val_FPR': vfpr, 'val_recall': vrec,
            'runs': rec, 'note': 'task-7 recipe; round 1 attacks only V2 round 0 (= CS-XGBoost-P3), not RSE'}
    with open(fi, 'w', encoding='utf-8') as h:
        json.dump(info, h, indent=1, default=str)
    print(json.dumps(info, indent=1, default=str))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'features':
        features()
    elif cmd == 'clean':
        clean()
    elif cmd == 'targets':
        targets(int(sys.argv[2]))
    elif cmd == 'faat':
        faat(int(sys.argv[2]))

# -*- coding: utf-8 -*-
# Task 4, step 5: copy of tools\task03\tree_baselines.py. The model code, grids, seeds, validation rule and report
# groups are unchanged; only the input feature file, the output folder and the list of protocols / models / seeds are
# taken from the command line:
#   python tree_baselines.py <features: causal|whole> <protocols, e.g. P2> [models e.g. RF,XGB,CS-XGB] [seeds e.g. 1,2]
# 'whole' uses tools\task03\out\tree_data.npz (whole-history wallet features, the task 3 data) and is used only to
# check that this copy reproduces the task 3 numbers; 'causal' uses tools\task04\out\tree_data_causal.npz.
# Outputs go to tools\task04\out with the suffix _<features>.
# The rest of this header is the original task 3 description.
# Task 3, step 4: tree baselines (random forest, XGBoost, cost-sensitive XGBoost) on exactly the address rows
# of the SGNN masks and the same 237 address features (unscaled [:, 2:] columns of the npz arrays).
# Protocols:
#   P1: train/test rows = SGNN P1 masks (task 2). Validation = a fixed 15 % random part of the P1 train rows
#       (seed 1); the models are fitted on the other 85 %. The P1 test rows are never used for any choice.
#   P2: train rows = SGNN P2 train mask (steps 1-30, down-sampled), validation = steps 31-34, test = steps 35-49.
# For every protocol, model and seed (1-5) a small grid is fitted on the train rows and the grid point with the
# best validation illicit F1 is kept (RF and XGBoost at threshold 0.5; cost-sensitive XGBoost at its own
# validation-optimal threshold). The cost-sensitive XGBoost uses scale_pos_weight = licit/illicit of its fit rows.
# Outputs (tools\task03\out): tree_metrics.csv (one row per protocol, model, seed, report group),
# tree_grid.csv (validation score of every grid point), tree_per_step.csv (P2 per-step metrics).
import itertools
import os
import sys
import time

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)

OUT = r'D:\BitcoinAML_SGNN\tools\task03\out'
OUT4 = r'D:\BitcoinAML_SGNN\tools\task04\out'
FEATURES = sys.argv[1]
assert FEATURES in ('causal', 'whole')
DATA_FILE = (os.path.join(OUT4, 'tree_data_causal.npz') if FEATURES == 'causal' else os.path.join(OUT, 'tree_data.npz'))
PROTOCOLS = sys.argv[2].split(',')
MODELS = sys.argv[3].split(',') if len(sys.argv) > 3 else ['RF', 'XGB', 'CS-XGB']
SEEDS = [int(s) for s in sys.argv[4].split(',')] if len(sys.argv) > 4 else [1, 2, 3, 4, 5]
P1_VAL_FRACTION = 0.15
P1_VAL_SEED = 1
RF_GRID = [{'max_depth': d, 'min_samples_leaf': l} for d, l in itertools.product([None, 20], [1, 5])]
XGB_GRID = [{'max_depth': d, 'learning_rate': lr} for d, lr in itertools.product([4, 8], [0.05, 0.1])]


def metrics(y, prob, pred):
    # illicit (class 1) precision, recall, F1; accuracy; AUPRC from the probabilities; AUC on hard predictions
    # (the same definition as get_indicators() in the SGNN code)
    out = {'rows': len(y), 'illicit': int((y == 1).sum()),
           'precision': precision_score(y, pred, zero_division=0), 'recall': recall_score(y, pred, zero_division=0),
           'F1': f1_score(y, pred, zero_division=0), 'accuracy': accuracy_score(y, pred)}
    out['AUPRC'] = average_precision_score(y, prob) if out['illicit'] > 0 else np.nan
    out['AUC_hard'] = roc_auc_score(y, pred) if 0 < out['illicit'] < len(y) else np.nan
    return out


def best_threshold(y, prob):
    # threshold on the validation rows that maximises illicit F1 (predict illicit when prob >= threshold)
    precision, recall, thresholds = precision_recall_curve(y, prob)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    k = int(np.argmax(f1[:-1]))
    return float(thresholds[k]), float(f1[k])


def make_model(name, params, seed, spw):
    if name == 'RF':
        return RandomForestClassifier(n_estimators=300, max_features='sqrt', n_jobs=24, random_state=seed, **params)
    extra = {'scale_pos_weight': spw} if name == 'CS-XGB' else {}
    return xgb.XGBClassifier(n_estimators=400, subsample=0.8, colsample_bytree=0.8, tree_method='hist',
                             n_jobs=16, random_state=seed, eval_metric='logloss', **params, **extra)


def load_protocol_rows():
    data = np.load(DATA_FILE, allow_pickle=False)
    print(f'features: {FEATURES} ({DATA_FILE}); protocols {PROTOCOLS}; models {MODELS}; seeds {SEEDS}', flush=True)
    steps_all = np.load(os.path.join(OUT, 'address_steps.npz'), allow_pickle=False)
    # global row index of every labelled row inside the concatenated per-step mask arrays
    step_sizes = np.bincount(steps_all['step'], minlength=50)[1:]
    offsets = np.concatenate([[0], np.cumsum(step_sizes)[:-1]])
    gidx = offsets[data['step'] - 1] + data['row']
    p1 = np.load(os.path.join(OUT, 'masks_SGNN_temporal_P1.npz'))
    p2 = np.load(os.path.join(OUT, 'masks_SGNN_temporal_P2.npz'))
    for m in (p1, p2):
        assert len(m['address_y']) == len(steps_all['step'])
        # labels of the masks and of the tree data must agree row by row
        assert (m['address_y'][gidx] == data['y']).all()
    # every masked row must be a labelled row
    for m in (p1, p2):
        for k in ('address_train_mask', 'address_val_mask', 'address_test_mask'):
            assert m[k].sum() == m[k][gidx].sum(), k
    sel = {'P1': {'train': p1['address_train_mask'][gidx], 'test': p1['address_test_mask'][gidx]},
           'P2': {'train': p2['address_train_mask'][gidx], 'val': p2['address_val_mask'][gidx],
                  'test': p2['address_test_mask'][gidx]}}
    # P1 validation: fixed 15 % random part of the P1 train rows; the fit rows are the remaining 85 %
    rng = np.random.RandomState(P1_VAL_SEED)
    p1_train_idx = np.where(sel['P1']['train'])[0]
    val_idx = rng.choice(p1_train_idx, size=int(round(P1_VAL_FRACTION * len(p1_train_idx))), replace=False)
    p1_val = np.zeros(len(data['y']), dtype=bool)
    p1_val[val_idx] = True
    sel['P1']['val'] = p1_val
    sel['P1']['fit'] = sel['P1']['train'] & ~p1_val
    sel['P2']['fit'] = sel['P2']['train']
    # "new" P2 test addresses: never present (labelled or not) in any time step of the train or validation period
    seen = set(steps_all['address'][steps_all['step'] <= 34].tolist())
    is_new = np.array([a not in seen for a in data['address']])
    return data, sel, is_new


def report_groups(protocol, steps, is_new):
    # boolean selectors over the test rows for every report group
    if protocol == 'P1':
        return {'test_all': np.ones(len(steps), dtype=bool)}
    groups = {'test_all': np.ones(len(steps), dtype=bool), 'test_new': is_new,
              'steps_35_42': (steps >= 35) & (steps <= 42), 'steps_43_49': (steps >= 43) & (steps <= 49)}
    return groups


def main():
    t_start = time.time()
    data, sel, is_new = load_protocol_rows()
    X, y, steps = data['X'], data['y'].astype(int), data['step']
    metric_rows, grid_rows, step_rows = [], [], []
    for protocol in PROTOCOLS:
        s = sel[protocol]
        Xf, yf = X[s['fit']], y[s['fit']]
        Xv, yv = X[s['val']], y[s['val']]
        Xt, yt, st, nt = X[s['test']], y[s['test']], steps[s['test']], is_new[s['test']]
        spw = float((yf == 0).sum()) / float((yf == 1).sum())
        print(f'== {protocol}: fit rows {len(yf)} (illicit {int(yf.sum())}), val rows {len(yv)} (illicit {int(yv.sum())}), '
              f'test rows {len(yt)} (illicit {int(yt.sum())}); scale_pos_weight {spw:.4f}', flush=True)
        groups = report_groups(protocol, st, nt)
        for name in MODELS:
            grid = RF_GRID if name == 'RF' else XGB_GRID
            for seed in SEEDS:
                best = None
                for params in grid:
                    t0 = time.time()
                    model = make_model(name, params, seed, spw)
                    model.fit(Xf, yf)
                    pv = model.predict_proba(Xv)[:, 1]
                    if name == 'CS-XGB':
                        thr, vf1 = best_threshold(yv, pv)
                    else:
                        thr = 0.5
                        vf1 = f1_score(yv, (pv >= thr).astype(int), zero_division=0)
                    grid_rows.append({'protocol': protocol, 'model': name, 'seed': seed, 'params': str(params),
                                      'threshold': thr, 'val_F1': vf1, 'val_AUPRC': average_precision_score(yv, pv),
                                      'fit_seconds': time.time() - t0})
                    if best is None or vf1 > best[0]:
                        best = (vf1, params, thr, model)
                vf1, params, thr, model = best
                pt = model.predict_proba(Xt)[:, 1]
                yhat = (pt >= thr).astype(int)
                for gname, g in groups.items():
                    row = {'protocol': protocol, 'model': name, 'seed': seed, 'group': gname, 'params': str(params),
                           'threshold': thr, 'val_F1': vf1}
                    row.update(metrics(yt[g], pt[g], yhat[g]))
                    metric_rows.append(row)
                if protocol == 'P2':
                    for step in range(35, 50):
                        g = st == step
                        row = {'protocol': protocol, 'model': name, 'seed': seed, 'time_step': step}
                        row.update(metrics(yt[g], pt[g], yhat[g]))
                        step_rows.append(row)
                print(f'{protocol} {name} seed {seed}: best {params} thr {thr:.4f} val F1 {vf1:.4f} | test F1 '
                      f'{f1_score(yt, yhat):.4f} P {precision_score(yt, yhat):.4f} R {recall_score(yt, yhat):.4f} '
                      f'AUPRC {average_precision_score(yt, pt):.4f} | {time.time() - t_start:.0f} s', flush=True)
                pd.DataFrame(metric_rows).to_csv(os.path.join(OUT4, f'tree_metrics_{FEATURES}.csv'), index=False)
                pd.DataFrame(grid_rows).to_csv(os.path.join(OUT4, f'tree_grid_{FEATURES}.csv'), index=False)
                pd.DataFrame(step_rows).to_csv(os.path.join(OUT4, f'tree_per_step_{FEATURES}.csv'), index=False)
    print(f'done in {time.time() - t_start:.0f} s')


if __name__ == '__main__':
    main()

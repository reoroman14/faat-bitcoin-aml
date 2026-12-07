# -*- coding: utf-8 -*-
# Task 9, step 3: refit V2_r2 and the RSE main meta-learner (RSE_r2) with seeds 2 and 3 on exactly the task-7 data.
# Copy of tools\task07\build_round.main for r = 2 (load_final_rows imported unchanged) with these changes only:
#   - V2 is fitted with random_state = seed (XGBoost row / column subsampling);
#   - the meta-learner is the same standardised LR with random_state = seed, fitted on the meta features computed with
#     the V2 of the same seed; the 5 out-of-fold folds that choose the threshold stay those of task 7
#     (StratifiedGroupKFold, random_state 1): only the model seeds change;
#   - only the two main models are fitted (no XGBoost meta-learner, no ablations).
# SGNN (seed 1), PCA and V3 stay frozen, as in task 7. No new attack is run: the augmentation rows are the saved ones.
# Check: seed 1 must reproduce the saved V2_r2 and RSE_r2 (scores and thresholds) exactly.
# Outputs: data\final\models\V2_r2_s<seed>.json, V2_r2_s<seed>_info.json, RSE_r2_s<seed>\ (spec.json, meta.joblib),
# refit_check.json. Refuses to overwrite.
import json
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task07')
from final.common import MODELS, RSE_DATA, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def make_lr(seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, random_state=seed))


def fit_meta(F, y, groups, seed):
    # src\rse\views.fit_meta with the LR seed as a parameter (folds: random_state 1, as task 7)
    from sklearn.model_selection import StratifiedGroupKFold
    from rse.views import best_threshold
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, te in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=1).split(F, y, groups):
        m = make_lr(seed)
        m.fit(F[tr], y[tr])
        oof[te] = m.predict_proba(F[te])[:, 1]
    thr, f1 = best_threshold(y, oof)
    m = make_lr(seed)
    m.fit(F, y)
    return m, thr, f1


def main():
    import joblib
    import xgboost as xgb
    from build_round import load_final_rows
    from rse.rows import base, score_rows
    from rse.views import FEATS_ALL, V2_PARAMS, best_threshold, meta_frame
    outs = [os.path.join(MODELS, f) for s in (2, 3) for f in (f'V2_r2_s{s}.json', f'RSE_r2_s{s}')]
    refuse_if_exists(*outs, os.path.join(MODELS, 'refit_check.json'))
    os.makedirs(MODELS, exist_ok=True)
    c = base()
    pca = joblib.load(os.path.join(RSE_DATA, 'models', 'pca.joblib'))
    fit, val = c['split'] == 'fit', c['split'] == 'val'
    fa, va = [], []
    for k in (1, 2):
        for run, dst in ((f'r{k}_v2_fit', fa), (f'r{k}_rse_fit', fa), (f'r{k}_v2_val', va), (f'r{k}_rse_val', va)):
            dst.append(load_final_rows(run))
    Xa = np.vstack([f['X'] for f in fa])
    Xf = np.vstack([c['X'][fit], Xa])
    yf = np.concatenate([c['y'][fit].astype('int64'), np.ones(len(Xa), dtype='int64')])
    spw = float((yf == 0).sum()) / float((yf == 1).sum())
    Va = {k: np.concatenate([f[k] for f in va]) for k in ('sgnn_prob', 'group')}
    Va.update({k: np.vstack([f[k] for f in va]) for k in ('emb', 'v3', 'X')})
    y = np.concatenate([c['y'][val].astype('int64'), np.ones(len(Va['X']), dtype='int64')])
    groups = np.concatenate([c['address'][val], Va['group']])
    print(f'V2 fit rows {len(yf)} (augmented {len(Xa)}), scale_pos_weight {spw:.6f}; meta rows {len(y)} '
          f'(augmented {len(Va["X"])})', flush=True)
    check = {}
    for s in (1, 2, 3):
        v2 = xgb.XGBClassifier(**{**V2_PARAMS, 'random_state': s}, scale_pos_weight=spw)
        v2.fit(Xf, yf)
        b = v2.get_booster()
        pv = b.inplace_predict(c['X'][val]).astype(np.float64)
        thr2, f1v = best_threshold(c['y'][val].astype('int64'), pv)
        F0 = meta_frame(c['sgnn_prob'][val], c['emb'][val], pca, pv, c['v3_max'][val], c['v3_mean'][val])
        Fa = meta_frame(Va['sgnn_prob'], Va['emb'], pca, b.inplace_predict(Va['X']).astype(np.float64), Va['v3'][:, 0],
                        Va['v3'][:, 1])
        Fm = pd.concat([F0, Fa], ignore_index=True)[FEATS_ALL].values
        m, thr, f1 = fit_meta(Fm, y, groups, s)
        info = {'seed': s, 'threshold': thr2, 'clean_val_F1': f1v, 'scale_pos_weight': spw,
                'fit_rows_clean': int(fit.sum()), 'fit_rows_augmented': len(Xa)}
        print(f'seed {s}: V2 thr {thr2:.6f} clean val F1 {f1v:.4f}; RSE thr {thr:.6f} OOF F1 {f1:.4f}', flush=True)
        if s == 1:
            # reproduction check against the saved task-7 models on every labelled row
            s2, t2 = score_rows('v2:V2_r2.json', c)
            p2 = b.inplace_predict(c['X']).astype(np.float64)
            sr, tr = score_rows('rse:RSE_r2', c)
            Fall = meta_frame(c['sgnn_prob'], c['emb'], pca, p2, c['v3_max'], c['v3_mean'])[FEATS_ALL].values
            check = {'V2_max_abs_diff': float(np.abs(p2 - s2).max()), 'V2_threshold_diff': thr2 - t2,
                     'RSE_max_abs_diff': float(np.abs(m.predict_proba(Fall)[:, 1] - sr).max()),
                     'RSE_threshold_diff': thr - tr}
            print('seed-1 reproduction:', check, flush=True)
            continue
        v2.save_model(os.path.join(MODELS, f'V2_r2_s{s}.json'))
        json.dump(info, open(os.path.join(MODELS, f'V2_r2_s{s}_info.json'), 'w'), indent=1)
        d = os.path.join(MODELS, f'RSE_r2_s{s}')
        os.makedirs(d)
        joblib.dump(m, os.path.join(d, 'meta.joblib'))
        json.dump({'name': f'RSE_r2_s{s}', 'feats': list(FEATS_ALL), 'kind': 'lr', 'threshold': thr,
                   'v2_file': f'V2_r2_s{s}.json', 'seed': s, 'val_oof_F1': f1,
                   'lr_coef_standardised': dict(zip(FEATS_ALL, m.steps[-1][1].coef_[0].tolist()))},
                  open(os.path.join(d, 'spec.json'), 'w'), indent=1)
    json.dump(check, open(os.path.join(MODELS, 'refit_check.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()

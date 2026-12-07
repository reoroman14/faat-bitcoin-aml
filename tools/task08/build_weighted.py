# -*- coding: utf-8 -*-
# Task 8, step 4: rebuild the task-7 round-1 augmentation with sample weight w on the attacked rows.
# The saved round-1 attacked rows are reused (data\rse\attacks\r1_v2_fit, r1_rse_fit -> V2 training; r1_v2_val,
# r1_rse_val -> meta-learner; the same selection as tools\task07\build_round.load_final_rows: final rows of every
# attack with >= 1 applied operation, label illicit). Nothing is regenerated. For each w:
#   V2_w{w}.json  cost-sensitive XGBoost (task-5/7 settings, seed 1) on clean P2 fit rows (weight 1) + attacked rows
#                 (weight w); scale_pos_weight = licit / (clean illicit + w x attacked); own threshold = F1-optimal on
#                 the clean validation rows
#   RSE_w{w}\     LR meta-learner on clean validation rows (weight 1) + attacked validation rows (weight w), meta
#                 features with V2_w{w}; threshold from weighted grouped 5-fold OOF predictions (src\robust\augment)
# Validation-only diagnostics per w: V2 clean-validation F1; OOF precision / recall / F1 / FPR on the CLEAN
# validation rows at the RSE threshold (as tools\task07\valcheck_clean_val_oof.py).
# For w = 1 the models must equal the task-7 RSE_r1 / V2_r1 (checked and printed).
# Usage: python build_weighted.py 0.1,0.25,0.5,1.0
# Outputs: data\robust\models\V2_w*.json, V2_w*_info.json, RSE_w*\, data\robust\eval\weights_validation.csv.
import json
import os
import sys
import time

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task07')
from robust.common import EVAL, MODELS, RSE_DATA, SEED, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def wname(w):
    return f'w{w:g}'


def main():
    ws = [float(x) for x in sys.argv[1].split(',')]
    out_csv = os.path.join(EVAL, 'weights_validation.csv')
    outs = [out_csv]
    for w in ws:
        outs += [os.path.join(MODELS, f'V2_{wname(w)}.json'), os.path.join(MODELS, f'V2_{wname(w)}_info.json'),
                 os.path.join(MODELS, f'RSE_{wname(w)}')]
    refuse_if_exists(*outs)
    os.makedirs(MODELS, exist_ok=True)
    os.makedirs(EVAL, exist_ok=True)
    import joblib
    import xgboost as xgb
    from build_round import load_final_rows
    from rse.rows import base
    from rse.views import FEATS_ALL, V2_PARAMS, best_threshold, meta_frame, load_booster
    from robust.augment import fit_meta_weighted
    t0 = time.time()
    c = base()
    pca = joblib.load(os.path.join(RSE_DATA, 'models', 'pca.joblib'))
    fit, val = c['split'] == 'fit', c['split'] == 'val'
    fitaug = [load_final_rows(r) for r in ('r1_v2_fit', 'r1_rse_fit')]
    valaug = [load_final_rows(r) for r in ('r1_v2_val', 'r1_rse_val')]
    Xa = np.vstack([f['X'] for f in fitaug])
    Va = {'X': np.vstack([f['X'] for f in valaug]), 'emb': np.vstack([f['emb'] for f in valaug]),
          'v3': np.vstack([f['v3'] for f in valaug]), 'sgnn_prob': np.concatenate([f['sgnn_prob'] for f in valaug]),
          'group': np.concatenate([f['group'] for f in valaug])}
    print(f'round-1 rows: V2 {len(Xa):,}, meta {len(Va["X"]):,} ({time.time()-t0:.0f}s)', flush=True)
    Xf = np.vstack([c['X'][fit], Xa])
    yf = np.concatenate([c['y'][fit].astype(int), np.ones(len(Xa), dtype=int)])
    yv = c['y'][val].astype(int)
    recs = []
    for w in ws:
        sw = np.concatenate([np.ones(int(fit.sum())), np.full(len(Xa), w)])
        spw = float(sw[yf == 0].sum() / sw[yf == 1].sum())
        v2 = xgb.XGBClassifier(**V2_PARAMS, scale_pos_weight=spw)
        v2.fit(Xf, yf, sample_weight=sw)
        f2 = os.path.join(MODELS, f'V2_{wname(w)}.json')
        v2.save_model(f2)
        b = v2.get_booster()
        pv = b.inplace_predict(c['X'][val]).astype(np.float64)
        thr2, f1v = best_threshold(yv, pv)
        info = {'w': w, 'fit_rows_clean': int(fit.sum()), 'fit_rows_augmented': int(len(Xa)),
                'scale_pos_weight': spw, 'threshold': thr2, 'clean_val_F1': f1v, 'seed': SEED}
        with open(os.path.join(MODELS, f'V2_{wname(w)}_info.json'), 'w', encoding='utf-8') as fh:
            json.dump(info, fh, indent=1)
        F0 = meta_frame(c['sgnn_prob'][val], c['emb'][val], pca, pv, c['v3_max'][val], c['v3_mean'][val])
        Fa = meta_frame(Va['sgnn_prob'], Va['emb'], pca, b.inplace_predict(Va['X']).astype(np.float64),
                        Va['v3'][:, 0], Va['v3'][:, 1])
        F = pd.concat([F0, Fa], ignore_index=True)
        y = np.concatenate([yv, np.ones(len(Fa), dtype=int)])
        groups = np.concatenate([c['address'][val], Va['group']])
        mw = np.concatenate([np.ones(len(F0)), np.full(len(Fa), w)])
        m, thr, oof, f1 = fit_meta_weighted(F[FEATS_ALL].values, y, groups, mw)
        d = os.path.join(MODELS, f'RSE_{wname(w)}')
        os.makedirs(d)
        joblib.dump(m, os.path.join(d, 'meta.joblib'))
        spec = {'name': f'RSE_{wname(w)}', 'feats': FEATS_ALL, 'kind': 'lr', 'threshold': thr,
                'v2_file': f'V2_{wname(w)}.json', 'w': w, 'augmentation': 'task-7 round 1, attacked rows weight w',
                'val_rows_clean': int(val.sum()), 'val_rows_augmented': int(len(Fa)), 'val_oof_F1_weighted': f1,
                'lr_coef_standardised': dict(zip(FEATS_ALL, m.steps[-1][1].coef_[0].tolist()))}
        with open(os.path.join(d, 'spec.json'), 'w', encoding='utf-8') as fh:
            json.dump(spec, fh, indent=1, default=float)
        o = oof[:len(yv)] >= thr
        tp, fp = int((o & (yv == 1)).sum()), int((o & (yv == 0)).sum())
        fn = int((~o & (yv == 1)).sum())
        insample = m.predict_proba(F0.values)[:, 1] >= thr
        rec = {'w': w, 'V2_scale_pos_weight': spw, 'V2_threshold': thr2, 'V2_clean_val_F1': f1v,
               'RSE_threshold': thr, 'RSE_oof_F1_weighted_all_val_rows': f1,
               'clean_val_oof_precision': tp / max(tp + fp, 1), 'clean_val_oof_recall': tp / max(tp + fn, 1),
               'clean_val_oof_F1': 2 * tp / max(2 * tp + fp + fn, 1), 'clean_val_oof_FPR': fp / int((yv == 0).sum()),
               'clean_val_insample_F1': float(2 * (insample & (yv == 1)).sum() /
                                              (insample.sum() + (yv == 1).sum())),
               'clean_val_insample_FPR': float((insample & (yv == 0)).sum() / (yv == 0).sum())}
        if w == 1.0:
            # identity check with the task-7 round-1 models
            r1 = load_booster(os.path.join(RSE_DATA, 'models', 'V2_r1.json'), 16)
            dv = float(np.abs(r1.inplace_predict(c['X'][val]) - pv).max())
            from rse.rse_model import load_rse
            rr = load_rse('RSE_r1', 16)
            dm = float(np.abs(rr.predict(F0) - m.predict_proba(F0[FEATS_ALL].values)[:, 1]).max())
            rec.update({'max_diff_V2_vs_V2_r1_val': dv, 'max_diff_meta_vs_RSE_r1_val': dm,
                        'threshold_RSE_r1': rr.threshold})
        recs.append(rec)
        print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rec.items()},
              f'({time.time()-t0:.0f}s)', flush=True)
    pd.DataFrame(recs).to_csv(out_csv, index=False)


if __name__ == '__main__':
    main()

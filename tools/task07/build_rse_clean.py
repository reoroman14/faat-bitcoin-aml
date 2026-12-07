# -*- coding: utf-8 -*-
# Task 7, step 2a: the clean RSE (no augmentation; the ablation "without augmentation") and its XGBoost-meta variant.
#  - PCA (16 components, sklearn PCA, svd_solver='full') of the 64-d SGNN embedding, fitted on the clean P2 FIT rows
#    (train steps 1-30) only; explained variance reported.
#  - base components of every labelled P2 row (fit/val/test): SGNN probability, 16 PCA components, V3 max/mean
#    -> data\rse\base_components.npz (the V2 score is added per V2 version from the 237-feature rows).
#  - meta-learner on the clean validation rows (steps 31-34): logistic regression (standardised), threshold from 5-fold
#    out-of-fold predictions (StratifiedGroupKFold by address, seed 1), refitted on all validation rows ->
#    data\rse\models\RSE_clean\ ; variant with a small XGBoost meta-learner -> data\rse\models\RSE_clean_xgbmeta\.
# Test rows are not used here. Refuses to overwrite.
import json
import os
import sys
import time

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from rse.common import RSE_DATA, SEED, refuse_if_exists  # noqa: E402

import joblib  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

MOD = os.path.join(RSE_DATA, 'models')


def main():
    refuse_if_exists(os.path.join(MOD, 'pca.joblib'), os.path.join(RSE_DATA, 'base_components.npz'),
                     os.path.join(MOD, 'RSE_clean'), os.path.join(MOD, 'RSE_clean_xgbmeta'))
    from attack.data import load_tree_data
    from rse.views import FEATS_ALL, fit_meta, load_booster, meta_frame
    from rse.rse_model import save_rse
    t0 = time.time()
    base = np.load(os.path.join(RSE_DATA, 'v1', 'base_sgnn.npz'))
    rows = np.load(os.path.join(RSE_DATA, 'p2_rows.npz'))
    v3 = np.load(os.path.join(RSE_DATA, 'v3', 'addr_v3.npz'))
    split, node = rows['split'], rows['node']
    use = split != ''
    emb = base['emb'][node].astype(np.float64)
    pca = PCA(n_components=16, svd_solver='full', random_state=SEED)
    pca.fit(emb[split == 'fit'])
    ev = pca.explained_variance_ratio_
    joblib.dump(pca, os.path.join(MOD, 'pca.joblib'))
    print(f'PCA on {int((split == "fit").sum()):,} fit rows: explained variance ratio {np.round(ev, 4).tolist()}; '
          f'total {ev.sum():.4f}', flush=True)
    pcs = pca.transform(emb)
    comp = {'tree_index': rows['tree_index'][use], 'node': node[use], 'split': split[use], 'y': rows['y'][use],
            'step': rows['step'][use], 'address': rows['address'][use],
            'sgnn_prob': base['prob'][node][use].astype(np.float64), 'pcs': pcs[use],
            'emb': base['emb'][node][use], 'v3_max': v3['v3_max'][node][use], 'v3_mean': v3['v3_mean'][node][use]}
    np.savez(os.path.join(RSE_DATA, 'base_components.npz'), **comp)
    # V2 score (clean V2_r0) of every row
    X = load_tree_data()['X'][comp['tree_index']]
    v2b = load_booster(os.path.join(MOD, 'V2_r0.json'), 16)
    v2 = v2b.inplace_predict(X).astype(np.float64)
    F = meta_frame(comp['sgnn_prob'], comp['emb'], pca, v2, comp['v3_max'], comp['v3_mean'])
    val = comp['split'] == 'val'
    yv = comp['y'][val].astype(int)
    info = {'pca_explained_variance_ratio': ev.tolist(), 'pca_total': float(ev.sum()), 'pca_fit_rows':
            int((split == 'fit').sum()), 'seed': SEED}
    for name, kind in (('RSE_clean', 'lr'), ('RSE_clean_xgbmeta', 'xgb')):
        m, thr, oof, f1 = fit_meta(F[FEATS_ALL].values[val], yv, comp['address'][val], kind)
        save_rse(name, FEATS_ALL, kind, thr, m, 'V2_r0.json',
                 {'val_rows': int(val.sum()), 'val_oof_F1': f1, 'augmentation': 'none'})
        info[name] = {'threshold': thr, 'val_oof_F1': f1}
        if kind == 'lr':
            lr = m.steps[-1][1]
            info[name]['lr_coef_standardised'] = dict(zip(FEATS_ALL, lr.coef_[0].tolist()))
        print(f'{name}: threshold {thr:.4f}, validation OOF F1 {f1:.4f} ({time.time()-t0:.0f}s)', flush=True)
    with open(os.path.join(MOD, 'rse_clean_info.json'), 'w', encoding='utf-8') as f:
        json.dump(info, f, indent=1)
    print('done', flush=True)


if __name__ == '__main__':
    main()

# -*- coding: utf-8 -*-
# Task 7, step 2b: feasibility-aware adversarial augmentation, refit after round r (r = 1 or 2).
# Augmentation data = the FINAL attacked rows (the attacked address and every new attacker address, label illicit) of
# every attack of rounds 1..r that applied at least one operation (iterations >= 1), from the runs
#   r<k>_v2_fit, r<k>_rse_fit  (train-step attacks)       -> added to V2's training rows
#   r<k>_v2_val, r<k>_rse_val  (validation-step attacks)  -> added to the meta-learner's rows
# V2_r<r>: cost-sensitive XGBoost (task-5 settings) refitted on the clean P2 fit rows + the train-step augmentation
#   rows; scale_pos_weight = licit/illicit ratio of that augmented training set (the definition of the cost-sensitive
#   model); its own threshold = the F1-optimal threshold on the CLEAN validation rows (used only when V2 is attacked
#   on its own).
# RSE_r<r>: meta-learner refitted on the clean validation rows + the validation-step augmentation rows, with
#   their meta features (SGNN probability and embedding PCA and V3 max/mean recorded by the attack; the V2 score
#   recomputed with V2_r<r>); threshold from 5-fold out-of-fold predictions grouped by original address (an attacked
#   row stays in the fold of its clean row). Also RSE_r<r>_xgbmeta (XGBoost meta-learner variant).
# After round 2 (--ablations): the ablation meta-learners on the same round-2 data without V1, without V2, without V3.
# Usage: python build_round.py <r> [--ablations]
# Outputs: data\rse\models\V2_r<r>.json, V2_r<r>_info.json, RSE_r<r>\, RSE_r<r>_xgbmeta\ (+ ablations),
#          data\rse\augment\round<r>_counts.csv. Refuses to overwrite.
import json
import os
import sys
import time

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from rse.common import RSE_DATA, SEED, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

MOD = os.path.join(RSE_DATA, 'models')
ATT = os.path.join(RSE_DATA, 'attacks')
AUG = os.path.join(RSE_DATA, 'augment')


def load_final_rows(run):
    # final rows (role >= 0) of the attacks with >= 1 applied operation: X (237), components, original address
    d = os.path.join(ATT, run)
    a = pd.read_csv(os.path.join(d, 'attacks.csv'))
    rz = np.load(os.path.join(d, 'rows.npz'))
    cz = np.load(os.path.join(d, 'comps.npz'))
    assert (rz['attack_id'] == cz['attack_id']).all() and (rz['role'] == cz['role']).all()
    keep_ids = set(a.loc[a.iterations >= 1, 'attack_id'])
    m = (rz['role'] >= 0) & np.isin(rz['attack_id'], list(keep_ids))
    addr = a.set_index('attack_id')['address']
    return {'X': rz['X'][m], 'sgnn_prob': cz['sgnn_prob'][m], 'emb': cz['emb'][m].astype(np.float64),
            'v3': cz['v3'][m], 'group': addr.loc[rz['attack_id'][m]].values, 'attack_id': rz['attack_id'][m],
            'n_attacks': len(a), 'n_attacks_used': len(keep_ids), 'n_success': int(a.success.sum())}


def main():
    r = int(sys.argv[1])
    ablations = '--ablations' in sys.argv[2:]
    names = [f'V2_r{r}.json', f'V2_r{r}_info.json', f'RSE_r{r}', f'RSE_r{r}_xgbmeta']
    if ablations:
        names += [f'RSE_r{r}_noV1', f'RSE_r{r}_noV2', f'RSE_r{r}_noV3']
    refuse_if_exists(*[os.path.join(MOD, n) for n in names], os.path.join(AUG, f'round{r}_counts.csv'))
    os.makedirs(AUG, exist_ok=True)
    from rse.views import FEATS_ALL, fit_meta, train_v2, best_threshold, meta_frame, feats_without
    from rse.rows import base
    from rse.rse_model import save_rse
    import joblib
    t0 = time.time()
    c = base()
    pca = joblib.load(os.path.join(MOD, 'pca.joblib'))
    fit, val = c['split'] == 'fit', c['split'] == 'val'
    counts, fitaug, valaug = [], [], []
    for k in range(1, r + 1):
        for run, kind in ((f'r{k}_v2_fit', 'fit'), (f'r{k}_rse_fit', 'fit'), (f'r{k}_v2_val', 'val'),
                          (f'r{k}_rse_val', 'val')):
            f = load_final_rows(run)
            counts.append({'round': k, 'run': run, 'used_for': 'V2 training' if kind == 'fit' else 'meta-learner',
                           'attacks': f['n_attacks'], 'successful': f['n_success'],
                           'attacks_with_ops': f['n_attacks_used'], 'rows_added': len(f['X'])})
            (fitaug if kind == 'fit' else valaug).append(f)
    counts = pd.DataFrame(counts)
    print(counts.to_string(index=False), flush=True)
    # ---------------------------------------------------------------- V2 refit
    Xa = np.vstack([f['X'] for f in fitaug])
    Xf = np.vstack([c['X'][fit], Xa])
    yf = np.concatenate([c['y'][fit].astype(int), np.ones(len(Xa), dtype=int)])
    spw = float((yf == 0).sum()) / float((yf == 1).sum())
    import xgboost as xgb
    from rse.views import V2_PARAMS
    v2 = xgb.XGBClassifier(**V2_PARAMS, scale_pos_weight=spw)
    v2.fit(Xf, yf)
    v2.save_model(os.path.join(MOD, f'V2_r{r}.json'))
    b = v2.get_booster()
    pv = b.inplace_predict(c['X'][val]).astype(np.float64)
    thr2, f1v = best_threshold(c['y'][val].astype(int), pv)
    info = {'round': r, 'fit_rows_clean': int(fit.sum()), 'fit_rows_augmented': int(len(Xa)),
            'scale_pos_weight': spw, 'threshold': thr2, 'clean_val_F1': f1v, 'seed': SEED}
    with open(os.path.join(MOD, f'V2_r{r}_info.json'), 'w', encoding='utf-8') as fh:
        json.dump(info, fh, indent=1)
    print(f'V2_r{r}: {info} ({time.time()-t0:.0f}s)', flush=True)
    # ---------------------------------------------------------------- meta refit
    F0 = meta_frame(c['sgnn_prob'][val], c['emb'][val], pca, pv, c['v3_max'][val], c['v3_mean'][val])
    Va = {k: np.concatenate([f[k] for f in valaug]) for k in ('sgnn_prob', 'group')}
    Va['emb'] = np.vstack([f['emb'] for f in valaug])
    Va['v3'] = np.vstack([f['v3'] for f in valaug])
    Va['X'] = np.vstack([f['X'] for f in valaug])
    assert np.isfinite(Va['sgnn_prob']).all() and np.isfinite(Va['v3']).all()
    Fa = meta_frame(Va['sgnn_prob'], Va['emb'], pca, b.inplace_predict(Va['X']).astype(np.float64),
                    Va['v3'][:, 0], Va['v3'][:, 1])
    F = pd.concat([F0, Fa], ignore_index=True)
    y = np.concatenate([c['y'][val].astype(int), np.ones(len(Fa), dtype=int)])
    groups = np.concatenate([c['address'][val], Va['group']])
    variants = [(f'RSE_r{r}', FEATS_ALL, 'lr'), (f'RSE_r{r}_xgbmeta', FEATS_ALL, 'xgb')]
    if ablations:
        variants += [(f'RSE_r{r}_noV1', feats_without(['V1']), 'lr'), (f'RSE_r{r}_noV2', feats_without(['V2']), 'lr'),
                     (f'RSE_r{r}_noV3', feats_without(['V3']), 'lr')]
    res = {}
    for name, feats, kind in variants:
        m, thr, oof, f1 = fit_meta(F[feats].values, y, groups, kind)
        save_rse(name, feats, kind, thr, m, f'V2_r{r}.json',
                 {'round': r, 'val_rows_clean': int(val.sum()), 'val_rows_augmented': int(len(Fa)),
                  'val_oof_F1': f1, 'augmentation': f'rounds 1..{r}'})
        res[name] = {'threshold': thr, 'val_oof_F1': f1}
        if kind == 'lr':
            res[name]['lr_coef_standardised'] = dict(zip(feats, m.steps[-1][1].coef_[0].tolist()))
        print(f'{name}: threshold {thr:.4f}, OOF F1 (clean+attacked validation rows) {f1:.4f} '
              f'({time.time()-t0:.0f}s)', flush=True)
    counts.to_csv(os.path.join(AUG, f'round{r}_counts.csv'), index=False)
    with open(os.path.join(AUG, f'round{r}_info.json'), 'w', encoding='utf-8') as fh:
        json.dump({'V2': info, 'meta': res}, fh, indent=1)
    print('done', flush=True)


if __name__ == '__main__':
    main()

# -*- coding: utf-8 -*-
# Task 10, steps 7 and 9a: V2-type models (data\review\models\<name>.json and <name>_info.json; refuses to overwrite).
#   python train_v2.py addr0       V2A_r0: cost-sensitive XGBoost on the 55 causal address features only; the task-4 search of
#       CS-XGB (tools\task04\tree_baselines: max_depth {4, 8} x learning_rate {0.05, 0.1}, 400 trees, subsample and colsample
#       0.8, hist, seed 1, scale_pos_weight = licit / illicit of the fit rows; best validation F1 at the validation-optimal
#       threshold)
#   python train_v2.py addr <r>    V2A_r<r>: FAAT round r as tools\task07\build_round (V2 part): clean fit rows + the final rows
#       (role >= 0) of every attack with at least one operation of rounds 1..r (runs a<k>_fit, attacks on V2A_r<k-1>, K = 5 and
#       10), labelled illicit, weight 1, scale_pos_weight recomputed, threshold = F1 optimum on the clean validation rows
#   python train_v2.py fs <r>      V2FS_r<r>: the same, 237 features, with feature-space (unconstrained) attack rows instead:
#       exactly the number of rows FAAT added to V2 in each round (72,909 and 18,873). The distinct rows of the greedy paths
#       of run u<k>_fit (attacks on V2_r0 / V2FS_r1) are used as follows: all last rows of the paths first, then other path
#       rows drawn without replacement, then, if still too few, last rows drawn with replacement (RandomState(1))
import itertools
import json
import os
import sys
import time

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from review.common import ATTACKS, MODELS, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FAAT_ROWS = {1: 72909, 2: 18873}


def faat_rows(run):
    # as tools\task07\build_round.load_final_rows
    d = os.path.join(ATTACKS, run)
    a = pd.read_csv(os.path.join(d, 'attacks.csv'))
    z = np.load(os.path.join(d, 'rows.npz'))
    keep = a.loc[a.iterations >= 1, 'attack_id'].values
    m = (z['role'] >= 0) & np.isin(z['attack_id'], keep)
    return z['X'][m], {'run': run, 'attacks': len(a), 'successful': int(a.success.sum()), 'attacks_with_ops': len(keep),
                       'rows_added': int(m.sum())}


def fs_rows(run, n):
    z = np.load(os.path.join(ATTACKS, run, 'rows.npz'))
    rng = np.random.RandomState(1)
    last, oth = np.where(z['last'])[0], np.where(~z['last'])[0]
    last = last if len(last) <= n else np.sort(rng.choice(last, n, replace=False))
    k = min(len(oth), n - len(last))
    pick = np.concatenate([last, np.sort(rng.choice(oth, k, replace=False))])
    rep = n - len(pick)
    if rep:
        pick = np.concatenate([pick, rng.choice(last, rep)])
    return z['X'][pick], {'run': run, 'last_rows': len(last), 'other_path_rows': int(k), 'repeated_last_rows': int(rep),
                          'rows_added': len(pick)}


def main():
    mode = sys.argv[1]
    r = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    name = {'addr0': 'V2A_r0', 'addr': f'V2A_r{r}', 'fs': f'V2FS_r{r}'}[mode]
    out, inf = os.path.join(MODELS, name + '.json'), os.path.join(MODELS, name + '_info.json')
    refuse_if_exists(out, inf)
    import xgboost as xgb
    from rse.rows import base
    from rse.views import V2_PARAMS, best_threshold
    t0 = time.time()
    c = base()
    nf = 237 if mode == 'fs' else 55
    fit, val = c['split'] == 'fit', c['split'] == 'val'
    Xf, yf = c['X'][fit][:, :nf], c['y'][fit].astype(int)
    Xv, yv = c['X'][val][:, :nf], c['y'][val].astype(int)
    info = {'name': name, 'features': nf, 'seed': 1, 'fit_rows_clean': len(yf)}
    if mode == 'addr0':
        spw = float((yf == 0).sum()) / float((yf == 1).sum())
        best, grid = None, []
        for d, lr in itertools.product([4, 8], [0.05, 0.1]):
            m = xgb.XGBClassifier(**{**V2_PARAMS, 'max_depth': d, 'learning_rate': lr}, scale_pos_weight=spw)
            m.fit(Xf, yf)
            thr, f1 = best_threshold(yv, m.predict_proba(Xv)[:, 1])
            grid.append({'max_depth': d, 'learning_rate': lr, 'val_F1': f1, 'threshold': thr})
            if best is None or f1 > best[0]:
                best = (f1, {'max_depth': d, 'learning_rate': lr}, m)
        params, model = best[1], best[2]
        info.update({'grid': grid, 'params': params})
    else:
        if mode == 'addr':
            params = json.load(open(os.path.join(MODELS, 'V2A_r0_info.json'), encoding='utf-8'))['params']
            aug = [faat_rows(f'a{k}_fit') for k in range(1, r + 1)]
        else:
            params = {}
            aug = [fs_rows(f'u{k}_fit', FAAT_ROWS[k]) for k in range(1, r + 1)]
        Xa = np.vstack([x[:, :nf] for x, _ in aug])
        X, y = np.vstack([Xf, Xa]), np.concatenate([yf, np.ones(len(Xa), dtype=int)])
        spw = float((y == 0).sum()) / float((y == 1).sum())
        model = xgb.XGBClassifier(**{**V2_PARAMS, **params}, scale_pos_weight=spw)
        model.fit(X, y)
        info.update({'round': r, 'params': params, 'augmentation': [i for _, i in aug], 'fit_rows_augmented': len(Xa)})
    model.save_model(out)
    pv = model.get_booster().inplace_predict(Xv.astype(np.float64)).astype(np.float64)
    thr, f1 = best_threshold(yv, pv)
    info.update({'scale_pos_weight': spw, 'threshold': thr, 'clean_val_F1': f1})
    json.dump(info, open(inf, 'w', encoding='utf-8'), indent=1)
    print(json.dumps(info, indent=1), f'{time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()

# -*- coding: utf-8 -*-
# Task 21, part A: FAAT with a licit ratio r = 0.10, 0.25, 0.50 (V2-FAAT-r0.10, -r0.25, -r0.50), P2 seeds 1-3 (and P3 seed 1 for part D).
# Each build is the task-20 V2-FAAT-bal recipe (tools\task20\train20.py), except the number of licit rows in each round.
#   python train21.py targets <split> 2 <variant> <seed>
#       illicit fit rows that the round-1 model of this build flags at its own threshold (task 7). Round 1 is shared with task 20: the
#       greedy attack on CS-XGBoost (P2: data\v20\attacks\p2_r1; P3: data\v19\attacks\p3_r1, both read only).
#       Output: data\v21\targets\<split>_r2_<variant>_s<seed>.csv
#   python train21.py licit <split> <r> <variant> <seed>
#       licit rows of round r = floor(ratio x illicit rows added in round r of this build), taken as the first rows, in their saved order,
#       of the task-20 licit augmentation of the same split, round and seed (data\v20\augment\<split>_r<r>_s<seed>, read only). That
#       augmentation is in a random step-stratified order (not grouped by step: rank j of n_t inside step t gets the key (j + u) / n_t),
#       so every prefix is close to proportional by step, and the smaller ratios use a subset of the task-20 draws. The rows of the last
#       address are cut to reach the number exactly, as in task 20. Check: rows and draws per step against the licit fit rows per step.
#       Output: data\v21\augment\<variant>_<split>_r<r>_s<seed>\ (draws.csv, rows.npz, strata.csv)
#   python train21.py fit <split> <r> <variant> <seed>
#       V2 round r: clean fit rows + the illicit rows of rounds 1..r of this build + its licit rows of rounds 1..r. Asserts licit rows
#       added = floor(ratio x illicit rows added) in each round. Hyperparameters, scale_pos_weight, own and validation-FPR thresholds as
#       task 20 (functions of tools\task20\train20.py, imported unchanged).
#       Output: data\v21\models\V2_<variant>_r<r>_s<seed>[_P3].json, _info.json
#   python train21.py reuse
#       check that V2-FAAT-solo and V2-FAAT-bal (ratio 0 and 1) are the files task 20 reported: scores of every labelled row recomputed from
#       the model files equal the task-20 score cache (data\v20\scores, read only) exactly. Output: data\v21\check_reuse.csv
# Refuses to overwrite.
import json
import os
import sys
import time

# XGBoost's row sampling depends on the number of threads: 16, as when the V2 models were trained
os.environ['OMP_NUM_THREADS'] = '16'
sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task21')
import t21  # noqa: E402
from t21 import (ATTACKS21, AUG20, AUG21, LV, MODELS21, REG, ROOT, SEEDS, TARGETS21, V20, V21, key_of, model_file, n_licit,  # noqa: E402
                 refuse_if_exists)
import train20 as T20  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def run_dir(split, r, variant, seed):
    if r == 1:
        return T20.run_dir(split, 1, variant, seed)
    return os.path.join(ATTACKS21, f'{split.lower()}_r2_{variant}_s{seed}')


def aug_dir(split, r, variant, seed):
    return os.path.join(AUG21, f'{variant}_{split.lower()}_r{r}_s{seed}')


def targets(split, r, variant, seed):
    from rse.rows import base
    from rse.views import load_booster
    from t19 import thresholds
    assert r == 2
    os.makedirs(TARGETS21, exist_ok=True)
    out = os.path.join(TARGETS21, f'{split.lower()}_r{r}_{variant}_s{seed}.csv')
    refuse_if_exists(out)
    c = base()
    k = key_of(variant, r - 1, seed, split)
    s = load_booster(REG[k][2], 16).inplace_predict(c['X']).astype(np.float64)
    th = thresholds(k)['own']
    m = T20.masks(c, split)['fit'] & (c['y'] == 1)
    f = m & (s >= th)
    df = pd.DataFrame({'step': c['step'][f].astype(int), 'address': c['address'][f], 'split': 'fit', 'tree_index': c['tree_index'][f],
                       'score': s[f]})
    df.to_csv(out, index=False)
    print(f'{split} round {r}: model {REG[k][0]} ({k}), own threshold {th:.6f}; illicit fit rows {int(m.sum())}, flagged {len(df)} -> {out}')


def licit(split, r, variant, seed):
    from rse.rows import base
    out = aug_dir(split, r, variant, seed)
    refuse_if_exists(out)
    t0 = time.time()
    x_ill, _ = T20.final_rows(run_dir(split, r, variant, seed))
    target = n_licit(variant, len(x_ill))
    src = os.path.join(AUG20, f'{split.lower()}_r{r}_s{seed}')
    d = pd.read_csv(os.path.join(src, 'draws.csv'))
    z = np.load(os.path.join(src, 'rows.npz'))
    # the task-20 rows are stored address by address in draw order: draw_id non-decreasing, roles 0, 1, ... inside a draw
    assert (np.diff(z['draw_id']) >= 0).all() and (np.diff(d['order']) > 0).all() and (d.draw_id.values == np.arange(len(d))).all()
    assert not (np.diff(d.step.values) >= 0).all(), 'task-20 augmentation is grouped by step'
    assert target <= len(z['X']), (target, len(z['X']))
    did, role, X = z['draw_id'][:target], z['role'][:target], z['X'][:target]
    used = np.bincount(did, minlength=len(d))
    keep = d.iloc[:int(did.max()) + 1].copy() if target else d.iloc[:0].copy()
    keep['rows_used_task20'] = keep['rows_used']
    keep['rows_used'] = used[:len(keep)]
    cut = int((keep.rows_used < keep.rows_used_task20).sum())
    os.makedirs(out)
    keep.to_csv(os.path.join(out, 'draws.csv'), index=False)
    np.savez_compressed(os.path.join(out, 'rows.npz'), draw_id=did, role=role, X=X)
    # stratification check: addresses (changed rows) and all rows per step against the licit fit rows per step
    c = base()
    m = T20.masks(c, split)['fit'] & (c['y'] == 0)
    fit_share = pd.Series(c['step'][m].astype(int)).value_counts(normalize=True).sort_index()
    st_draw = keep.step.values[did]
    a_share = keep[keep.rows_used > 0].step.value_counts(normalize=True).reindex(fit_share.index, fill_value=0)
    r_share = pd.Series(st_draw).value_counts(normalize=True).reindex(fit_share.index, fill_value=0)
    S = pd.DataFrame({'step': fit_share.index, 'licit_fit_share': fit_share.values, 'address_share': a_share.values, 'row_share': r_share.values})
    S.to_csv(os.path.join(out, 'strata.csv'), index=False)
    da, dr = float((S.address_share - S.licit_fit_share).abs().max()), float((S.row_share - S.licit_fit_share).abs().max())
    rec = {'split': split, 'round': r, 'variant': variant, 'seed': seed, 'illicit_rows_added': len(x_ill), 'licit_rows_target': target,
           'licit_rows': len(X), 'addresses_used': int((keep.rows_used > 0).sum()), 'addresses_with_rows_cut': cut,
           'changed_address_rows': int((role == 0).sum()), 'new_address_rows': int((role > 0).sum()), 'source': os.path.relpath(src, ROOT),
           'source_rows': int(len(z['X'])), 'max_abs_diff_address_share_vs_fit': da, 'max_abs_diff_row_share_vs_fit': dr,
           'seconds': time.time() - t0}
    with open(os.path.join(out, 'summary.json'), 'w', encoding='utf-8') as h:
        json.dump(rec, h, indent=1)
    assert len(X) == target
    print(json.dumps(rec))


def fit(split, r, variant, seed):
    import xgboost as xgb
    from rse.rows import base
    from rse.views import V2_PARAMS, best_threshold
    f = model_file(variant, r, seed, split)
    fi = os.path.splitext(f)[0] + '_info.json'
    refuse_if_exists(f, fi)
    os.makedirs(MODELS21, exist_ok=True)
    t0 = time.time()
    c = base()
    mk = T20.masks(c, split)
    parts_X, parts_y, rec = [c['X'][mk['fit']]], [c['y'][mk['fit']].astype(int)], []
    for k in range(1, r + 1):
        d = run_dir(split, k, variant, seed)
        x, a = T20.final_rows(d)
        parts_X.append(x)
        parts_y.append(np.ones(len(x), dtype=int))
        rr = {'round': k, 'run': os.path.relpath(d, ROOT), 'attacks': len(a), 'rows_attacked': int(a.tree_index.nunique()),
              'evaded_own_threshold': int((a.score_min < a.threshold).sum()), 'with_operations': int((a.iterations >= 1).sum()),
              'illicit_rows_added': len(x), 'new_address_rows_illicit': int(len(x) - (a.iterations >= 1).sum())}
        g = aug_dir(split, k, variant, seed)
        z = np.load(os.path.join(g, 'rows.npz'))
        dd = pd.read_csv(os.path.join(g, 'draws.csv'))
        parts_X.append(z['X'])
        parts_y.append(np.zeros(len(z['X']), dtype=int))
        rr.update({'licit_dir': os.path.relpath(g, ROOT), 'licit_rows_added': int(len(z['X'])), 'licit_addresses': int((dd.rows_used > 0).sum()),
                   'licit_changed_address_rows': int((z['role'] == 0).sum()), 'licit_new_address_rows': int((z['role'] > 0).sum())})
        # the ratio rule of task 21
        assert rr['licit_rows_added'] == n_licit(variant, rr['illicit_rows_added']), rr
        rec.append(rr)
    X, y = np.vstack(parts_X), np.concatenate(parts_y)
    spw = float((y == 0).sum()) / float((y == 1).sum())
    m = xgb.XGBClassifier(**{**V2_PARAMS, 'random_state': seed}, scale_pos_weight=spw)
    m.fit(X, y)
    m.save_model(f)
    yv = c['y'][mk['val']].astype(int)
    pv = m.get_booster().inplace_predict(c['X'][mk['val']]).astype(np.float64)
    own, f1 = best_threshold(yv, pv)
    thr, vfpr, vrec = T20.thresholds_for(own, pv, yv)
    inf = {'model': key_of(variant, r, seed, split), 'variant': variant, 'ratio': t21.RATIO_VALUE[variant], 'split': split, 'round': r,
           'seed': seed, 'fit_rows_clean': int(mk['fit'].sum()), 'training_rows': len(y), 'training_illicit': int(y.sum()),
           'scale_pos_weight': spw, 'threshold': own, 'clean_val_F1': f1, 'thresholds': thr, 'val_FPR': vfpr, 'val_recall': vrec,
           'rounds': rec, 'seconds': time.time() - t0, 'params': {**V2_PARAMS, 'random_state': seed}}
    with open(fi, 'w', encoding='utf-8') as h:
        json.dump(inf, h, indent=1, default=str)
    print(json.dumps(inf, default=str))


def reuse():
    from ev21 import base
    from t21 import load_model
    out = os.path.join(V21, 'check_reuse.csv')
    refuse_if_exists(out)
    os.makedirs(V21, exist_ok=True)
    X = base()['X']
    rec = []
    keys = [key_of(v, 2, s) for v in ('solo', 'bal') for s in SEEDS] + [key_of('bal', 2, 1, 'P3'), 'v2r2_p3', 'csxgb_p3', 'csxgb', 'v2r2']
    for k in keys:
        s = load_model(k, 16).score(X).astype(np.float64)
        f = os.path.join(V20, 'scores', f'{k}.npy')
        if not os.path.exists(f):
            rec.append({'model_key': k, 'model_file': os.path.relpath(REG[k][2], ROOT), 'task20_scores': 'not available (no cache)'})
            continue
        s20 = np.load(f)
        rec.append({'model_key': k, 'model_file': os.path.relpath(REG[k][2], ROOT), 'rows': len(s), 'max_abs_diff': float(np.abs(s - s20).max())})
    d = pd.DataFrame(rec)
    d.to_csv(out, index=False)
    print(d.to_string())
    assert (d.max_abs_diff.dropna() == 0).all()


if __name__ == '__main__':
    a = sys.argv
    cmd = a[1]
    if cmd == 'targets':
        targets(a[2], int(a[3]), a[4], int(a[5]))
    elif cmd == 'licit':
        licit(a[2], int(a[3]), a[4], int(a[5]))
    elif cmd == 'fit':
        fit(a[2], int(a[3]), a[4], int(a[5]))
    elif cmd == 'reuse':
        reuse()

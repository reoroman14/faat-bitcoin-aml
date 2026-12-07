# -*- coding: utf-8 -*-
# Task 7, step 1 (V2, V3) and the row tables.
#  V2: cost-sensitive XGBoost retrained on the clean P2 fit rows with the task-5 settings (src\rse\views); check: its
#      validation and test scores equal the task-5 model's saved scores (data\attacks\models\p2_scores.csv) and its
#      validation-optimal threshold equals the task-5 threshold.
#  V3: XGBoost on the 182 transaction features; trained on labelled transactions of steps 1-30, the setting chosen
#      by validation AUPRC (steps 31-34) from a 2-point grid (max_depth 4 or 6; 400 trees, learning rate 0.1,
#      subsample 0.8, colsample 0.8, hist, seed 1); transaction-level metrics on the test transactions (steps 35-49,
#      all and 35-42 / 43-49) at threshold 0.5 and AUPRC. Then the V3 score of every transaction and, for every
#      address node of every step, the max and mean over the address's distinct transactions of that step.
#  Row table: data\rse\p2_rows.npz maps every labelled tree row (P2 fit/val/test) to its node index in
#      data\rse\v1\base_sgnn.npz (checked: same step, row, address and label).
# Outputs: data\rse\models\V2_r0.json, V3.json, models_step1.json; data\rse\v3\tx_scores.npz, addr_v3.npz;
#          data\rse\p2_rows.npz. Refuses to overwrite.
import json
import os
import sys
import time

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from rse.common import RSE_DATA, TREE_SCORES, SEED, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xgboost as xgb  # noqa: E402
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score  # noqa: E402

MOD = os.path.join(RSE_DATA, 'models')
V3D = os.path.join(RSE_DATA, 'v3')
OUTS = [os.path.join(MOD, 'V2_r0.json'), os.path.join(MOD, 'V3.json'), os.path.join(MOD, 'models_step1.json'),
        os.path.join(V3D, 'tx_scores.npz'), os.path.join(V3D, 'addr_v3.npz'), os.path.join(RSE_DATA, 'p2_rows.npz')]


def main():
    refuse_if_exists(*OUTS)
    from attack.data import load_tree_data, p2_selectors, load_tx_features, load_edges
    from rse.views import train_v2, best_threshold
    os.makedirs(MOD, exist_ok=True)
    os.makedirs(V3D, exist_ok=True)
    t0 = time.time()
    info = {'seed': SEED}
    # ---------------------------------------------------------------- row table
    d = load_tree_data()
    sel = p2_selectors(d)
    base = np.load(os.path.join(RSE_DATA, 'v1', 'base_sgnn.npz'))
    bstep = base['step'].astype(int)
    off = np.concatenate([[0], np.cumsum(np.bincount(bstep, minlength=50)[1:])[:-1]])
    node = off[d['step'].astype(int) - 1] + d['row'].astype(int)
    assert (bstep[node] == d['step']).all() and (base['row'][node] == d['row']).all()
    assert (base['address'][node] == d['address']).all()
    assert ((base['y'][node] == 1).astype(int) == d['y']).all()
    split = np.full(len(node), '', dtype='<U5')
    for k in ('fit', 'val', 'test'):
        split[sel[k]] = k
    np.savez(os.path.join(RSE_DATA, 'p2_rows.npz'), tree_index=np.arange(len(node)), node=node, split=split,
             step=d['step'], row=d['row'], address=d['address'], y=d['y'])
    print(f'row table: {len(node):,} labelled rows; fit {sel["fit"].sum():,} val {sel["val"].sum():,} '
          f'test {sel["test"].sum():,}; node index checked', flush=True)
    # ---------------------------------------------------------------- V2
    X, y = d['X'], d['y'].astype(int)
    v2 = train_v2(X[sel['fit']], y[sel['fit']])
    pv = v2.predict_proba(X[sel['val']])[:, 1]
    pt = v2.predict_proba(X[sel['test']])[:, 1]
    thr, f1v = best_threshold(y[sel['val']], pv)
    ref = pd.read_csv(TREE_SCORES)
    rv = ref[ref.split == 'val'].set_index('tree_index').loc[np.where(sel['val'])[0], 'score_CS-XGB'].values
    rt = ref[ref.split == 'test'].set_index('tree_index').loc[np.where(sel['test'])[0], 'score_CS-XGB'].values
    with open(r'D:\BitcoinAML_SGNN\data\attacks\models\models.json', encoding='utf-8') as f:
        t5thr = json.load(f)['models']['CS-XGB']['threshold']
    info['V2_check'] = {'max_abs_diff_val': float(np.abs(pv.astype(np.float32) - rv.astype(np.float32)).max()),
                        'max_abs_diff_test': float(np.abs(pt.astype(np.float32) - rt.astype(np.float32)).max()),
                        'threshold': thr, 'task5_threshold': t5thr, 'threshold_equal': thr == t5thr,
                        'val_F1_at_threshold': f1v}
    v2.save_model(os.path.join(MOD, 'V2_r0.json'))
    print(f'V2: {info["V2_check"]} ({time.time()-t0:.0f}s)', flush=True)
    # ---------------------------------------------------------------- V3
    tf = load_tx_features()
    Xtx, cls, ts = tf['X'], tf['tx_class'].astype(int), tf['time_step'].astype(int)
    lab = cls != 3
    ytx = (cls == 1).astype(int)
    trn = lab & (ts <= 30)
    val = lab & (ts >= 31) & (ts <= 34)
    tst = lab & (ts >= 35)
    grid = []
    best = None
    for depth in (4, 6):
        m = xgb.XGBClassifier(n_estimators=400, max_depth=depth, learning_rate=0.1, subsample=0.8,
                              colsample_bytree=0.8, tree_method='hist', n_jobs=16, random_state=SEED,
                              eval_metric='logloss')
        m.fit(Xtx[trn], ytx[trn])
        ap = average_precision_score(ytx[val], m.predict_proba(Xtx[val])[:, 1])
        grid.append({'max_depth': depth, 'val_AUPRC': float(ap)})
        if best is None or ap > best[0]:
            best = (ap, depth, m)
    v3 = best[2]
    v3.save_model(os.path.join(MOD, 'V3.json'))
    s_all = v3.predict_proba(Xtx)[:, 1]
    v3m = {}
    for g, msk in (('test_all', tst), ('steps_35_42', tst & (ts <= 42)), ('steps_43_49', tst & (ts >= 43))):
        yy, ss = ytx[msk], s_all[msk]
        pr = (ss >= 0.5).astype(int)
        v3m[g] = {'tx': int(msk.sum()), 'illicit': int(yy.sum()), 'precision': precision_score(yy, pr),
                  'recall': recall_score(yy, pr), 'F1': f1_score(yy, pr), 'AUPRC': average_precision_score(yy, ss)}
    info['V3'] = {'train_tx': int(trn.sum()), 'train_illicit': int(ytx[trn].sum()), 'val_tx': int(val.sum()),
                  'grid': grid, 'chosen_max_depth': best[1], 'test_metrics_threshold_0.5': v3m}
    print(f'V3: {json.dumps(info["V3"])} ({time.time()-t0:.0f}s)', flush=True)
    np.savez(os.path.join(V3D, 'tx_scores.npz'), txId=tf['txId'], score=s_all)
    # per address node: max and mean over its distinct transactions in that step
    e = load_edges()[['address', 'txId', 'time_step']].drop_duplicates(['address', 'txId'])
    sc = pd.Series(s_all, index=tf['txId'])
    e['s'] = sc.loc[e['txId'].values].values
    agg = e.groupby(['address', 'time_step'])['s'].agg(['max', 'mean', 'size'])
    key = pd.MultiIndex.from_arrays([base['address'], bstep])
    a = agg.reindex(key)
    assert a['max'].notna().all(), 'a node without transactions'
    np.savez(os.path.join(V3D, 'addr_v3.npz'), step=bstep, row=base['row'], v3_max=a['max'].values,
             v3_mean=a['mean'].values, n_tx=a['size'].values)
    info['addr_v3'] = {'nodes': int(len(a)), 'mean_tx_per_node': float(a['size'].mean())}
    with open(os.path.join(MOD, 'models_step1.json'), 'w', encoding='utf-8') as f:
        json.dump(info, f, indent=1, default=float)
    print(f'addr V3: {info["addr_v3"]}; done ({time.time()-t0:.0f}s)', flush=True)


if __name__ == '__main__':
    main()

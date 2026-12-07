# -*- coding: utf-8 -*-
# Task 8, step 5: what RSE main relies on (diagnostic only, nothing is fitted or tuned).
# Groups of rows:
#   A  licit P2 test addresses flagged by RSE main (score >= 0.5311) with exactly 2 transactions (total_txs = causal
#      feature 5 = 2, the group of task 7 section 3)
#   B  attacked rows RSE main still catches: the rows (attacked address and new attacker addresses) of the returned
#      state of every K=10 S1/S2/S3 attack on RSE main (step 2) whose RSE score is >= the threshold
#   C  contrast: clean illicit P2 test rows flagged by RSE main
#   D  contrast: licit P2 test addresses with exactly 2 transactions NOT flagged by RSE main
# For each group: mean TreeSHAP contribution (xgboost pred_contribs, log-odds) of each of the 237 V2_r2 features,
# top 10 by mean contribution (signed; also mean |SHAP|); V2_r2's global total-gain top 10; the RSE main meta-level
# contributions (standardised LR: coefficient x standardised value) per meta feature.
# Features attacks change most: share of RSE main K=10 attacks (all strategies, at least one applied change) in which
# each of the 55 wallet features of the attacked address changed (initial vs returned row), compared with the task-5
# section-8 list.
# Outputs: data\robust\eval\shap_v2r2.csv, shap_top10.csv, meta_contrib.csv, changed_features.csv (no overwrite).
import json
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from robust.common import ATTACKS, EVAL, RSE_DATA, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TASK5_TOP = ['btc_transacted_total', 'btc_transacted_mean', 'btc_sent_mean', 'btc_sent_total', 'fees_as_share_mean',
             'fees_as_share_total', 'btc_transacted_median', 'fees_as_share_median', 'btc_sent_median',
             'fees_as_share_max', 'btc_sent_max', 'btc_transacted_max', 'btc_transacted_min', 'fees_total',
             'fees_mean']


def main():
    outs = [os.path.join(EVAL, f) for f in ('shap_v2r2.csv', 'shap_top10.csv', 'meta_contrib.csv',
                                            'changed_features.csv')]
    refuse_if_exists(*outs)
    import xgboost as xgb
    from features.address_features import FEATURE_NAMES
    from rse.rows import base
    from rse.rse_model import load_rse
    from rse.views import load_booster, FEATS_ALL
    names = list(FEATURE_NAMES) + ['tx_mean_' + c for c in
                                   np.load(os.path.join(os.path.dirname(RSE_DATA), 'attacks', 'cache',
                                                        'tx_features.npz'))['columns']]
    assert len(names) == 237
    c = base()
    rse = load_rse('RSE_r2', 16)
    thr = rse.threshold
    F = rse.frame(c['sgnn_prob'], c['emb'], rse.v2_score(c['X']), c['v3_max'], c['v3_mean'])
    s = rse.predict(F)
    test = c['split'] == 'test'
    y = c['y'].astype(int)
    two = c['X'][:, 5] == 2
    gA = test & (y == 0) & two & (s >= thr)
    gC = test & (y == 1) & (s >= thr)
    gD = test & (y == 0) & two & (s < thr)
    # group B from the step-2 RSE main K=10 runs
    XB, FB, nB = [], [], {}
    chg = []
    for S in ('S1', 'S2', 'S3'):
        d = os.path.join(ATTACKS, f'rse_main_{S}_K10')
        a = pd.read_csv(os.path.join(d, 'attacks.csv'))
        rz, cz = np.load(os.path.join(d, 'rows.npz')), np.load(os.path.join(d, 'comps.npz'))
        own = set(a.attack_id[a.flag_own])
        m = (rz['role'] >= 0) & np.isin(rz['attack_id'], list(own)) & (cz['score'] >= thr)
        XB.append(rz['X'][m])
        FB.append(rse.frame(cz['sgnn_prob'][m], cz['emb'][m].astype(np.float64), rse.v2_score(rz['X'][m]),
                            cz['v3'][m][:, 0], cz['v3'][m][:, 1]))
        nB[S] = int(m.sum())
        # changed wallet features of the attacked address (role -1 initial vs role 0 returned)
        used = set(a.attack_id[a.flag_own & (a.iterations >= 1)])
        ini = {int(i): x for i, r, x in zip(rz['attack_id'], rz['role'], rz['X']) if r == -1 and int(i) in used}
        fin = {int(i): x for i, r, x in zip(rz['attack_id'], rz['role'], rz['X']) if r == 0 and int(i) in used}
        for i in ini:
            chg.append(np.abs(fin[i][:55] - ini[i][:55]) > 1e-12 * np.maximum(1, np.abs(ini[i][:55])))
    XB = np.vstack(XB)
    FB = pd.concat(FB, ignore_index=True)
    print(f'groups: A {gA.sum()}, B {len(XB)} ({nB}), C {gC.sum()}, D {gD.sum()}', flush=True)
    b = load_booster(os.path.join(RSE_DATA, 'models', 'V2_r2.json'), 16)
    groups = {'A_licit_2tx_flagged': c['X'][gA], 'B_attacked_still_caught': XB,
              'C_illicit_flagged_clean': c['X'][gC], 'D_licit_2tx_not_flagged': c['X'][gD]}
    rows = []
    for g, X in groups.items():
        sh = b.predict(xgb.DMatrix(X), pred_contribs=True)
        for j, n in enumerate(names):
            rows.append({'group': g, 'feature': n, 'mean_shap': float(sh[:, j].mean()),
                         'mean_abs_shap': float(np.abs(sh[:, j]).mean()), 'mean_value': float(X[:, j].mean())})
        rows.append({'group': g, 'feature': '(bias)', 'mean_shap': float(sh[:, -1].mean()),
                     'mean_abs_shap': float(np.abs(sh[:, -1]).mean()), 'mean_value': np.nan})
    sh = pd.DataFrame(rows)
    sh.to_csv(outs[0], index=False)
    gain = b.get_score(importance_type='total_gain')
    gain = pd.Series({names[int(k[1:])]: v for k, v in gain.items()}).sort_values(ascending=False)
    top = []
    for g in groups:
        d = sh[(sh.group == g) & (sh.feature != '(bias)')].sort_values('mean_shap', ascending=False).head(10)
        for k, r in enumerate(d.itertuples(), 1):
            top.append({'list': g, 'rank': k, 'feature': r.feature, 'mean_shap': r.mean_shap,
                        'mean_abs_shap': r.mean_abs_shap, 'in_task5_changed_top15': r.feature in TASK5_TOP})
    for k, (n, v) in enumerate(gain.head(10).items(), 1):
        top.append({'list': 'V2_r2 total gain (global)', 'rank': k, 'feature': n, 'mean_shap': np.nan,
                    'mean_abs_shap': np.nan, 'total_gain': float(v), 'in_task5_changed_top15': n in TASK5_TOP})
    top = pd.DataFrame(top)
    top.to_csv(outs[1], index=False)
    pd.set_option('display.width', 220)
    print(top.to_string(index=False), flush=True)
    # meta-level contributions (standardised LR)
    sc_, lr = rse.meta.steps[0][1], rse.meta.steps[-1][1]
    mc = []
    for g, Fg in (('A_licit_2tx_flagged', F[gA]), ('B_attacked_still_caught', FB),
                  ('C_illicit_flagged_clean', F[gC]), ('D_licit_2tx_not_flagged', F[gD])):
        Z = sc_.transform(Fg[rse.feats].values)
        con = Z * lr.coef_[0]
        for j, f in enumerate(rse.feats):
            mc.append({'group': g, 'meta_feature': f, 'coef_standardised': float(lr.coef_[0][j]),
                       'mean_value': float(Fg[f].mean()), 'mean_contribution': float(con[:, j].mean())})
    mc = pd.DataFrame(mc)
    mc.to_csv(outs[2], index=False)
    print(mc.pivot_table(index='meta_feature', columns='group', values='mean_contribution').reindex(
        FEATS_ALL).round(3).to_string(), flush=True)
    ch = np.vstack(chg).mean(axis=0)
    cf = pd.DataFrame({'feature': names[:55], 'share_of_attacks_changed': ch,
                       'in_task5_changed_top15': [n in TASK5_TOP for n in names[:55]]}).sort_values(
        'share_of_attacks_changed', ascending=False)
    cf['n_attacks'] = len(chg)
    cf.to_csv(outs[3], index=False)
    print(cf.head(15).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()

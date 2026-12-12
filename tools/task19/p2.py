# -*- coding: utf-8 -*-
# Task 19, part 2: held-out donor rules on the existing P2 models (V2-FAAT, CS-XGBoost, XGBoost, RF; saved models and thresholds, no
# retraining).
#   python p2.py attacks       recall after S1, S2 and the strongest of both (K = 10) on all 5,023 illicit P2 test rows, per donor rule D1, D3,
#                              D4, D5 and model, with the cluster bootstrap of task 13 (10,000 resamples, RandomState(1), the row order of
#                              task 13 so that the D1 intervals of V2-FAAT and CS-XGBoost can be checked against data\v14); paired
#                              differences V2-FAAT minus CS-XGBoost (and minus XGBoost, RF) per rule, and rule minus D1 per model.
#                              Checks: the D1 reruns of V2-FAAT and CS-XGBoost against task 13; donor statistics (D4 fall-backs to D1,
#                              D3 / D5 donors that differ from the D1 donor).
#   python p2.py separability  imputed vs real transactions, for D1 and D3: every distinct new or changed transaction in the final states of the
#                              eight runs of the rule (4 models x S1, S2), described by its 182 donor features and its structure (inputs,
#                              outputs, log input value, log fee); real transactions of the same step and shape (one per imputed transaction,
#                              RandomState(1), donors excluded, drawn with replacement only if the step has too few), the same description
#                              with their own features. XGBoost with default settings, random_state 1; 5-fold cross-validation grouped by
#                              step (GroupKFold). ROC AUC per fold. Also with the 182 features alone and with the structure alone.
#   python p2.py importance    gain share (total gain) of the 55 address features and of the 182 transaction-mean features, and the top 15
#                              features by total gain, for V2-FAAT and CS-XGBoost.
# Output: data\v19\p2_*.csv. Refuses to overwrite.
import json
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task19')
sys.path.insert(1, r'D:\BitcoinAML_SGNN\tools\task09')
from t19 import ATTACKS19, LV, LVTXT, REG, ROOT, TARGETS19, V19, refuse_if_exists, thresholds  # noqa: E402
from ev19 import Recall, base, load_run, model_scores, strongest  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

KEYS = ('v2r2', 'csxgb', 'xgb', 'rf')
RULES = ('D1', 'D3', 'D4', 'D5')
V14 = os.path.join(ROOT, 'data', 'v14')
T13 = {'v2r2': 'V2_r2 alone', 'csxgb': 'CS-XGB'}


def attacks():
    outs = [os.path.join(V19, f'p2_{x}.csv') for x in ('attacks', 'intervals', 'differences', 'check_task13', 'donor_stats')]
    refuse_if_exists(*outs)
    from final.evalcommon import Data
    d = Data()
    z = np.load(os.path.join(ROOT, 'data', 'robust', 'eval', 'base_scores.npz'), allow_pickle=True)
    tree, addr = d.tree_index[d.test], z['address'][d.test]
    rc = Recall(d.step, addr, tree, d.y.astype(int))
    print(f'P2 test: {len(rc.y)} rows in {rc.groups_all} linked groups; {rc.n_ill} illicit rows in {rc.groups_ill} groups')
    c = base()
    pos = pd.Series(np.arange(len(c['tree_index'])), index=c['tree_index'])
    chk, dst = [], []
    for k in KEYS:
        score = model_scores(k)[pos.loc[tree].values]
        if k in T13:
            assert np.abs(score - d.test_score(T13[k])).max() < 1e-6
        tg = pd.read_csv(os.path.join(TARGETS19, f'p2test_{k}.csv'))
        if k in T13:
            old = pd.read_csv(os.path.join(V14, 'targets', f'full_{k}.csv'))
            assert set(old.tree_index) == set(tg.tree_index)
        for D in RULES:
            R = {}
            for S in ('S1', 'S2'):
                R[S] = load_run(f'p2_{k}_{D}_{S}', tg)
                assert np.abs(R[S].score_initial.values - tg.score_clean.values).max() < 1e-6
                R[S]['score_clean'] = R[S].score_initial
                dn = pd.read_csv(os.path.join(ATTACKS19, f'p2_{k}_{D}_{S}', 'donors.csv'))
                dst.append({'model': REG[k][0], 'rule': D, 'attack': S, 'donor_records': len(dn), 'run': f'p2_{k}_{D}_{S}'})
                if D == 'D1' and k in T13:
                    o = pd.read_csv(os.path.join(V14, 'full_population_attacks.csv'))
                    o = o[(o.label == T13[k]) & (o.attack == S)].set_index('tree_index').loc[R[S].index]
                    chk.append({'model': REG[k][0], 'attack': S, 'rows': len(o), 'rows_score_min_differs': int((o.score_min != R[S].score_min).sum()),
                                'max_abs_diff': float(np.abs(o.score_min - R[S].score_min).max()),
                                'rows_fee_differs': int((o.extra_fee_sat != R[S].extra_fee_sat).sum()),
                                'rows_queries_differ': int((o.queries != R[S].queries).sum())})
            R['strongest'] = strongest(R['S1'], R['S2'])
            rc.add((k, D), R, score, thresholds(k), {'split': 'P2', 'donor': D, 'model': REG[k][0], 'model_key': k})
    pairs = [((a, D), (b, D)) for D in RULES for a, b in (('v2r2', 'csxgb'), ('v2r2', 'xgb'), ('v2r2', 'rf'))]
    pairs += [((k, D), (k, 'D1')) for k in KEYS for D in RULES[1:]]
    iv, dif = rc.boot(pairs)
    tb = pd.DataFrame(rc.rows)
    tb['ci_low'], tb['ci_high'] = np.nan, np.nan
    rows = []
    for ((k, D), lv), (e, lo, hi) in iv.items():
        q = (tb.model_key == k) & (tb.donor == D) & (tb.level == LVTXT[lv]) & (tb.attack == 'strongest')
        assert q.sum() == 1 and abs(tb[q].recall_after.iloc[0] - e) < 1e-12
        tb.loc[q, ['ci_low', 'ci_high']] = lo, hi
        rows.append({'split': 'P2', 'donor': D, 'model': REG[k][0], 'model_key': k, 'level': LVTXT[lv], 'recall_after_strongest': e,
                     'ci_low': lo, 'ci_high': hi, 'resamples': 10000, 'seed': 1})
    iv = pd.DataFrame(rows)
    # check: D1 intervals of V2-FAAT and CS-XGBoost against task 13
    o = pd.read_csv(os.path.join(V14, 'full_population_intervals.csv'))
    for k in T13:
        for lv in LV:
            a = o[(o.quantity == 'recall after strongest') & (o.model == T13[k]) & (o.level == LVTXT[lv])].iloc[0]
            b = iv[(iv.model_key == k) & (iv.donor == 'D1') & (iv.level == LVTXT[lv])].iloc[0]
            chk.append({'model': REG[k][0], 'attack': 'strongest, ' + LVTXT[lv], 'task13_estimate': a.estimate, 'estimate': b.recall_after_strongest,
                        'task13_ci': f'[{a.ci_low:.4f}, {a.ci_high:.4f}]', 'ci': f'[{b.ci_low:.4f}, {b.ci_high:.4f}]',
                        'max_abs_diff': max(abs(a.estimate - b.recall_after_strongest), abs(a.ci_low - b.ci_low), abs(a.ci_high - b.ci_high))})
    dd = [{'split': 'P2', 'comparison': f'{REG[a[0]][0]} {a[1]} minus {REG[b[0]][0]} {b[1]}', 'model_a': a[0], 'rule_a': a[1], 'model_b': b[0],
           'rule_b': b[1], 'level': LVTXT[lv], 'difference': e, 'ci_low': lo, 'ci_high': hi, 'share_of_resamples_le_0': p}
          for (a, b, lv), (e, lo, hi, p) in dif.items()]
    tb.to_csv(outs[0], index=False)
    iv.to_csv(outs[1], index=False)
    pd.DataFrame(dd).to_csv(outs[2], index=False)
    pd.DataFrame(chk).to_csv(outs[3], index=False)
    pd.DataFrame(donor_stats()).to_csv(outs[4], index=False)
    pd.set_option('display.width', 250, 'display.max_columns', 40)
    print(pd.DataFrame(chk).to_string())
    print(iv.pivot_table(index=['level', 'model'], columns='donor', values='recall_after_strongest').round(4).to_string())
    print(pd.DataFrame(dd).round(4).to_string())
    print(pd.read_csv(outs[4]).to_string())


def donor_stats():
    # per run: donor records of new or changed transactions; D4: donor from an earlier step or fall-back to step t; D3 / D5: donor differs
    # from the D1 donor (D1 donor recomputed with the D1 rule from the same transaction)
    from attack.data import load_edges
    e = load_edges()
    tx_step = e.drop_duplicates('txId').set_index('txId').time_step
    out = []
    for k in KEYS:
        for D in RULES:
            for S in ('S1', 'S2'):
                p = os.path.join(ATTACKS19, f'p2_{k}_{D}_{S}')
                dn = pd.read_csv(os.path.join(p, 'donors.csv'))
                ed = pd.read_csv(os.path.join(p, 'edges.csv'))
                st = ed.drop_duplicates(['attack_id', 'txId']).set_index(['attack_id', 'txId']).time_step
                dn = dn[dn.donor_txId >= 0]
                t = st.loc[list(zip(dn.attack_id, dn.txId))].values
                ds = tx_step.loc[dn.donor_txId.astype('int64').values].values
                r = {'model': REG[k][0], 'rule': D, 'attack': S, 'donor_records': len(dn), 'donor_same_step': int((ds == t).sum()),
                     'donor_earlier_step': int((ds < t).sum()), 'donor_one_step_earlier': int((ds == t - 1).sum()),
                     'nearest_shape_used': int((~dn.donor_exact_shape.astype(bool)).sum())}
                out.append(r)
    return out


def struct_from_runs(D):
    # distinct imputed transactions of the eight runs of rule D: step, n_in, n_out, in_sat, fee_sat, donor_txId
    recs = []
    for k in KEYS:
        for S in ('S1', 'S2'):
            p = os.path.join(ATTACKS19, f'p2_{k}_{D}_{S}')
            dn = pd.read_csv(os.path.join(p, 'donors.csv'))
            dn = dn[dn.donor_txId >= 0]
            ed = pd.read_csv(os.path.join(p, 'edges.csv'))
            g = ed.groupby(['attack_id', 'txId'])
            s = pd.DataFrame({'step': g.time_step.first(), 'n_in': g.direction.apply(lambda v: int((v == 'in').sum())),
                              'n_out': g.direction.apply(lambda v: int((v == 'out').sum())),
                              'in_sat': g.apply(lambda h: int(h.value_sat[h.direction == 'in'].sum())),
                              'out_sat': g.apply(lambda h: int(h.value_sat[h.direction == 'out'].sum()) + int(h.tx_out_other_sat.max()))})
            s = s.join(dn.set_index(['attack_id', 'txId'])[['donor_txId']], how='inner').reset_index(drop=True)
            recs.append(s)
    s = pd.concat(recs, ignore_index=True)
    s['fee_sat'] = s.in_sat - s.out_sat
    s['donor_txId'] = s.donor_txId.astype('int64')
    return s.drop(columns='out_sat').drop_duplicates().reset_index(drop=True)


def separability():
    out = os.path.join(V19, 'p2_separability.csv')
    refuse_if_exists(out)
    import xgboost as xgb
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from attack.data import load_edges
    from attack.local_rebuild import GlobalData
    from attack.market import tx_table
    G = GlobalData()
    real = tx_table(load_edges())
    rec = []
    for D in ('D1', 'D3'):
        imp = struct_from_runs(D)
        donors = set(imp.donor_txId)
        pool = real[~real.txId.isin(donors)]
        grp = {key: h.txId.values for key, h in pool.groupby(['time_step', 'n_in', 'n_out'])}
        rng = np.random.RandomState(1)
        picks, keep, repl = [], [], 0
        for (s, i, o), h in imp.groupby(['step', 'n_in', 'n_out']):
            ids = grp.get((s, i, o))
            if ids is None:
                continue
            r = len(h) > len(ids)
            repl += int(r) * len(h)
            picks.append(rng.choice(ids, size=len(h), replace=r))
            keep.append(h.index.values)
        imp = imp.loc[np.concatenate(keep)].reset_index(drop=True)
        rl = real.set_index('txId').loc[np.concatenate(picks)].reset_index()
        Xi = np.hstack([G.tx_X[G.tx_pos[imp.donor_txId.values].values],
                        np.c_[imp.n_in, imp.n_out, np.log1p(imp.in_sat.clip(lower=0)), np.log1p(imp.fee_sat.clip(lower=0))]])
        Xr = np.hstack([G.tx_X[G.tx_pos[rl.txId.values].values],
                        np.c_[rl.n_in, rl.n_out, np.log1p(rl.in_sat.clip(lower=0)), np.log1p(rl.fee_sat.clip(lower=0))]])
        X = np.vstack([Xi, Xr]).astype(np.float64)
        y = np.r_[np.ones(len(Xi)), np.zeros(len(Xr))]
        groups = np.r_[imp.step.values, rl.time_step.values]
        for fs, cols in (('182 features + structure', slice(None)), ('182 features only', slice(0, 182)), ('structure only', slice(182, None))):
            aucs, oof = [], np.zeros(len(y))
            for tr, te in GroupKFold(5).split(X, y, groups):
                m = xgb.XGBClassifier(random_state=1)
                m.fit(X[tr][:, cols], y[tr])
                p = m.predict_proba(X[te][:, cols])[:, 1]
                oof[te] = p
                aucs.append(roc_auc_score(y[te], p))
            rec.append({'rule': D, 'features': fs, 'imputed_transactions': len(Xi), 'real_transactions': len(Xr),
                        'real_drawn_with_replacement': repl, 'steps': int(len(np.unique(groups))), 'folds': 5,
                        'AUC_mean_over_folds': float(np.mean(aucs)), 'AUC_min': float(np.min(aucs)), 'AUC_max': float(np.max(aucs)),
                        'AUC_pooled_out_of_fold': float(roc_auc_score(y, oof)), 'fold_AUCs': json.dumps([round(a, 4) for a in aucs])})
            print(rec[-1], flush=True)
    pd.DataFrame(rec).to_csv(out, index=False)


def importance():
    outs = [os.path.join(V19, 'p2_importance_share.csv'), os.path.join(V19, 'p2_importance_top15.csv')]
    refuse_if_exists(*outs)
    sys.path.insert(0, os.path.join(ROOT, 'tools', 'task14'))
    from t14 import feature_names
    from rse.views import load_booster
    names = feature_names()
    sh, top = [], []
    for k in ('v2r2', 'csxgb'):
        b = load_booster(REG[k][2], 4)
        g = b.get_score(importance_type='total_gain')
        v = np.zeros(237)
        for f, x in g.items():
            v[int(f[1:])] = x
        tot = v.sum()
        sh.append({'model': REG[k][0], 'total_gain': tot, 'share_address_features_55': v[:55].sum() / tot,
                   'share_transaction_features_182': v[55:].sum() / tot, 'address_features_used': int((v[:55] > 0).sum()),
                   'transaction_features_used': int((v[55:] > 0).sum())})
        for r, j in enumerate(np.argsort(-v)[:15], 1):
            top.append({'model': REG[k][0], 'rank': r, 'feature': names[j], 'group': 'address (55)' if j < 55 else 'transaction mean (182)',
                        'total_gain': v[j], 'share': v[j] / tot})
    pd.DataFrame(sh).to_csv(outs[0], index=False)
    pd.DataFrame(top).to_csv(outs[1], index=False)
    print(pd.DataFrame(sh).round(4).to_string())
    print(pd.DataFrame(top).round(4).to_string())


if __name__ == '__main__':
    {'attacks': attacks, 'separability': separability, 'importance': importance}[sys.argv[1]]()

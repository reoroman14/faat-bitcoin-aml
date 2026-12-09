# -*- coding: utf-8 -*-
# Task 15, step 6: S1 and S2 on every illicit test row V2_x4 flags; recall after S1, S2 and the strongest of both on all 5,023 illicit rows.
# Copy of tools\task13\analyse_full.py; changes: V2_x4 from data\v16\attacks; V2_r2 alone and CS-XGB from the saved task-13 attacks
# (data\v14\full_population_attacks.csv, not rerun), their recall and intervals checked against the saved ones.
# Cluster bootstrap of task 9, 10,000 resamples, RandomState(1), the same resamples for the three models (paired differences).
# Output: data\v16\full_population.csv, full_population_intervals.csv. Refuses to overwrite.
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task15')
from t15 import ATTACKS16, LV, LVTXT, MODELS, N_ILL, TARGETS16, V14, V16, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from data15 import load  # noqa: E402

M = [MODELS[k][0] for k in ('v2x4', 'v2r2', 'csxgb')]


def main():
    outs = [os.path.join(V16, 'full_population.csv'), os.path.join(V16, 'full_population_intervals.csv')]
    refuse_if_exists(*outs)
    from bootstrap_cluster import ClusterSampler
    d, cl = load()
    step, tree, ill = d.step, d.tree_index[d.test], d.y == 1
    old = pd.read_csv(os.path.join(V14, 'full_population_attacks.csv'))
    tab, held = [], {}
    for lab in M:
        score = pd.Series(d.test_score(lab), index=tree)
        thr = {lv: d.thr[(lab, lv)] for lv in LV}
        R = {}
        for S in ('S1', 'S2'):
            if lab == M[0]:
                a = pd.read_csv(os.path.join(ATTACKS16, f'full_v2x4_{S}', 'attacks.csv')).set_index('tree_index')
                tg = pd.read_csv(os.path.join(TARGETS16, 'full_v2x4.csv'))
                assert a.index.is_unique and set(a.index) == set(tg.tree_index) and (a.K == 10).all() and (a.B_sat == 1000000).all()
                print(S, 'largest difference between the score at the start of the attack and the clean score',
                      np.abs(a.score_initial - score.loc[a.index]).max())
            else:
                a = old[(old.label == lab) & (old.attack == S)].set_index('tree_index')
            R[S] = a.sort_index()
            assert set(a.index) == set(tree[ill & (score.values >= min(thr.values()))])
        s1, s2 = R['S1'], R['S2']
        assert (s1.index == s2.index).all()
        u = (s1.score_min < s2.score_min) | ((s1.score_min == s2.score_min) & (s1.extra_fee_sat < s2.extra_fee_sat))
        R['strongest of S1 and S2'] = pd.DataFrame({k: np.where(u, s1[k], s2[k]) for k in ('score_min', 'extra_fee_sat', 'n_new_tx')},
                                                   index=s1.index).assign(queries=s1.queries + s2.queries)
        for lv in LV:
            t = thr[lv]
            for S, r in R.items():
                f = score.loc[r.index].values >= t
                assert f.sum() == (ill & (score.values >= t)).sum()
                ev = f & (r.score_min.values < t)
                fee = r.extra_fee_sat.values[ev] / 1e8
                x = {'model': lab, 'level': LVTXT[lv], 'threshold': t, 'attack': S, 'illicit_test_rows': N_ILL, 'attacked_rows': int(f.sum()),
                     'evaded_rows': int(ev.sum()), 'recall_before': f.sum() / N_ILL, 'recall_after': (f.sum() - ev.sum()) / N_ILL,
                     'success': ev.sum() / f.sum(), 'mean_fee_BTC': fee.mean() if len(fee) else np.nan,
                     'median_fee_BTC': np.median(fee) if len(fee) else np.nan, 'mean_queries': r.queries.values[f].mean(),
                     'mean_new_txs': r.n_new_tx.values[ev].mean() if ev.any() else np.nan}
                ts = pd.Series(step, index=tree).loc[r.index].values
                for a, b in ((35, 42), (43, 49)):
                    g = (ts >= a) & (ts <= b)
                    ni = (ill & (step >= a) & (step <= b)).sum()
                    x[f'recall_before_{a}_{b}'], x[f'recall_after_{a}_{b}'] = (f & g).sum() / ni, (f & g & ~ev).sum() / ni
                tab.append(x)
                if S not in ('S1', 'S2'):
                    held[(lab, lv)] = np.isin(tree, r.index[f & ~ev]).astype(float)
    T = pd.DataFrame(tab)
    keys = list(held)
    H = np.array([held[k][ill] for k in keys])
    sam, rng = ClusterSampler(step, cl), np.random.RandomState(1)
    D = np.empty((10000, len(keys)))
    for i in range(len(D)):
        w = sam.counts(rng)[ill]
        D[i] = (H @ w) / w.sum()
    iv = []
    T['interval_95_low'], T['interval_95_high'] = np.nan, np.nan
    so = pd.read_csv(os.path.join(V14, 'full_population_intervals.csv'))
    for j, (lab, lv) in enumerate(keys):
        lo, hi = np.percentile(D[:, j], [2.5, 97.5])
        e = H[j].sum() / N_ILL
        iv.append({'quantity': 'recall after the strongest of S1 and S2', 'model': lab, 'level': LVTXT[lv], 'estimate': e, 'ci_low': lo, 'ci_high': hi})
        m = (T.model == lab) & (T.level == LVTXT[lv]) & T.attack.str.startswith('strongest')
        assert m.sum() == 1 and abs(T[m].recall_after.iloc[0] - e) < 1e-12
        T.loc[m, ['interval_95_low', 'interval_95_high']] = lo, hi
        q = so[(so.model == lab) & (so.level == LVTXT[lv])]
        if len(q):
            assert abs(q.estimate.iloc[0] - e) < 1e-12 and abs(q.ci_low.iloc[0] - lo) < 1e-12 and abs(q.ci_high.iloc[0] - hi) < 1e-12
    print('V2_r2 alone and CS-XGB: recall after attack and intervals equal the saved task-13 values')
    for o in M[1:]:
        for lv in LV:
            a, b = keys.index((M[0], lv)), keys.index((o, lv))
            lo, hi = np.percentile(D[:, a] - D[:, b], [2.5, 97.5])
            iv.append({'quantity': 'difference in recall after the strongest of S1 and S2', 'model': f'{M[0]} minus {o}', 'level': LVTXT[lv],
                       'estimate': (H[a].sum() - H[b].sum()) / N_ILL, 'ci_low': lo, 'ci_high': hi})
    T.astype(object).where(T.notna(), 'not applicable').to_csv(outs[0], index=False)
    pd.DataFrame(iv).to_csv(outs[1], index=False)
    pd.set_option('display.width', 250, 'display.max_columns', 40)
    print(T.round(4).to_string())
    print(pd.DataFrame(iv).round(4).to_string())


if __name__ == '__main__':
    main()

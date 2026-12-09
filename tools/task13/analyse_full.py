# -*- coding: utf-8 -*-
# Task 13, part 1: recall after S1, S2 and the strongest of both, computed directly on all 5,023 illicit P2 test rows.
#   flagged at t: clean score >= t; evaded: lowest max score < t; recall after = flagged and not evaded / 5,023
#   'strongest' of S1 and S2 for a row = the run with the lower max score (tie: lower fee); its fee is the one reported.
# Cluster bootstrap of task 9 (tools\task09\bootstrap_cluster: clusters, ClusterSampler, imported unchanged), 10,000 resamples,
# RandomState(1), the same resamples for both models (paired difference).
# Checks: the attacked rows are the target list; the rows of the saved 500-row samples (task 8: sample 1; task 10: samples 2-4)
# have the same lowest max score in the saved runs.
# Output: data\v14\full_population.csv, full_population_attacks.csv, full_population_intervals.csv, full_population_compare.csv,
# full_population_check.csv. Refuses to overwrite.
import os
import sys
import time

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task13')
sys.path.insert(1, r'D:\BitcoinAML_SGNN\tools\task09')
from t13 import ATTACKS, LV, LVTXT, MODELS, REVIEW, ROBUST, TARGETS, V14, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

NB, SEED = 10000, 1
N_ILL = 5023
# recall after the strongest of S1 and S2 on the task-8 sample (task 13, part 1)
SAVED = {'V2_r2 alone': (0.515, 0.548, 0.597), 'CS-XGB': (0.004, 0.019, 0.042)}


def main():
    outs = [os.path.join(V14, f'full_population{x}.csv') for x in ('', '_attacks', '_intervals', '_compare', '_check')]
    refuse_if_exists(*outs)
    from bootstrap_cluster import ClusterSampler, clusters
    from final.evalcommon import Data
    d = Data()
    z = np.load(os.path.join(ROBUST, 'eval', 'base_scores.npz'), allow_pickle=True)
    y, step, tree, addr = d.y, d.step, d.tree_index[d.test], z['address'][d.test]
    ill = y == 1
    assert ill.sum() == N_ILL
    cl = clusters(step, addr)
    print(f'{len(y)} test rows in {len(np.unique(cl))} groups; {ill.sum()} illicit rows in {len(np.unique(cl[ill]))} groups')
    table, detail, held, chk = [], [], {}, []
    for lab, (sh, _) in MODELS.items():
        score = d.test_score(lab)
        thr = {lv: d.thr[(lab, lv)] for lv in LV}
        tg = pd.read_csv(os.path.join(TARGETS, f'full_{sh}.csv'))
        assert set(tg.tree_index) == set(tree[ill & (score >= min(thr.values()))])
        R = {}
        for S in ('S1', 'S2'):
            a = pd.read_csv(os.path.join(ATTACKS, f'full_{sh}_{S}', 'attacks.csv')).set_index('tree_index')
            assert a.index.is_unique and set(a.index) == set(tg.tree_index) and (a.K == 10).all() and (a.B_sat == 1000000).all()
            # the attack's own starting score is the saved clean score
            x = np.abs(a.score_initial - a.score_clean).max()
            print(lab, S, f'largest |score at the start of the attack - saved clean score| {x:.2e}')
            R[S] = a.loc[tg.tree_index]
            for c in ('fpr0.005', 'fpr0.01', 'fpr0.02'):
                R[S]['success_' + c] = np.where(R[S].score_clean >= thr[c], R[S].score_min < thr[c], 'not flagged')
            o = R[S].reset_index()
            o.insert(0, 'label', lab)
            o['attack'] = S
            detail.append(o[['label', 'attack', 'step', 'address', 'tree_index', 'score_clean', 'score_min', 'success_fpr0.005',
                             'success_fpr0.01', 'success_fpr0.02', 'extra_fee_sat', 'net_fee_change_sat', 'n_new_tx',
                             'iterations', 'queries', 'stop', 'seconds', 'attack_id']])
            # checks against the saved runs on the four samples
            for k in (1, 2, 3, 4):
                p = os.path.join(ROBUST, 'attacks', f'{sh}_{S}_K10') if k == 1 else os.path.join(
                    REVIEW, 'attacks', f't{k}_{sh}_{S}_K10')
                q = pd.read_csv(os.path.join(p, 'attacks.csv'))
                m = q.merge(o, on=['step', 'address'], suffixes=('_old', ''))
                assert len(m) == len(q)
                chk.append({'model': lab, 'attack': S, 'sample': k, 'rows': len(q),
                            'rows_score_min_differs': int((m.score_min_old != m.score_min).sum()),
                            'max_abs_diff': float(np.abs(m.score_min_old - m.score_min).max()),
                            'rows_fee_differs': int((m.extra_fee_sat_old != m.extra_fee_sat).sum()),
                            'rows_queries_differ': int((m.queries_old != m.queries).sum()),
                            'decisions_differ': int(sum(((m.score_min_old < t) != (m.score_min < t)).sum() for t in thr.values()))})
        s1, s2 = R['S1'], R['S2']
        use1 = (s1.score_min.values < s2.score_min.values) | ((s1.score_min.values == s2.score_min.values) &
                                                              (s1.extra_fee_sat.values < s2.extra_fee_sat.values))
        R['strongest'] = pd.DataFrame({'score_clean': s2.score_clean.values, 'step': s2.step.values,
                                       'score_min': np.where(use1, s1.score_min, s2.score_min),
                                       'extra_fee_sat': np.where(use1, s1.extra_fee_sat, s2.extra_fee_sat),
                                       'queries': s1.queries.values + s2.queries.values,
                                       'n_new_tx': np.where(use1, s1.n_new_tx, s2.n_new_tx)}, index=s2.index)
        for lv in LV:
            t = thr[lv]
            flagged = ill & (score >= t)
            rb = flagged.sum() / N_ILL
            for S in ('S1', 'S2', 'strongest'):
                r = R[S]
                f = r.score_clean.values >= t
                assert f.sum() == flagged.sum()
                ev = f & (r.score_min.values < t)
                fee = r.extra_fee_sat.values[ev] / 1e8
                table.append({'model': lab, 'level': LVTXT[lv], 'threshold': t, 'attack': S, 'illicit_test_rows': N_ILL,
                              'attacked_rows': int(f.sum()), 'evaded_rows': int(ev.sum()), 'recall_before': rb,
                              'recall_after': (f.sum() - ev.sum()) / N_ILL, 'success': ev.sum() / f.sum(),
                              'mean_fee_BTC': fee.mean() if len(fee) else np.nan,
                              'median_fee_BTC': np.median(fee) if len(fee) else np.nan,
                              'mean_queries': r.queries.values[f].mean(),
                              'mean_new_txs': r.n_new_tx.values[ev].mean() if ev.any() else np.nan})
                for a, b in ((35, 42), (43, 49)):
                    g = (r.step.values >= a) & (r.step.values <= b)
                    ni = (ill & (step >= a) & (step <= b)).sum()
                    table[-1][f'recall_before_{a}_{b}'] = (f & g).sum() / ni
                    table[-1][f'recall_after_{a}_{b}'] = (f & g & ~ev).sum() / ni
            h = np.zeros(len(y))
            r = R['strongest']
            ok = r.index[(r.score_clean >= t) & (r.score_min >= t)]
            h[np.isin(tree, ok)] = 1.0
            h[~ill] = 0.0
            held[(lab, lv)] = h
            assert h.sum() == table[-1]['attacked_rows'] - table[-1]['evaded_rows']
    tb = pd.DataFrame(table)
    tb['interval_95_low'] = np.nan
    tb['interval_95_high'] = np.nan
    # bootstrap
    t0 = time.time()
    keys = list(held)
    H = np.array([held[k][ill] for k in keys])
    sam = ClusterSampler(step, cl)
    rng = np.random.RandomState(SEED)
    D = np.empty((NB, len(keys)))
    for i in range(NB):
        w = sam.counts(rng)[ill]
        D[i] = (H @ w) / w.sum()
    print(f'bootstrap {NB} resamples, {time.time() - t0:.0f} s')
    iv = []
    for j, (lab, lv) in enumerate(keys):
        lo, hi = np.percentile(D[:, j], [2.5, 97.5])
        e = H[j].sum() / N_ILL
        iv.append({'quantity': 'recall after strongest', 'model': lab, 'level': LVTXT[lv], 'estimate': e, 'ci_low': lo, 'ci_high': hi,
                   'resamples': NB, 'seed': SEED})
        m = (tb.model == lab) & (tb.level == LVTXT[lv]) & (tb.attack == 'strongest')
        assert m.sum() == 1 and abs(tb[m].recall_after.iloc[0] - e) < 1e-12
        tb.loc[m, ['interval_95_low', 'interval_95_high']] = lo, hi
    for lv in LV:
        a, b = keys.index(('V2_r2 alone', lv)), keys.index(('CS-XGB', lv))
        x = D[:, a] - D[:, b]
        lo, hi = np.percentile(x, [2.5, 97.5])
        iv.append({'quantity': 'difference in recall after strongest', 'model': 'V2_r2 alone minus CS-XGB', 'level': LVTXT[lv],
                   'estimate': (H[a].sum() - H[b].sum()) / N_ILL, 'ci_low': lo, 'ci_high': hi, 'resamples': NB, 'seed': SEED})
    # comparison with the saved values
    s8 = pd.read_csv(os.path.join(REVIEW, 'eval', 'step8.csv'))
    cmp = []
    for lab in MODELS:
        for i, lv in enumerate(LV):
            q = s8[(s8.model == lab) & (s8.level == lv) & (s8.setting == 'best')].sort_values('sample')
            assert list(q['sample']) == [1, 2, 3, 4] and abs(q.recall_after.iloc[0] - SAVED[lab][i]) < 0.0006
            m = tb[(tb.model == lab) & (tb.level == LVTXT[lv]) & (tb.attack == 'strongest')].iloc[0]
            cmp.append({'model': lab, 'level': LVTXT[lv], 'full_population': m.recall_after, 'ci_low': m.interval_95_low,
                        'ci_high': m.interval_95_high, 'sample1_extrapolated': q.recall_after.iloc[0],
                        'full_minus_sample1': m.recall_after - q.recall_after.iloc[0], 'sample2': q.recall_after.iloc[1],
                        'sample3': q.recall_after.iloc[2], 'sample4': q.recall_after.iloc[3], 'four_sample_mean': q.recall_after.mean(),
                        'four_sample_sd': q.recall_after.std(), 'full_minus_mean': m.recall_after - q.recall_after.mean()})
    # the intervals are asked for the strongest attack only
    tb.astype(object).where(tb.notna(), 'not applicable').to_csv(outs[0], index=False)
    pd.concat(detail).to_csv(outs[1], index=False)
    pd.DataFrame(iv).to_csv(outs[2], index=False)
    pd.DataFrame(cmp).to_csv(outs[3], index=False)
    pd.DataFrame(chk).to_csv(outs[4], index=False)
    pd.set_option('display.width', 300, 'display.max_columns', 50)
    for x in (tb, pd.DataFrame(iv), pd.DataFrame(cmp), pd.DataFrame(chk)):
        print(x.round(5).to_string(), '\n')


if __name__ == '__main__':
    main()

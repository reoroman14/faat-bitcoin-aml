# -*- coding: utf-8 -*-
# Task 19, part 1: evaluation on the P3 test steps 25-34.
#   python p1.py clean     precision, recall, F1, test FPR at validation FPR 0.5%, 1%, 2%, and AUPRC, of V2-FAAT-P3, CS-XGBoost-P3, XGBoost-P3
#                          and RF-P3. 95% intervals: the task-9 bootstrap (rows resampled within steps, 1,000 resamples, RandomState(1);
#                          tools\task09\bootstrap: resample_counts, AP, imported). Also the number of illicit test rows and linked groups.
#   python p1.py attacks   recall after S1, S2 and the strongest of both on all illicit P3 test rows, with the cluster bootstrap (10,000
#                          resamples, RandomState(1), linked groups of rows resampled within steps, as task 13); paired differences
#                          V2-FAAT-P3 minus CS-XGBoost-P3 and minus XGBoost-P3 (and minus RF-P3).
# Output: data\v19\p1_clean.csv, p1_attacks.csv, p1_intervals.csv, p1_differences.csv. Refuses to overwrite.
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task19')
sys.path.insert(1, r'D:\BitcoinAML_SGNN\tools\task09')
from t19 import LV, LVTXT, P3, REG, TARGETS19, V19, refuse_if_exists, thresholds  # noqa: E402
from ev19 import Recall, base, load_run, model_scores, strongest  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

KEYS = ('v2r2_p3', 'csxgb_p3', 'xgb_p3', 'rf_p3')


def test_rows():
    c = base()
    m = (c['step'] >= P3['test'][0]) & (c['step'] <= P3['test'][1])
    return c, m


def clean():
    out = os.path.join(V19, 'p1_clean.csv')
    refuse_if_exists(out)
    from sklearn.metrics import average_precision_score
    from bootstrap import AP, resample_counts
    from bootstrap_cluster import clusters
    c, m = test_rows()
    y, step = c['y'][m].astype(int), c['step'][m]
    cl = clusters(step, c['address'][m])
    ill, lic = (y == 1).astype(float), (y == 0).astype(float)
    S = {k: model_scores(k)[m] for k in KEYS}
    th = {k: thresholds(k) for k in KEYS}
    F = {(k, lv): S[k] >= th[k][lv] for k in KEYS for lv in LV}
    ap = {k: AP(y, S[k]) for k in KEYS}

    def stats(w):
        o = {}
        wi, wl = w * ill, w * lic
        ni, nl = wi.sum(), wl.sum()
        for k in KEYS:
            o[(k, '', 'AUPRC')] = ap[k](w)
            for lv in LV:
                f = F[(k, lv)]
                tp, fp = wi[f].sum(), wl[f].sum()
                o[(k, lv, 'precision')] = tp / max(tp + fp, 1e-12)
                o[(k, lv, 'recall')] = tp / ni
                o[(k, lv, 'F1')] = 2 * tp / (tp + fp + ni)
                o[(k, lv, 'test_FPR')] = fp / nl
        return o

    pt = stats(np.ones(len(y)))
    for k in KEYS:
        assert abs(pt[(k, '', 'AUPRC')] - average_precision_score(y, S[k])) < 1e-12
    rng, keys = np.random.RandomState(1), list(pt)
    D = np.array([[o[q] for q in keys] for o in (stats(resample_counts(rng, step)) for _ in range(1000))])
    D = dict(zip(keys, D.T))
    rec = []
    for k in KEYS:
        for lv in LV:
            r = {'split': 'P3', 'model': REG[k][0], 'model_key': k, 'level': LVTXT[lv], 'threshold': th[k][lv], 'test_rows': len(y),
                 'illicit_test_rows': int(ill.sum()), 'linked_groups_all': int(len(np.unique(cl))),
                 'linked_groups_illicit': int(len(np.unique(cl[y == 1])))}
            for x in ('precision', 'recall', 'F1', 'test_FPR'):
                r[x] = pt[(k, lv, x)]
                r[x + '_low'], r[x + '_high'] = np.percentile(D[(k, lv, x)], [2.5, 97.5])
            r['AUPRC'] = pt[(k, '', 'AUPRC')]
            r['AUPRC_low'], r['AUPRC_high'] = np.percentile(D[(k, '', 'AUPRC')], [2.5, 97.5])
            rec.append(r)
    d = pd.DataFrame(rec)
    d.to_csv(out, index=False)
    pd.set_option('display.width', 250, 'display.max_columns', 40)
    print(d[['model', 'level', 'threshold', 'precision', 'recall', 'F1', 'F1_low', 'F1_high', 'test_FPR', 'AUPRC', 'AUPRC_low',
             'AUPRC_high']].round(4).to_string())
    print(f'{len(y)} test rows, {int(ill.sum())} illicit; linked groups: {len(np.unique(cl))} (all rows), {len(np.unique(cl[y == 1]))} '
          f'(illicit rows)')


def attacks():
    outs = [os.path.join(V19, f'p1_{x}.csv') for x in ('attacks', 'intervals', 'differences')]
    refuse_if_exists(*outs)
    c, m = test_rows()
    rc = Recall(c['step'][m], c['address'][m], c['tree_index'][m], c['y'][m].astype(int))
    print(f'P3 test: {len(rc.y)} rows in {rc.groups_all} linked groups; {rc.n_ill} illicit rows in {rc.groups_ill} groups')
    for k in KEYS:
        tg = pd.read_csv(os.path.join(TARGETS19, f'p3test_{k}.csv'))
        R = {S: load_run(f'p3_{k}_{S}', tg) for S in ('S1', 'S2')}
        for S in R:
            x = np.abs(R[S].score_initial.values - tg.score_clean.values).max()
            print(k, S, f'largest |score at the start of the attack - clean score| {x:.2e}')
            assert x < 1e-6
            R[S]['score_clean'] = R[S].score_initial
        R['strongest'] = strongest(R['S1'], R['S2'])
        rc.add(k, R, model_scores(k)[m], thresholds(k), {'split': 'P3', 'donor': 'D1', 'model': REG[k][0], 'model_key': k})
    pairs = [('v2r2_p3', 'csxgb_p3'), ('v2r2_p3', 'xgb_p3'), ('v2r2_p3', 'rf_p3')]
    iv, dif = rc.boot(pairs)
    tb = pd.DataFrame(rc.rows)
    tb['ci_low'], tb['ci_high'] = np.nan, np.nan
    rows = []
    for (k, lv), (e, lo, hi) in iv.items():
        q = (tb.model_key == k) & (tb.level == LVTXT[lv]) & (tb.attack == 'strongest')
        assert q.sum() == 1 and abs(tb[q].recall_after.iloc[0] - e) < 1e-12
        tb.loc[q, ['ci_low', 'ci_high']] = lo, hi
        rows.append({'split': 'P3', 'model': REG[k][0], 'model_key': k, 'level': LVTXT[lv], 'recall_after_strongest': e, 'ci_low': lo,
                     'ci_high': hi, 'resamples': 10000, 'seed': 1})
    dd = [{'split': 'P3', 'comparison': f'{REG[a][0]}-P3 minus {REG[b][0]}-P3', 'level': LVTXT[lv], 'difference': e, 'ci_low': lo,
           'ci_high': hi, 'share_of_resamples_le_0': p} for (a, b, lv), (e, lo, hi, p) in dif.items()]
    tb.to_csv(outs[0], index=False)
    pd.DataFrame(rows).to_csv(outs[1], index=False)
    pd.DataFrame(dd).to_csv(outs[2], index=False)
    pd.set_option('display.width', 250, 'display.max_columns', 40)
    print(tb[['model', 'level', 'attack', 'attacked_rows', 'evaded_rows', 'recall_before', 'recall_after', 'ci_low', 'ci_high',
              'mean_fee_BTC']].round(4).to_string())
    print(pd.DataFrame(dd).round(4).to_string())


if __name__ == '__main__':
    {'clean': clean, 'attacks': attacks}[sys.argv[1]]()

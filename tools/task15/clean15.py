# -*- coding: utf-8 -*-
# Task 15, step 2: clean P2 test results of V2_x4, V2_r2 alone and CS-XGB at the thresholds with validation FPR 0.5%, 1%, 2%: precision,
# recall, F1, test FPR, AUPRC; all test steps, 35-42 (stable) and 43-49 (drift). 95% intervals: the task-9 bootstrap (rows resampled within
# steps, 1,000 resamples, RandomState(1); tools\task09\bootstrap: resample_counts, AP, imported). The task-9 stream is followed exactly
# (it also draws the 500-row sample), so the F1 intervals of V2_r2 alone and CS-XGB must equal the saved ones (checked). The paired F1
# differences are also given with the cluster bootstrap (groups within steps, 10,000 resamples, RandomState(1)), because the rows of a
# group are not independent (task 9).
# Output: data\v16\clean_metrics.csv, clean_differences.csv. Refuses to overwrite.
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task15')
from t15 import LV, LVTXT, MODELS, ROOT, V16, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from data15 import load  # noqa: E402

M = [MODELS[k][0] for k in ('v2x4', 'v2r2', 'csxgb')]
PER = {'35-49 (all)': (35, 49), '35-42 (stable)': (35, 42), '43-49 (drift)': (43, 49)}


def main():
    outs = [os.path.join(V16, 'clean_metrics.csv'), os.path.join(V16, 'clean_differences.csv')]
    refuse_if_exists(*outs)
    from sklearn.metrics import average_precision_score
    from bootstrap import AP, resample_counts
    from bootstrap_cluster import ClusterSampler
    d, cl = load()
    y, step = d.y, d.step
    ill, lic = (y == 1).astype(float), (y == 0).astype(float)
    S = {m: d.test_score(m) for m in M}
    F = {(m, lv): S[m] >= d.thr[(m, lv)] for m in M for lv in LV}
    P = {p: (step >= a) & (step <= b) for p, (a, b) in PER.items()}
    ap = {(m, p): AP(y[P[p]], S[m][P[p]]) for m in M for p in PER}

    def stats(w, auprc=True):
        o = {}
        for p, mk in P.items():
            wi, wl = w * ill * mk, w * lic * mk
            ni, nl = wi.sum(), wl.sum()
            for m in M:
                if auprc:
                    o[(m, '', p, 'AUPRC')] = ap[(m, p)](w[mk])
                for lv in LV:
                    f = F[(m, lv)]
                    tp, fp = wi[f].sum(), wl[f].sum()
                    o[(m, lv, p, 'precision')] = tp / max(tp + fp, 1e-12)
                    o[(m, lv, p, 'recall')] = tp / ni
                    o[(m, lv, p, 'F1')] = 2 * tp / (tp + fp + ni)
                    o[(m, lv, p, 'test_FPR')] = fp / nl
        return o

    pt = stats(np.ones(len(y)))
    for m in M:
        assert abs(pt[(m, '', '35-49 (all)', 'AUPRC')] - average_precision_score(y, S[m])) < 1e-12
    rng, sst, keys = np.random.RandomState(1), d.sample.step.values - 35, list(pt)
    D = []
    for _ in range(1000):
        w = resample_counts(rng, step)
        resample_counts(rng, sst)       # task 9 draws the 500-row sample here
        o = stats(w)
        D.append([o[k] for k in keys])
    D = dict(zip(keys, np.array(D).T))
    old = pd.read_csv(os.path.join(ROOT, 'data', 'final', 'eval', 'bootstrap_ci.csv'), keep_default_na=False).set_index(['model', 'level', 'metric'])
    for m in M[1:]:
        for lv in LV:
            q = old.loc[(m, lv, 'F1')]
            x = np.percentile(D[(m, lv, '35-49 (all)', 'F1')], [2.5, 97.5])
            assert abs(float(q.estimate) - pt[(m, lv, '35-49 (all)', 'F1')]) < 1e-9 and abs(x - [float(q.ci_low), float(q.ci_high)]).max() < 1e-9
    print('V2_r2 alone and CS-XGB: F1 and its interval equal the saved task-9 values at every level')
    rec = []
    for p in PER:
        for m in M:
            for lv in LV:
                r = {'period': p, 'model': m, 'level': LVTXT[lv], 'threshold': d.thr[(m, lv)], 'rows': int(P[p].sum()),
                     'illicit_rows': int((ill * P[p]).sum())}
                for x in ('precision', 'recall', 'F1', 'test_FPR'):
                    k = (m, lv, p, x)
                    r[x] = pt[k]
                    r[x + '_low'], r[x + '_high'] = np.percentile(D[k], [2.5, 97.5])
                k = (m, '', p, 'AUPRC')
                r['AUPRC'] = pt[k]
                r['AUPRC_low'], r['AUPRC_high'] = np.percentile(D[k], [2.5, 97.5])
                rec.append(r)
    sam, rng = ClusterSampler(step, cl), np.random.RandomState(1)
    k2 = [k for k in keys if k[3] in ('F1', 'test_FPR', 'recall') and k[2] == '35-49 (all)']
    C = []
    for _ in range(10000):
        o = stats(sam.counts(rng), auprc=False)
        C.append([o[k] for k in k2])
    C = dict(zip(k2, np.array(C).T))
    dif = []
    for other in M[1:]:
        for lv in LV:
            for x in ('F1', 'recall', 'test_FPR'):
                a, b = (M[0], lv, '35-49 (all)', x), (other, lv, '35-49 (all)', x)
                r = {'comparison': f'{M[0]} minus {other}', 'level': LVTXT[lv], 'metric': x, 'difference': pt[a] - pt[b]}
                r['row_low'], r['row_high'] = np.percentile(D[a] - D[b], [2.5, 97.5])
                r['cluster_low'], r['cluster_high'] = np.percentile(C[a] - C[b], [2.5, 97.5])
                dif.append(r)
    pd.DataFrame(rec).to_csv(outs[0], index=False)
    pd.DataFrame(dif).to_csv(outs[1], index=False)
    pd.set_option('display.width', 250, 'display.max_columns', 40)
    print(pd.DataFrame(rec).drop(columns=[c for c in rec[0] if c.startswith(('precision_', 'recall_', 'test_FPR_'))]).round(4).to_string())
    print(pd.DataFrame(dif).round(4).to_string())


if __name__ == '__main__':
    main()

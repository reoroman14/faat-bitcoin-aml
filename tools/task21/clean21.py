# -*- coding: utf-8 -*-
# Task 21, parts C1 and D: clean test metrics. Copy of tools\task20\clean20.py (the 'rev1' path for P2), generalised to the ratio grid.
#   python clean21.py <P2|P3>
#       precision, recall, F1 and test FPR at validation FPR 0.5%, 1%, 2%, and AUPRC, on the test rows (P2 steps 35-49; P3 steps 25-34).
#       95% intervals: the task-9 bootstrap (tools\task09\bootstrap: resample_counts, AP, imported unchanged; rows resampled within steps,
#       1,000 resamples, RandomState(1)). P2 uses the random stream of task 9 exactly: the test rows in the order of
#       src\final\evalcommon.Data and, in every resample, a second draw for the 500 sampled rows (not used here), as task 20 'rev1'.
#       Models: P2 CS-XGBoost, V2-FAAT and licit ratio 0, 0.10, 0.25, 0.50, 1, seeds 1-3 (mean and sd over seeds); P3 CS-XGBoost-P3,
#       V2-FAAT-solo-P3, the selected ratio on P3 and V2-FAAT-bal-P3.
#       Checks: P2 CS-XGBoost and V2-FAAT equal task 9 (data\final\eval\bootstrap_ci.csv); ratio 0 and 1 equal task 20
#       (data\v20\clean_P2_rev1.csv; P3: data\v20\clean_P3.csv).
#       Output: data\v21\clean_<split>.csv, clean_<split>_seeds.csv
# Refuses to overwrite.
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task21')
sys.path.insert(1, r'D:\BitcoinAML_SGNN\tools\task09')
from ev21 import base, model_scores, p2_models  # noqa: E402
from t21 import LV, LVTXT, ROOT, V20, V21, refuse_if_exists, thresholds  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def clean(split):
    outs = [os.path.join(V21, f'clean_{split}.csv'), os.path.join(V21, f'clean_{split}_seeds.csv')]
    refuse_if_exists(*outs)
    from sklearn.metrics import average_precision_score
    from bootstrap import AP, resample_counts
    if split == 'P2':
        models = p2_models()
    else:
        from far21 import p3_models
        models = p3_models()
    keys = list(models)
    c = base()
    sstep = None
    if split == 'P2':
        from final.evalcommon import Data
        d = Data()
        pos = pd.Series(np.arange(len(c['tree_index'])), index=c['tree_index'])
        m = pos.loc[d.tree_index[d.test]].values
        assert (c['step'][m] == d.step).all() and (c['y'][m].astype(int) == d.y.astype(int)).all()
        y, step, sstep = d.y.astype(int), d.step, d.sample.step.values - 35
    else:
        m = (c['step'] >= 25) & (c['step'] <= 34)
        y, step = c['y'][m].astype(int), c['step'][m]
    ill, lic = (y == 1).astype(float), (y == 0).astype(float)
    S = {k: model_scores(k)[m] for k in keys}
    th = {k: thresholds(k) for k in keys}
    F = {(k, lv): S[k] >= th[k][lv] for k in keys for lv in LV}
    ap = {k: AP(y, S[k]) for k in keys}

    def stats(w):
        o = {}
        wi, wl = w * ill, w * lic
        ni, nl = wi.sum(), wl.sum()
        for k in keys:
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
    for k in keys:
        assert abs(pt[(k, '', 'AUPRC')] - average_precision_score(y, S[k])) < 1e-12
    rng, qk = np.random.RandomState(1), list(pt)
    D = []
    for _ in range(1000):
        w = resample_counts(rng, step)
        if sstep is not None:
            resample_counts(rng, sstep)
        o = stats(w)
        D.append([o[q] for q in qk])
    D = dict(zip(qk, np.array(D).T))
    rec = []
    for k in keys:
        for lv in LV:
            n_, r_, s_ = models[k]
            r = {'split': split, 'model': n_, 'ratio': r_, 'seed': s_, 'model_key': k, 'level': LVTXT[lv], 'threshold': th[k][lv],
                 'test_rows': len(y), 'illicit_test_rows': int(ill.sum())}
            for x in ('precision', 'recall', 'F1', 'test_FPR'):
                r[x] = pt[(k, lv, x)]
                r[x + '_low'], r[x + '_high'] = np.percentile(D[(k, lv, x)], [2.5, 97.5])
            r['AUPRC'] = pt[(k, '', 'AUPRC')]
            r['AUPRC_low'], r['AUPRC_high'] = np.percentile(D[(k, '', 'AUPRC')], [2.5, 97.5])
            rec.append(r)
    d = pd.DataFrame(rec)
    d.to_csv(outs[0], index=False)
    new = d[d.seed.notna()]
    agg = new.groupby(['model', 'ratio', 'level'])[['precision', 'recall', 'F1', 'test_FPR', 'AUPRC']].agg(['mean', 'std', 'count'])
    agg.columns = [f'{a}_{b}' for a, b in agg.columns]
    agg.reset_index().to_csv(outs[1], index=False)
    pd.set_option('display.width', 250, 'display.max_columns', 40)
    print(d[['model', 'seed', 'level', 'threshold', 'precision', 'recall', 'F1', 'F1_low', 'F1_high', 'test_FPR', 'AUPRC']].round(4).to_string())
    print(agg.round(4).to_string())
    # checks against task 9 and task 20
    worst = 0.0
    ref = pd.read_csv(os.path.join(V20, 'clean_P2_rev1.csv' if split == 'P2' else 'clean_P3.csv'))
    for k in keys:
        q = ref[ref.model_key == k]
        if not len(q):
            continue
        for lv in LV:
            o, n = q[q.level == LVTXT[lv]].iloc[0], d[(d.model_key == k) & (d.level == LVTXT[lv])].iloc[0]
            for col in ('F1', 'F1_low', 'F1_high', 'test_FPR', 'AUPRC', 'AUPRC_low', 'AUPRC_high'):
                worst = max(worst, abs(o[col] - n[col]))
    print(f'largest difference to task 20 ({"clean_P2_rev1" if split == "P2" else "clean_P3"}.csv; F1, test FPR, AUPRC and intervals): {worst:.2e}')
    if split == 'P2':
        b = pd.read_csv(os.path.join(ROOT, 'data', 'final', 'eval', 'bootstrap_ci.csv'), keep_default_na=False)
        w9 = 0.0
        for k, name in (('csxgb', 'CS-XGB'), ('v2r2', 'V2_r2 alone')):
            for lv in LV:
                q = b[(b.model == name) & (b.level == lv) & (b.metric == 'F1')].iloc[0]
                r = d[(d.model_key == k) & (d.level == LVTXT[lv])].iloc[0]
                w9 = max(w9, abs(q.estimate - r.F1), abs(q.ci_low - r.F1_low), abs(q.ci_high - r.F1_high))
        print(f'largest difference to task 9 (F1 and its interval): {w9:.2e}')


if __name__ == '__main__':
    clean(sys.argv[1])

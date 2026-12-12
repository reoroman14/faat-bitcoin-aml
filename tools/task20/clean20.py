# -*- coding: utf-8 -*-
# Task 20, parts B.1 and D: clean test metrics.
#   python clean20.py <split>
#       precision, recall, F1 and test FPR at validation FPR 0.5%, 1%, 2%, and AUPRC, on the test rows of the split (P2 steps 35-49; P3 steps
#       25-34). 95% intervals: the task-9 bootstrap (rows resampled within steps, 1,000 resamples, RandomState(1); tools\task09\bootstrap:
#       resample_counts, AP, imported unchanged; the code is tools\task19\p1.clean). Models: P2 CS-XGBoost, V2-FAAT, V2-FAAT-solo and
#       V2-FAAT-bal seeds 1-3; P3 CS-XGBoost-P3, V2-FAAT-solo-P3 (= task-19 V2-FAAT-P3), V2-FAAT-bal-P3. Mean and standard deviation (ddof 1)
#       over the three seeds of the new P2 models. Check (P2): CS-XGBoost and V2-FAAT equal data\final\eval\bootstrap_ci.csv (task 9).
#       Output: data\v20\clean_<split>.csv, clean_<split>_seeds.csv
#   python clean20.py P2 rev1
#       the same, with the resamples of task 9 exactly: the P2 test rows in the order of src\final\evalcommon.Data, and in every resample a
#       second draw for the 500 sampled rows (tools\task09\bootstrap.main draws the clean rows and the sampled rows alternately from one
#       RandomState(1)); the second draw is not used here. Then the intervals of CS-XGBoost and V2-FAAT equal task 9 exactly.
#       Output: data\v20\clean_P2_rev1.csv, clean_P2_rev1_seeds.csv
# Refuses to overwrite.
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task20')
sys.path.insert(1, r'D:\BitcoinAML_SGNN\tools\task09')
from ev20 import P2_MODELS, P3_MODELS, base, model_scores  # noqa: E402
from t20 import LV, LVTXT, ROOT, V20, refuse_if_exists, thresholds  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def clean(split, rev=''):
    sfx = f'_{rev}' if rev else ''
    outs = [os.path.join(V20, f'clean_{split}{sfx}.csv'), os.path.join(V20, f'clean_{split}{sfx}_seeds.csv')]
    refuse_if_exists(*outs)
    from sklearn.metrics import average_precision_score
    from bootstrap import AP, resample_counts
    models = P2_MODELS if split == 'P2' else P3_MODELS
    keys = list(models)
    c = base()
    lo, hi = (35, 49) if split == 'P2' else (25, 34)
    m = (c['step'] >= lo) & (c['step'] <= hi)
    y, step = c['y'][m].astype(int), c['step'][m]
    sstep = None
    if rev == 'rev1':
        assert split == 'P2'
        from final.evalcommon import Data
        d = Data()
        pos = pd.Series(np.arange(len(c['tree_index'])), index=c['tree_index'])
        m = pos.loc[d.tree_index[d.test]].values
        assert (c['step'][m] == d.step).all() and (c['y'][m].astype(int) == d.y.astype(int)).all()
        y, step, sstep = d.y.astype(int), d.step, d.sample.step.values - 35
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
    D = np.array(D)
    D = dict(zip(qk, D.T))
    rec = []
    for k in keys:
        for lv in LV:
            r = {'split': split, 'model': models[k][0], 'seed': models[k][1], 'model_key': k, 'level': LVTXT[lv], 'threshold': th[k][lv],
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
    agg = new.groupby(['model', 'level'])[['precision', 'recall', 'F1', 'test_FPR', 'AUPRC']].agg(['mean', 'std', 'count'])
    agg.columns = [f'{a}_{b}' for a, b in agg.columns]
    agg.reset_index().to_csv(outs[1], index=False)
    pd.set_option('display.width', 250, 'display.max_columns', 40)
    print(d[['model', 'seed', 'level', 'threshold', 'precision', 'recall', 'F1', 'F1_low', 'F1_high', 'test_FPR', 'AUPRC']].round(4).to_string())
    print(agg.round(4).to_string())
    if split == 'P2':
        # check against task 9 (data\final\eval\bootstrap_ci.csv)
        b = pd.read_csv(os.path.join(ROOT, 'data', 'final', 'eval', 'bootstrap_ci.csv'), keep_default_na=False)
        worst = 0.0
        for k, name in (('csxgb', 'CS-XGB'), ('v2r2', 'V2_r2 alone')):
            for lv in LV:
                q = b[(b.model == name) & (b.level == lv.replace('fpr', 'fpr')) & (b.metric == 'F1')]
                r = d[(d.model_key == k) & (d.level == LVTXT[lv])].iloc[0]
                assert len(q) == 1, (name, lv)
                q = q.iloc[0]
                x = max(abs(q.estimate - r.F1), abs(q.ci_low - r.F1_low), abs(q.ci_high - r.F1_high))
                worst = max(worst, x)
                print(f'task-9 check {name} {LVTXT[lv]}: F1 {q.estimate:.6f} [{q.ci_low:.6f}, {q.ci_high:.6f}] here {r.F1:.6f} '
                      f'[{r.F1_low:.6f}, {r.F1_high:.6f}]')
        print(f'largest difference to task 9 (F1 and its interval): {worst:.2e}')


if __name__ == '__main__':
    clean(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else '')

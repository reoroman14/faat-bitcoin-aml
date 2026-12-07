# -*- coding: utf-8 -*-
# Task 9, step 4: bootstrap confidence intervals (1,000 resamples, seed 1, 95% percentile intervals).
#   - Clean part: the 97,756 P2 test rows are resampled with replacement WITHIN each time step (row counts per step
#     fixed). Every model uses the same resamples, so differences between models are paired.
#   - Attack part: the 500 sampled illicit rows are resampled with replacement within each time step, independently of
#     the clean part; every model uses the same resamples. Recall after the strongest attack (best of S1/S2/S3, K=10)
#     has the task-8 definition: for each step, (flagged illicit test rows of the resample) x (1 - success rate of the
#     step's resampled flagged sample rows), summed over the steps and divided by the illicit test rows of the
#     resample; a step without resampled flagged rows takes the overall success rate. recall_after_sample = the share of
#     the (resampled) 500 rows that are flagged and not evaded, without extrapolation.
#   - Differences: RSE main minus each other model, per resample.
# Models, scores, thresholds and attacks are fixed: the intervals measure test-sampling uncertainty, not training
# seeds. Point estimates are the values on the original rows.
# Outputs: data\final\eval\bootstrap_ci.csv, bootstrap_diff.csv, bootstrap_draws.npz. Refuses to overwrite.
import os
import sys
import time

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from final.common import EVAL, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

B, SEED = 1000, 1


def resample_counts(rng, step):
    # number of times each row is drawn, resampling within each step
    c = np.zeros(len(step), dtype=np.float64)
    for s in np.unique(step):
        k = np.where(step == s)[0]
        c[k] = np.bincount(rng.randint(0, len(k), len(k)), minlength=len(k))
    return c


class AP:
    # weighted average precision (sklearn definition: ties share one threshold) with the sort done once
    def __init__(self, y, score):
        self.o = np.argsort(-score, kind='mergesort')
        s = score[self.o]
        self.end = np.r_[np.where(s[1:] != s[:-1])[0], len(s) - 1]
        self.y = y[self.o].astype(np.float64)

    def __call__(self, w):
        w = w[self.o]
        tp = np.cumsum(w * self.y)[self.end]
        n = np.cumsum(w)[self.end]
        p = np.divide(tp, n, out=np.zeros_like(tp), where=n > 0)
        return float((np.diff(np.r_[0.0, tp]) * p).sum() / tp[-1])


def main():
    from sklearn.metrics import average_precision_score
    from final.evalcommon import Data, LEVELS, MAIN, clean_metrics, recall_after
    outs = [os.path.join(EVAL, f) for f in ('bootstrap_ci.csv', 'bootstrap_diff.csv', 'bootstrap_draws.npz')]
    refuse_if_exists(*outs)
    t0 = time.time()
    d = Data()
    y, step = d.y, d.step
    ill, lic = (y == 1).astype(float), (y == 0).astype(float)
    steps = np.arange(35, 50)
    sidx = step - 35
    att = {m: d.attack_scores(m) for m in MAIN}
    sstep = d.sample.step.values - 35
    for m in MAIN:
        assert (att[m].address.values == d.sample.address.values).all()
    ap = {m: AP(y, d.test_score(m)) for m in MAIN}
    point, draws = {}, {}
    flag = {(m, lv): (d.test_score(m) >= d.thr[(m, lv)]) for m in MAIN for lv in LEVELS}
    sf = {(m, lv): (att[m].score_clean.values >= d.thr[(m, lv)]) for m in MAIN for lv in LEVELS}
    se = {(m, lv): sf[(m, lv)] & (att[m].best.values < d.thr[(m, lv)]) for m in MAIN for lv in LEVELS}

    def stats(w, v):
        # all statistics for clean row weights w and sample row weights v
        out = {}
        i_s = np.bincount(sidx, w * ill, 15)
        wi, wl = w * ill, w * lic
        nl = wl.sum()
        ns = v.sum()
        for m in MAIN:
            out[(m, '', 'AUPRC')] = ap[m](w)
            for lv in LEVELS:
                f = flag[(m, lv)]
                tp, fp = wi[f].sum(), wl[f].sum()
                out[(m, lv, 'F1')] = 2 * tp / max(tp + fp + i_s.sum(), 1e-12)
                out[(m, lv, 'FPR')] = fp / nl
                out[(m, lv, 'recall')] = tp / i_s.sum()
                f_s = np.bincount(sidx, wi * f, 15)
                a_s = np.bincount(sstep, v * sf[(m, lv)], 15)
                e_s = np.bincount(sstep, v * se[(m, lv)], 15)
                overall = e_s.sum() / a_s.sum() if a_s.sum() else 0.0
                rate = np.divide(e_s, a_s, out=np.full(15, overall), where=a_s > 0)
                out[(m, lv, 'recall_after')] = (f_s * (1 - rate)).sum() / i_s.sum()
                out[(m, lv, 'recall_after_sample')] = (a_s.sum() - e_s.sum()) / ns
        return out

    point = stats(np.ones(len(y)), np.ones(len(sstep)))
    # check the point estimates against the reference implementations
    for m in MAIN:
        s = d.test_score(m)
        assert abs(point[(m, '', 'AUPRC')] - average_precision_score(y, s)) < 1e-12
        for lv in LEVELS:
            r = clean_metrics(y, s, d.thr[(m, lv)])
            assert abs(r['F1'] - point[(m, lv, 'F1')]) < 1e-12 and abs(r['FPR_licit'] - point[(m, lv, 'FPR')]) < 1e-12
            ra = recall_after(d, s, att[m], 'best', d.thr[(m, lv)])
            assert abs(ra[1] - point[(m, lv, 'recall_after')]) < 1e-12
            assert abs(ra[4] - point[(m, lv, 'recall_after_sample')]) < 1e-12
    keys = list(point)
    rng = np.random.RandomState(SEED)
    D = np.empty((B, len(keys)))
    for b in range(B):
        st = stats(resample_counts(rng, step), resample_counts(rng, sstep))
        D[b] = [st[k] for k in keys]
        if (b + 1) % 100 == 0:
            print(f'{b + 1}/{B} ({time.time() - t0:.0f} s)', flush=True)
    draws = {k: D[:, j] for j, k in enumerate(keys)}
    rows = []
    for k in keys:
        lo, hi = np.percentile(draws[k], [2.5, 97.5])
        rows.append({'model': k[0], 'level': k[1], 'threshold': d.thr.get((k[0], k[1]), np.nan), 'metric': k[2],
                     'estimate': point[k], 'ci_low': lo, 'ci_high': hi, 'boot_mean': draws[k].mean(),
                     'boot_sd': draws[k].std(ddof=1)})
    diff = []
    for m in MAIN:
        if m == 'RSE main':
            continue
        for lv, met in [('', 'AUPRC')] + [(lv, x) for x in ('F1', 'FPR', 'recall_after', 'recall_after_sample')
                                          for lv in LEVELS]:
            x = draws[('RSE main', lv, met)] - draws[(m, lv, met)]
            lo, hi = np.percentile(x, [2.5, 97.5])
            diff.append({'comparison': f'RSE main - {m}', 'other': m, 'level': lv, 'metric': met,
                         'difference': point[('RSE main', lv, met)] - point[(m, lv, met)], 'ci_low': lo,
                         'ci_high': hi, 'excludes_0': bool(lo > 0 or hi < 0)})
    pd.DataFrame(rows).to_csv(outs[0], index=False)
    pd.DataFrame(diff).to_csv(outs[1], index=False)
    np.savez_compressed(outs[2], draws=D, keys=np.array(['|'.join(k) for k in keys]))
    pd.set_option('display.width', 200)
    print(pd.DataFrame(rows).to_string())
    print(pd.DataFrame(diff).to_string())


if __name__ == '__main__':
    main()

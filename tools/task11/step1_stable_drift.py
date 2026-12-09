# -*- coding: utf-8 -*-
# Task 11, step 1: results split into the stable (35-42) and the drift (43-49) test steps, from saved scores and attacks.
# Recall after attack: task-8 definition (final.evalcommon.recall_after, per-step success on the sample times the flagged
# illicit rows of the step) limited to the period; strongest of S1-S3. A step with flagged illicit rows but no attacked row
# takes the success rate of the period. Interval: cluster bootstrap of task 9 (tools\task09\bootstrap_cluster: groups of
# linked addresses within each step; test rows and the 500 sampled rows resampled independently), 10,000 resamples,
# RandomState(1), 2.5 and 97.5 percentiles. Checks: all-step values equal task 10 (step5.csv); the first 1,000 resamples
# over all steps reproduce the saved task-9 cluster intervals. Output: data\v13\stable_drift.csv.
import time

from common import LV, MODELS, REVIEW_EVAL, ROBUST, FINAL, out

import os
import numpy as np
import pandas as pd
from bootstrap_cluster import ClusterSampler, clusters
from final.evalcommon import Data, recall_after

B, SEED = 10000, 1
PER = {'stable': (35, 42), 'drift': (43, 49), 'all': (35, 49)}


def main():
    path = out('stable_drift.csv')
    t0 = time.time()
    d = Data()
    y, step = d.y, d.step
    ill = y == 1
    z = np.load(os.path.join(ROBUST, 'eval', 'base_scores.npz'), allow_pickle=True)
    tree = d.tree_index[d.test]
    cl = clusters(step, z['address'][d.test])
    pos = pd.Series(np.arange(len(tree)), index=tree).loc[d.sample.tree_index.values].values
    s_cl, sst = cl[pos], d.sample.step.values
    att = {m: d.attack_scores(m) for m in MODELS}
    s5 = pd.read_csv(os.path.join(REVIEW_EVAL, 'step5.csv'))
    s5 = s5[s5.setting == 'best'].set_index(['model', 'level'])
    keys = [(m, lv) for m in MODELS for lv in LV]
    rows = []
    for m, lv in keys:
        t, sc = d.thr[(m, lv)], d.test_score(m)
        for per, (lo, hi) in PER.items():
            k = (step >= lo) & (step <= hi)
            f = sc >= t
            tp, fp, ni, nl = (f & ill & k).sum(), (f & ~ill & k).sum(), (ill & k).sum(), (~ill & k).sum()
            rb, ra, succ, n, _ = recall_after(d, sc, att[m], 'best', t, lo, hi)
            a = att[m]
            q = (a.score_clean >= t) & (a.step >= lo) & (a.step <= hi)
            rows.append({'model': m, 'level': LV[lv], 'period': per, 'steps': f'{lo}-{hi}', 'illicit_rows': int(ni),
                         'licit_rows': int(nl), 'illicit_flagged': int(tp), 'test_FPR': fp / nl,
                         'clean_precision': tp / (tp + fp) if tp + fp else np.nan, 'clean_F1': 2 * tp / (tp + fp + ni),
                         'recall_before': rb, 'recall_after': ra, 'attack_success': succ, 'attacked_rows': n,
                         'attacked_groups': len(np.unique(s_cl[q.values])),
                         'illicit_groups': len(np.unique(cl[ill & k]))})
            if per == 'all':
                r = s5.loc[(m, lv)]
                assert max(abs(r.recall_after - ra), abs(r.recall_before - rb), abs(r.test_FPR - fp / nl),
                           abs(r.clean_F1 - rows[-1]['clean_F1'])) < 1e-9, (m, lv)
    print('all-step values equal task 10', flush=True)
    # bootstrap
    il = np.where(ill)[0]
    il = il[np.argsort(step[il], kind='stable')]
    S1 = np.eye(15)[step[il] - 35].T
    F = np.stack([(d.test_score(m) >= d.thr[k])[il] for k in keys for m in [k[0]]], 1).astype(float)
    S2 = np.eye(15)[sst - 35].T
    SF = np.stack([att[m].score_clean.values >= d.thr[(m, lv)] for m, lv in keys], 1).astype(float)
    SE = np.stack([(att[m].score_clean.values >= d.thr[(m, lv)]) & (att[m].best.values < d.thr[(m, lv)])
                   for m, lv in keys], 1).astype(float)
    bound = np.flatnonzero(np.r_[True, np.diff(step[il]) > 0])
    assert len(bound) == 15
    idx = {p: np.arange(lo - 35, hi - 34) for p, (lo, hi) in PER.items()}

    def stat(w, v):
        wi = w[il]
        f_s = np.add.reduceat(wi[:, None] * F, bound, axis=0)
        i_s = np.add.reduceat(wi, bound)
        a_s, e_s = S2 @ (v[:, None] * SF), S2 @ (v[:, None] * SE)
        o = []
        for p in PER:
            j = idx[p]
            A, E = a_s[j], e_s[j]
            tot = A.sum(0)
            ov = np.divide(E.sum(0), tot, out=np.zeros(len(keys)), where=tot > 0)
            rate = np.divide(E, A, out=np.tile(ov, (len(j), 1)), where=A > 0)
            o.append((f_s[j] * (1 - rate)).sum(0) / i_s[j].sum())
        return np.array(o)

    p0 = stat(np.ones(len(y)), np.ones(len(sst)))
    df = pd.DataFrame(rows).set_index(['model', 'level', 'period'])
    for a, p in enumerate(PER):
        for b, (m, lv) in enumerate(keys):
            assert abs(p0[a, b] - df.loc[(m, LV[lv], p), 'recall_after']) < 1e-9
    A, S = ClusterSampler(step, cl), ClusterSampler(sst, s_cl)
    rng = np.random.RandomState(SEED)
    D = np.empty((B,) + p0.shape)
    for i in range(B):
        w = A.counts(rng)
        D[i] = stat(w, S.counts(rng))
        if (i + 1) % 2000 == 0:
            print(i + 1, f'{time.time() - t0:.0f} s', flush=True)
    c9 = pd.read_csv(os.path.join(FINAL, 'eval', 'bootstrap_cluster_ci.csv'))
    c9 = c9[c9.metric == 'recall_after'].set_index(['model', 'level'])
    lo9, hi9 = np.percentile(D[:1000, 2], [2.5, 97.5], axis=0)
    dmax = max(max(abs(lo9[b] - c9.loc[k, 'ci_low']), abs(hi9[b] - c9.loc[k, 'ci_high'])) for b, k in enumerate(keys))
    print(f'first 1,000 resamples against the saved task-9 intervals: largest difference {dmax:.1e}')
    assert dmax < 1e-9
    assert not np.isnan(D).any()
    lo, hi = np.percentile(D, [2.5, 97.5], axis=0)
    for a, p in enumerate(PER):
        for b, (m, lv) in enumerate(keys):
            df.loc[(m, LV[lv], p), ['ci_low', 'ci_high']] = lo[a, b], hi[a, b]
    df['bootstrap_resamples'], df['seed'] = B, SEED
    df.reset_index().to_csv(path, index=False)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    print(df.drop(columns=['bootstrap_resamples', 'seed', 'steps', 'clean_precision']).round(4).to_string())
    print(f'{time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()

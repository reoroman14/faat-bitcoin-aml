# -*- coding: utf-8 -*-
# Task 10, step 1: paired cluster tests RSE main - V2_r2 alone, from saved task 8 / task 9 outputs only.
# Statistics at the three validation FPR levels: clean F1 on the P2 test rows; recall after the strongest attack (S1, S2, S3)
# at K=10 (task-8 definition: per-step success rate on the 500-row sample times the flagged illicit test rows of the step).
# Bootstraps, B = 10,000 resamples each, numpy RandomState(1):
#   cluster      as task 9 (tools\task09\bootstrap_cluster: clusters, ClusterSampler, imported): whole groups of linked
#                addresses are resampled within each time step, separately for the test rows (clean part) and for the 500
#                attacked rows
#   two_level    the same groups, then rows with replacement inside every sampled copy of a group (a group drawn c times
#                with n rows gives c x n row draws)
#   joint        extra check: as cluster, but the attacked rows take the weight of their group in the test-row resample
#                (the clean and the attacked part are not resampled independently)
# Interval: 2.5 and 97.5 percentiles. Two-sided p = min(1, 2 min(#(d* <= 0) + 1, #(d* >= 0) + 1) / (B + 1)).
# Also: p_centred = share of resamples with |d* - d| >= |d| (+1 correction), less sensitive to a skewed distribution.
# "clear" = the 95% interval excludes 0 in the cluster AND the two-level bootstrap. The resamples in which the sign of the
# difference is the one observed are reported as well. Output: data\review\eval\step1_paired.csv (refuses to overwrite).
import os
import sys
import time

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task09')
from review.common import EVAL, ROBUST, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

B, SEED = 10000, 1
PAIR = ('RSE main', 'V2_r2 alone')
LV = ('fpr0.005', 'fpr0.01', 'fpr0.02')


class TwoLevel:
    # groups resampled within each step, then rows with replacement inside each sampled group
    def __init__(self, step, cl):
        self.n = len(step)
        self.groups = []
        for s in np.unique(step):
            k = np.where(step == s)[0]
            code, u = pd.factorize(cl[k])
            order = np.argsort(code, kind='stable')
            size = np.bincount(code)
            start = np.concatenate([[0], np.cumsum(size)[:-1]])
            self.groups.append((k[order], size, start, len(u)))

    def counts(self, rng):
        w = np.zeros(self.n)
        for k, size, start, m in self.groups:
            c = np.bincount(rng.randint(0, m, m), minlength=m)
            q = np.repeat(np.arange(m), c * size)
            pos = start[q] + (rng.random_sample(len(q)) * size[q]).astype('int64')
            w[k] = np.bincount(pos, minlength=len(k))
        return w


def main():
    out = os.path.join(EVAL, 'step1_paired.csv')
    refuse_if_exists(out)
    from bootstrap_cluster import ClusterSampler, clusters
    from final.evalcommon import Data
    t0 = time.time()
    d = Data()
    z = np.load(os.path.join(ROBUST, 'eval', 'base_scores.npz'), allow_pickle=True)
    y, step, tree = d.y, d.step, d.tree_index[d.test]
    cl = clusters(step, z['address'][d.test])
    pos = pd.Series(np.arange(len(tree)), index=tree).loc[d.sample.tree_index.values].values
    s_cl, sst = cl[pos], d.sample.step.values
    ill = y == 1
    print(f'{len(y)} test rows in {len(np.unique(cl))} groups; {ill.sum()} illicit rows in {len(np.unique(cl[ill]))} '
          f'groups; {len(sst)} sampled rows in {len(np.unique(s_cl))} groups', flush=True)
    att = {m: d.attack_scores(m) for m in PAIR}
    # rows of the weighted sums: the statistics need only weighted totals, so 0/1 columns are stacked and multiplied
    sidx, sstep = step - 35, sst - 35
    S1, S2 = np.eye(15)[sidx].T, np.eye(15)[sstep].T
    wi0, wl0 = ill.astype(float), (~ill).astype(float)
    cols, scols = {}, {}
    for m in PAIR:
        sc = d.test_score(m)
        for lv in LV:
            t = d.thr[(m, lv)]
            f = sc >= t
            a = att[m]
            sf = a.score_clean.values >= t
            cols[(m, lv)] = (np.where(f & ~ill)[0], S1[:, f & ill], np.where(f & ill)[0])
            scols[(m, lv)] = (S2 * sf, S2 * (sf & (a.best.values < t)))

    def stats(w, v):
        ni = w[ill].sum()
        o = []
        r = {}
        for key in cols:
            fpi, S, tpi = cols[key]
            f_s = S @ w[tpi]
            tp, fp = f_s.sum(), w[fpi].sum()
            A, E = scols[key]
            a_s, e_s = A @ v, E @ v
            overall = e_s.sum() / a_s.sum() if a_s.sum() else 0.0
            rate = np.divide(e_s, a_s, out=np.full(15, overall), where=a_s > 0)
            r[key] = (2 * tp / (tp + fp + ni), (f_s * (1 - rate)).sum() / ni)
        for j in (0, 1):
            for lv in LV:
                o.append(r[(PAIR[0], lv)][j] - r[(PAIR[1], lv)][j])
        return np.array(o), r

    point, vals = stats(np.ones(len(y)), np.ones(len(sst)))
    # check against task 9
    b = pd.read_csv(r'D:\BitcoinAML_SGNN\data\final\eval\bootstrap_cluster_diff.csv')
    b = b[b.other == PAIR[1]].set_index(['metric', 'level'])
    for j, met in enumerate(('F1', 'recall_after')):
        for k, lv in enumerate(LV):
            assert abs(point[3 * j + k] - b.loc[(met, lv), 'difference']) < 1e-9
    rows = []
    for kind in ('cluster', 'two_level', 'joint'):
        rng = np.random.RandomState(SEED)
        A = TwoLevel(step, cl) if kind == 'two_level' else ClusterSampler(step, cl)
        S = TwoLevel(sst, s_cl) if kind == 'two_level' else ClusterSampler(sst, s_cl)
        D = np.empty((B, 6))
        for i in range(B):
            w = A.counts(rng)
            v = w[pos] if kind == 'joint' else S.counts(rng)
            D[i] = stats(w, v)[0]
        for j, met in enumerate(('F1', 'recall_after')):
            for k, lv in enumerate(LV):
                x, p0 = D[:, 3 * j + k], point[3 * j + k]
                lo, hi = np.percentile(x, [2.5, 97.5])
                rows.append({'bootstrap': kind, 'metric': met, 'level': lv, 'RSE_main': vals[(PAIR[0], lv)][j],
                             'V2_r2': vals[(PAIR[1], lv)][j], 'difference': p0, 'ci_low': lo, 'ci_high': hi,
                             'p_two_sided': min(1.0, 2 * (min((x <= 0).sum(), (x >= 0).sum()) + 1) / (B + 1)),
                             'p_centred': ((np.abs(x - p0) >= abs(p0)).sum() + 1) / (B + 1),
                             'excludes_0': bool(lo > 0 or hi < 0), 'resamples': B, 'seed': SEED})
        print(kind, f'{time.time() - t0:.0f} s', flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(out, index=False)
    print(r.round(4).to_string())


if __name__ == '__main__':
    main()

# -*- coding: utf-8 -*-
# Task 9, step 4 (sensitivity, the main intervals are those of bootstrap.py): the same bootstrap, but whole clusters of
# rows are resampled within each time step instead of single rows. Many illicit rows of a step are inputs or outputs of the
# same transactions and get nearly the same score, so single rows are not independent and the row bootstrap can be too
# narrow. Cluster = the labelled test rows of one step linked through shared transactions (connected components of the
# address-transaction graph restricted to the labelled test rows of the step).
# Same seed (1), 1,000 resamples, the statistics of bootstrap.py (copied), clean part and 500-row part independent.
# Outputs: data\final\eval\bootstrap_cluster_diff.csv, bootstrap_cluster_ci.csv. Refuses to overwrite.
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from final.common import EVAL, ROBUST, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from scipy.sparse.csgraph import connected_components  # noqa: E402

B, SEED = 1000, 1


def clusters(step, addr):
    # cluster label of every test row (labels are unique over steps)
    from attack.data import load_edges
    e = load_edges()
    out = np.full(len(step), -1, dtype='int64')
    base = 0
    for t in np.unique(step):
        k = np.where(step == t)[0]
        pos = pd.Series(np.arange(len(k)), index=addr[k])
        q = e.loc[(e.time_step == t) & e.address.isin(pos.index), ['address', 'txId']].drop_duplicates()
        r = pos.loc[q.address.values].values
        c, u = pd.factorize(q.txId.values)
        n = len(k) + len(u)
        A = sp.coo_matrix((np.ones(len(r)), (r, c + len(k))), shape=(n, n))
        lab = connected_components(A, directed=False)[1][:len(k)]
        lab = pd.factorize(lab)[0]
        out[k] = lab + base
        base += lab.max() + 1
    return out


class ClusterSampler:
    def __init__(self, step, cl):
        self.n = len(step)
        self.groups = []
        for s in np.unique(step):
            k = np.where(step == s)[0]
            code, u = pd.factorize(cl[k])
            self.groups.append((k, code, len(u)))

    def counts(self, rng):
        w = np.zeros(self.n)
        for k, code, m in self.groups:
            w[k] = np.bincount(rng.randint(0, m, m), minlength=m)[code]
        return w


def main():
    from final.evalcommon import Data, LEVELS, MAIN
    outs = [os.path.join(EVAL, f) for f in ('bootstrap_cluster_diff.csv', 'bootstrap_cluster_ci.csv')]
    refuse_if_exists(*outs)
    d = Data()
    z = np.load(os.path.join(ROBUST, 'eval', 'base_scores.npz'), allow_pickle=True)
    addr, tree = z['address'][d.test], d.tree_index[d.test]
    y, step = d.y, d.step
    cl = clusters(step, addr)
    s_cl = pd.Series(cl, index=tree).loc[d.sample.tree_index.values].values
    sst = d.sample.step.values
    ill = y == 1
    print('test rows', len(y), 'clusters', len(np.unique(cl)), '| illicit rows', ill.sum(), 'in',
          len(np.unique(cl[ill])), 'clusters | sampled rows', len(s_cl), 'in', len(np.unique(s_cl)), 'clusters')
    t = pd.DataFrame({'step': step[ill], 'cl': cl[ill]}).groupby('step').cl.agg(
        ['size', 'nunique', lambda v: v.value_counts().iloc[0]])
    t.columns = ['illicit_rows', 'clusters', 'largest_cluster']
    ts = pd.DataFrame({'step': sst, 'cl': s_cl}).groupby('step').cl.agg(['size', 'nunique'])
    t['sampled_rows'], t['sampled_clusters'] = ts['size'], ts['nunique']
    print(t.to_string())
    att = {m: d.attack_scores(m) for m in MAIN}
    sidx, sstep = step - 35, sst - 35
    wi0, wl0 = ill.astype(float), (~ill).astype(float)
    flag = {(m, lv): d.test_score(m) >= d.thr[(m, lv)] for m in MAIN for lv in LEVELS}
    sf = {(m, lv): att[m].score_clean.values >= d.thr[(m, lv)] for m in MAIN for lv in LEVELS}
    se = {(m, lv): sf[(m, lv)] & (att[m].best.values < d.thr[(m, lv)]) for m in MAIN for lv in LEVELS}

    def stats(w, v):
        out = {}
        wi, wl = w * wi0, w * wl0
        ni = wi.sum()
        for m in MAIN:
            for lv in LEVELS:
                f = flag[(m, lv)]
                tp, fp = wi[f].sum(), wl[f].sum()
                out[(m, lv, 'F1')] = 2 * tp / (tp + fp + ni)
                out[(m, lv, 'FPR')] = fp / wl.sum()
                f_s = np.bincount(sidx, wi * f, 15)
                a_s = np.bincount(sstep, v * sf[(m, lv)], 15)
                e_s = np.bincount(sstep, v * se[(m, lv)], 15)
                overall = e_s.sum() / a_s.sum() if a_s.sum() else 0.0
                rate = np.divide(e_s, a_s, out=np.full(15, overall), where=a_s > 0)
                out[(m, lv, 'recall_after')] = (f_s * (1 - rate)).sum() / ni
        return out

    point = stats(np.ones(len(y)), np.ones(len(sst)))
    keys = list(point)
    # check: same point estimates as bootstrap.py
    b = pd.read_csv(os.path.join(EVAL, 'bootstrap_ci.csv'), keep_default_na=False).set_index(['model', 'level', 'metric'])
    for k in keys:
        assert abs(point[k] - float(b.loc[k, 'estimate'])) < 1e-9, k
    A, S = ClusterSampler(step, cl), ClusterSampler(sst, s_cl)
    rng = np.random.RandomState(SEED)
    D = np.array([[st[k] for k in keys] for st in (stats(A.counts(rng), S.counts(rng)) for _ in range(B))])
    dr = {k: D[:, j] for j, k in enumerate(keys)}
    ci = []
    for k in keys:
        lo, hi = np.percentile(dr[k], [2.5, 97.5])
        ci.append({'model': k[0], 'level': k[1], 'metric': k[2], 'estimate': point[k], 'ci_low': lo, 'ci_high': hi})
    df = []
    for m in MAIN[1:]:
        for met in ('F1', 'recall_after'):
            for lv in LEVELS:
                x = dr[('RSE main', lv, met)] - dr[(m, lv, met)]
                lo, hi = np.percentile(x, [2.5, 97.5])
                df.append({'other': m, 'metric': met, 'level': lv, 'difference': point[('RSE main', lv, met)] -
                           point[(m, lv, met)], 'ci_low': lo, 'ci_high': hi, 'excludes_0': bool(lo > 0 or hi < 0)})
    pd.DataFrame(df).to_csv(outs[0], index=False)
    pd.DataFrame(ci).to_csv(outs[1], index=False)
    pd.set_option('display.width', 200)
    print(pd.DataFrame(df).round(4).to_string())
    c = pd.DataFrame(ci)
    print(c[c.model.isin(['RSE main', 'V2_r2 alone', 'SGNN', 'GraphSAGE'])].round(4).to_string())


if __name__ == '__main__':
    main()

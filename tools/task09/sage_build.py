# -*- coding: utf-8 -*-
# Task 9, step 1: build the per-step GraphSAGE graphs (link structure) and the train-only MinMax scaler.
# Checks for every step: the step cache edges = the step-t rows of data\attacks\cache\edges.pkl; the link matrix is
# symmetric with zero diagonal; for five random transactions of the step the links equal a brute-force list.
# Outputs: data\final\sage\graphs\step_XX.npz (CSR link structure), scaler.npz, graph_stats.csv. Refuses to overwrite.
import os
import sys
import time

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from final.common import SAGE, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402


def main():
    from attack.data import load_edges
    from final.sage import incidence, link_counts, load_step
    gd = os.path.join(SAGE, 'graphs')
    refuse_if_exists(gd, os.path.join(SAGE, 'scaler.npz'))
    os.makedirs(gd)
    e = load_edges()
    by = dict(tuple(e.groupby('time_step')))
    rng = np.random.RandomState(1)
    mn, mx, stats, t0 = None, None, [], time.time()
    for t in range(1, 50):
        d = load_step(t)
        n, nt = len(d['addr']), len(d['txid'])
        q = by[t]
        ref = set(zip(q.txId.astype(np.int64), q.address, q.direction))
        mine = set(zip(d['txid'][d['in_tx']].tolist(), d['addr'][d['in_addr']].tolist(), ['in'] * len(d['in_tx'])))
        mine |= set(zip(d['txid'][d['out_tx']].tolist(), d['addr'][d['out_addr']].tolist(), ['out'] * len(d['out_tx'])))
        assert ref == mine, t
        C = link_counts(d['in_tx'], d['in_addr'], d['out_tx'], d['out_addr'], nt, n)
        assert (C != C.T).nnz == 0 and C.diagonal().sum() == 0
        I, O = incidence(d['in_tx'], d['in_addr'], nt, n), incidence(d['out_tx'], d['out_addr'], nt, n)
        # brute force: the neighbours of five random addresses
        for v in rng.choice(n, 5, replace=False):
            nb = set()
            for x in I[:, [v]].nonzero()[0]:
                nb |= set(I[x].indices) | set(O[x].indices)
            for x in O[:, [v]].nonzero()[0]:
                nb |= set(I[x].indices)
            nb.discard(v)
            assert nb == set(C.indices[C.indptr[v]:C.indptr[v + 1]]), (t, v)
        sp.save_npz(os.path.join(gd, f'step_{t:02d}.npz'), C)
        dg = np.diff(C.indptr)
        stats.append({'step': t, 'addresses': n, 'transactions': nt, 'undirected_edges': C.nnz // 2,
                      'mean_degree': dg.mean(), 'median_degree': np.median(dg), 'max_degree': dg.max(),
                      'isolated': int((dg == 0).sum())})
        if t <= 30:
            X = d['Xaddr'].astype(np.float64)
            mn = X.min(0) if mn is None else np.minimum(mn, X.min(0))
            mx = X.max(0) if mx is None else np.maximum(mx, X.max(0))
    r = mx - mn
    # a column that is constant over the train steps gets range 1 (sklearn MinMaxScaler rule)
    const = r < 10 * np.finfo(np.float64).eps
    r[const] = 1.0
    np.savez(os.path.join(SAGE, 'scaler.npz'), mn=mn, mx=mx, scale=1.0 / r)
    s = pd.DataFrame(stats)
    s.to_csv(os.path.join(SAGE, 'graph_stats.csv'), index=False)
    print(s.to_string(index=False))
    print(f'constant train columns: {int(const.sum())}; all checks passed; {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()

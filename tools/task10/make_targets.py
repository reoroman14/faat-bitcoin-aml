# -*- coding: utf-8 -*-
# Task 10: target files in data\review\targets (refuses to overwrite).
#   python make_targets.py samples                 step 8: samples 2, 3, 4 (RandomState 2, 3, 4) of 500 illicit P2 test rows
#       with exactly the task-8 number of rows per time step, disjoint from the task-8 sample and from each other where the
#       step has enough rows (otherwise the rest is drawn from the rows already used in that step); and a 250-row
#       sub-sample of each (src\rse\rows.stratified, RandomState(1)), as data\final\targets\sub250.csv
#   python make_targets.py within <in.csv> <spec> <out name>   the rows of a file that the model flags at the lowest of its
#       four thresholds (tasks 8-10)
#   python make_targets.py fit <spec> <out name>   the illicit P2 fit rows the model flags at its own threshold (task 7)
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from review.common import ROBUST, TARGETS, all_thresholds, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def samples():
    outs = [os.path.join(TARGETS, f'sample{k}.csv') for k in (2, 3, 4)] + \
           [os.path.join(TARGETS, f'sample{k}_sub250.csv') for k in (2, 3, 4)]
    refuse_if_exists(*outs)
    from rse.rows import stratified
    z = np.load(os.path.join(ROBUST, 'eval', 'base_scores.npz'), allow_pickle=True)
    m = (z['split'] == 'test') & (z['y'] == 1)
    ill = pd.DataFrame({'step': z['step'][m].astype('int64'), 'address': z['address'][m], 'split': 'test',
                        'tree_index': z['tree_index'][m]})
    s1 = pd.read_csv(os.path.join(ROBUST, 'targets', 'sample.csv'))
    need = s1.groupby('step').size()
    used = set(s1.tree_index)
    prev = {1: set(s1.tree_index)}
    for k in (2, 3, 4):
        rng = np.random.RandomState(k)
        parts = []
        for s, n in need.items():
            g = ill[ill.step == s]
            free = g[~g.tree_index.isin(used)]
            if len(free) >= n:
                pick = free.iloc[np.sort(rng.choice(len(free), n, replace=False))]
            else:
                old = g[g.tree_index.isin(used)]
                pick = pd.concat([free, old.iloc[np.sort(rng.choice(len(old), n - len(free), replace=False))]])
            parts.append(pick)
        x = pd.concat(parts).sort_values(['step', 'address'])
        assert len(x) == 500 and (x.groupby('step').size() == need).all() and x.tree_index.is_unique
        print(f'sample {k}: {len(x)} rows; shared with ' +
              ', '.join(f'sample {j}: {len(v & set(x.tree_index))}' for j, v in prev.items()))
        used |= set(x.tree_index)
        prev[k] = set(x.tree_index)
        x.to_csv(outs[k - 2], index=False)
        y = stratified(x, 250, 1)
        print(f'  sub-sample {len(y)} rows')
        y.to_csv(outs[k + 1], index=False)


def flagged(df, spec, thr):
    from review.models import score_rows
    from rse.rows import base
    c = base()
    sc, own = score_rows(spec, c)
    df = df.copy()
    df['score_clean'] = pd.Series(sc, index=c['tree_index']).loc[df.tree_index.values].values
    df['flag_own'] = df.score_clean >= own
    return df[df.score_clean >= (own if thr is None else thr)]


def main():
    mode = sys.argv[1]
    if mode == 'samples':
        return samples()
    out = os.path.join(TARGETS, sys.argv[-1])
    refuse_if_exists(out)
    if mode == 'within':
        th = all_thresholds()
        th = th[th.spec == sys.argv[3]]
        assert len(th) == 4, sys.argv[3]
        s = flagged(pd.read_csv(sys.argv[2])[['step', 'address', 'split', 'tree_index']], sys.argv[3], th.threshold.min())
    else:
        from rse.rows import base
        c = base()
        m = (c['split'] == 'fit') & (c['y'] == 1)
        df = pd.DataFrame({'step': c['step'][m].astype('int64'), 'address': c['address'][m], 'split': 'fit',
                           'tree_index': c['tree_index'][m]})
        s = flagged(df, sys.argv[2], None)
    print(f'{sys.argv[1:]}: {len(s)} rows, {int(s.flag_own.sum())} flagged at the own threshold')
    s.to_csv(out, index=False)


if __name__ == '__main__':
    main()

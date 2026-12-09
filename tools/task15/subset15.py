# -*- coding: utf-8 -*-
# Task 15, step 3: 100 of the task-8 sampled rows that V2_x4 flags at its 2% threshold, drawn as in tools\task14\make_subset.py (its
# allocate() is imported; the drawing loop is copied): quota per step = share of the pool, per group inside a step the same rule, at most
# 10 rows per group, RandomState(1). Also the rows of step 6 (every illicit test row V2_x4 flags at its lowest FPR threshold).
# Output: data\v16\subset_x4.csv, data\v16\targets\full_v2x4.csv. Refuses to overwrite.
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task15')
from t15 import LV, LVTXT, MODELS, N_ILL, SUB_R2, SUB_X4, TARGETS16, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from data15 import load  # noqa: E402
from make_subset import CAP, allocate  # noqa: E402

N = 100


def main():
    full = os.path.join(TARGETS16, 'full_v2x4.csv')
    refuse_if_exists(SUB_X4, full)
    d, cl = load()
    lab = MODELS['v2x4'][0]
    lo = min(d.thr[(lab, lv)] for lv in LV)
    tree = d.tree_index[d.test]
    ill = d.y == 1
    f = pd.DataFrame({'step': d.step[ill], 'address': d.address[d.test][ill], 'split': 'test', 'tree_index': tree[ill],
                      'score_clean': d.test_score(lab)[ill]})
    assert len(f) == N_ILL
    f = f[f.score_clean >= lo]
    f.to_csv(full, index=False)
    print(f'{lab}: lowest threshold {lo:.6f}; flags {len(f)} of {N_ILL} illicit test rows')
    s = d.sample[['step', 'address', 'tree_index']].copy()
    s['group'] = pd.Series(cl, index=tree).loc[s.tree_index.values].values
    for m, c in (('v2x4', 'score_clean'), ('v2r2', 'score_clean_v2r2'), ('csxgb', 'score_clean_csxgb')):
        s[c] = pd.Series(d.scores[MODELS[m][0]], index=d.tree_index).loc[s.tree_index.values].values
    pool = s[s.score_clean >= d.thr[(lab, 'fpr0.02')]]
    room = np.minimum(pool.groupby(['step', 'group']).size(), CAP)
    st = pool.groupby('step').size()
    q = allocate(st.values, room.groupby('step').sum().loc[st.index].values, N)
    rng = np.random.RandomState(1)
    out, rep = [], []
    for (step, size), ns in zip(st.items(), q):
        g = pool[pool.step == step]
        gs = g.groupby('group').size()
        for (grp, _), k in zip(gs.items(), allocate(gs.values, room.loc[step].loc[gs.index].values, ns)):
            m = g[g.group == grp]
            out.append(m.iloc[np.sort(rng.choice(len(m), k, replace=False))])
        rep.append((step, size, len(gs), int(room.loc[step].sum()), N * size / len(pool), ns))
    o = pd.concat(out).sort_values(['step', 'address'], kind='mergesort').reset_index(drop=True)
    for lv in LV:
        o[f'flagged_{LVTXT[lv]}'] = o.score_clean >= d.thr[(lab, lv)]
    old = pd.read_csv(SUB_R2)
    o['in_task14_subset'] = o.tree_index.isin(old.tree_index)
    o.to_csv(SUB_X4, index=False)
    print(f'pool: {len(pool)} rows in {pool.group.nunique()} groups; subset: {len(o)} rows in {o.group.nunique()} groups; largest group '
          f'{o.group.value_counts().max()}; rows also in the task-14 subset: {o.in_task14_subset.sum()}')
    print(pd.DataFrame(rep, columns=['step', 'pool', 'groups', 'most rows under the cap', 'proportional', 'drawn']).round(1).to_string())
    print({LVTXT[lv]: int(o[f'flagged_{LVTXT[lv]}'].sum()) for lv in LV})


if __name__ == '__main__':
    main()

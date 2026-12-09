# -*- coding: utf-8 -*-
# Task 14, step 0: 100 of the task-8 sampled rows that V2_r2 alone flags at its 2% threshold, seed 1, stratified by test step and by
# linked group (tools\task09\bootstrap_cluster.clusters), at most 10 rows per group. Quota per step = share of the step in the pool
# (largest remainder); a step whose groups hold fewer rows under the cap gives its missing rows to the other steps in proportion to
# their share. Quota per group inside a step: the same rule. Rows of a group: RandomState(1), without replacement.
# Usage: python make_subset.py [n, default 100]. Output: data\v15\subset.csv (with the earlier results of every row), refuses to overwrite.
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task14')
from t14 import LV, LVTXT, REVIEW, ROBUST, SUBSET, TARGET, V14, V15, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CAP = 10


def allocate(weight, room, n):
    # integers summing to n, proportional to weight, at most room (largest remainder, ties: first)
    weight, room = np.asarray(weight, float), np.asarray(room, int)
    assert room.sum() >= n
    x = np.zeros(len(weight))
    open_ = room > 0
    left = float(n)
    while left > 1e-9:
        add = np.where(open_, weight, 0)
        add = add / add.sum() * left
        new = np.minimum(x + add, room)
        left -= (new - x).sum()
        x = new
        open_ = x < room - 1e-12
    k = np.floor(x + 1e-9).astype(int)
    for i in np.argsort(-(x - k), kind='stable')[:n - k.sum()]:
        k[i] += 1
    assert k.sum() == n and (k <= room).all()
    return k


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    refuse_if_exists(SUBSET)
    from bootstrap_cluster import clusters
    from final.evalcommon import Data
    d = Data()
    z = np.load(os.path.join(ROBUST, 'eval', 'base_scores.npz'), allow_pickle=True)
    cl = pd.Series(clusters(d.step, z['address'][d.test]), index=d.tree_index[d.test])
    s = d.sample[['step', 'address', 'tree_index']].copy()
    s['group'] = cl.loc[s.tree_index.values].values
    s['score_clean'] = pd.Series(d.scores[TARGET], index=d.tree_index).loc[s.tree_index.values].values
    s['score_clean_csxgb'] = pd.Series(d.scores['CS-XGB'], index=d.tree_index).loc[s.tree_index.values].values
    pool = s[s.score_clean >= d.thr[(TARGET, 'fpr0.02')]]
    old = pd.read_csv(os.path.join(V14, 'targets', 'samp_v2r2.csv'))
    assert list(old.tree_index) == list(pool.tree_index)
    room = np.minimum(pool.groupby(['step', 'group']).size(), CAP)
    st = pool.groupby('step').size()
    q = allocate(st.values, room.groupby('step').sum().loc[st.index].values, n)
    rng = np.random.RandomState(1)
    out, rep = [], []
    for (step, size), ns in zip(st.items(), q):
        g = pool[pool.step == step]
        gs = g.groupby('group').size()
        for (grp, gsz), k in zip(gs.items(), allocate(gs.values, room.loc[step].loc[gs.index].values, ns)):
            m = g[g.group == grp]
            out.append(m.iloc[np.sort(rng.choice(len(m), k, replace=False))])
        rep.append((step, size, len(gs), int(room.loc[step].sum()), n * size / len(pool), ns))
    o = pd.concat(out).sort_values(['step', 'address'], kind='mergesort').reset_index(drop=True)
    for lv in LV:
        o[f'flagged_{LVTXT[lv]}'] = o.score_clean >= d.thr[(TARGET, lv)]
        o[f'csxgb_flagged_{LVTXT[lv]}'] = o.score_clean_csxgb >= d.thr[('CS-XGB', lv)]
    # ---- earlier attacks (baselines): S1-S3 task 8, S4 Q = 1,000 task 10, S4 Q = 5,000 and wide beam task 13
    new = pd.read_csv(os.path.join(V14, 'strong_attacks_rows.csv'))
    for lab, pre, fl in ((TARGET, '', 'flagged_'), ('CS-XGB', 'csxgb_', 'csxgb_flagged_')):
        sh = {'V2_r2 alone': 'v2r2', 'CS-XGB': 'csxgb'}[lab]
        s4 = pd.read_csv(os.path.join(REVIEW, 'attacks', f's4_{sh}_K10', 'attacks.csv'))
        for S in ('S1', 'S2', 'S3'):
            a = pd.read_csv(os.path.join(d.run_dir(lab, S), 'attacks.csv')).set_index(['step', 'address']).score_min
            sm = a.reindex(pd.MultiIndex.from_frame(o[['step', 'address']])).values
            for lv in LV:
                f = o[fl + LVTXT[lv]].values
                assert not np.isnan(sm[f]).any()
                o[f'{pre}{S}_{LVTXT[lv]}'] = f & (np.nan_to_num(sm, nan=np.inf) < d.thr[(lab, lv)])
        for lv in LV:
            f = o[fl + LVTXT[lv]].values
            x = s4[s4.level == lv].set_index('tree_index')
            ok = set(x.index[x.success & (x.queries <= 1000)])
            assert set(o.tree_index[f]) <= set(x.index)
            o[f'{pre}S4 Q=1000_{LVTXT[lv]}'] = f & o.tree_index.isin(ok).values
            for nm, key in (('S4 Q=5000', 'S4 Q=5000'), ('wide beam', 'wide beam')):
                x = new[(new.model == lab) & (new.level == LVTXT[lv]) & (new.attack == nm)]
                assert set(o.tree_index[f]) <= set(x.tree_index)
                o[f'{pre}{key}_{LVTXT[lv]}'] = f & o.tree_index.isin(set(x.tree_index[x.evaded.astype(str) == 'True'])).values
    os.makedirs(V15, exist_ok=True)
    o.to_csv(SUBSET, index=False)
    print(f'pool: {len(pool)} rows in {pool.group.nunique()} groups; subset: {len(o)} rows in {o.group.nunique()} groups; largest group '
          f'{o.group.value_counts().max()}')
    print(pd.DataFrame(rep, columns=['step', 'pool', 'groups', 'most rows under the cap', 'proportional', 'drawn']).round(1).to_string())
    for lv in LV:
        c = LVTXT[lv]
        print(f'{c}: flagged by V2_r2 {o["flagged_" + c].sum()}, by CS-XGB {o["csxgb_flagged_" + c].sum()}; evaded before:', {
            p + S: int(o[f'{p}{S}_{c}'].sum()) for p in ('', 'csxgb_') for S in ('S1', 'S2', 'S3', 'S4 Q=1000', 'S4 Q=5000', 'wide beam')})


if __name__ == '__main__':
    main()

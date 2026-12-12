# -*- coding: utf-8 -*-
# Task 21, part E analysis (copy of tools\task20\e20_analyse.py; changes: the model is r*, runs and outputs in data\v21; the attacked
# model's name is read from data\v21\selection.csv): estimated recall after attack of r* (seed 1) on the task-14 subset of 100 illicit P2 test addresses
# (data\v15\subset.csv), with the estimator of task 14 (tools\task14\analyse14.py, the code is copied): success at level t = lowest true
# score < t; recall after attack = per step, the success rate on the sampled rows flagged at t times the flagged illicit test rows of the
# step (a step without a sampled flagged row takes the overall rate); 95% cluster intervals (tools\task09\bootstrap_cluster: all test rows
# and the sampled rows resampled independently, groups within each step), 10,000 resamples, RandomState(1).
# Attacks, all at K=10 with D1 donors:
#   S1, S2: the part-C runs on every flagged test address (data\v21\attacks\p2_<r*>_r2_s1_D1_S1 / _S2), restricted to the subset rows;
#   defence-aware (task-14 attack ii) and surrogate-guided (task-14 attack iii): data\v21\attacks\e_sel_p2, e_sel_p3 (tools\task21\e21.py).
# "All attacks combined" = a row is evaded if any of the four evades it. The task-14 and task-15 values of V2-FAAT and V2-FAAT-x combined
# more attacks (S1-S4, wide beam and the three adaptive attacks); they are read from data\v15\adaptive_intervals.csv and
# data\v16\subset_intervals.csv (read only) for the comparison.
# Output: data\v21\e_attacks.csv, e_intervals.csv. Refuses to overwrite.
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task21')
from ev21 import base, model_scores  # noqa: E402
from far21 import selected  # noqa: E402
from t21 import ATTACKS21 as ATTACKS20, LV, LVTXT, ROOT, TABLE_NAME, V21 as V20, key_of, refuse_if_exists, thresholds  # noqa: E402

sys.path.insert(1, os.path.join(ROOT, 'tools', 'task09'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

NB = 10000
SEL = selected()
BAL = key_of(SEL, 2, 1)
NAME = TABLE_NAME[SEL]
SUBSET = os.path.join(ROOT, 'data', 'v15', 'subset.csv')
RUNS = {'S1': f'p2_{BAL}_D1_S1', 'S2': f'p2_{BAL}_D1_S2', 'defence-aware': 'e_sel_p2', 'surrogate-guided': 'e_sel_p3'}
SETS = {'S1': ('S1',), 'S2': ('S2',), 'strongest of S1 and S2': ('S1', 'S2'), 'defence-aware': ('defence-aware',),
        'surrogate-guided': ('surrogate-guided',), 'strongest of the two adaptive attacks': ('defence-aware', 'surrogate-guided'),
        'all attacks combined': ('S1', 'S2', 'defence-aware', 'surrogate-guided')}


def main():
    outs = [os.path.join(V20, 'e_attacks.csv'), os.path.join(V20, 'e_intervals.csv')]
    refuse_if_exists(*outs)
    from bootstrap_cluster import ClusterSampler, clusters
    from final.evalcommon import Data
    d = Data()
    z = np.load(os.path.join(ROOT, 'data', 'robust', 'eval', 'base_scores.npz'), allow_pickle=True)
    c = base()
    pos = pd.Series(np.arange(len(c['tree_index'])), index=c['tree_index'])
    sc = model_scores(BAL)
    th = thresholds(BAL)
    tree = d.tree_index[d.test]
    y, step = d.y.astype(int), d.step
    ill = y == 1
    test_score = sc[pos.loc[tree].values]
    s = pd.read_csv(SUBSET).set_index('tree_index', drop=False)
    s.index.name = None
    s['score_bal'] = sc[pos.loc[s.index].values]
    A = {}
    for n, r in RUNS.items():
        a = pd.read_csv(os.path.join(ATTACKS20, r, 'attacks.csv'))
        a = a[a.K == 10].set_index('tree_index')
        assert a.index.is_unique, r
        A[n] = a
    assert set(A['defence-aware'].index) == set(s.index) == set(A['surrogate-guided'].index)
    for n in ('defence-aware', 'surrogate-guided'):
        assert np.abs(A[n].score_initial.loc[s.index] - s.score_bal).max() < 1e-6, n
    flag_s = {lv: (s.score_bal >= th[lv]).values for lv in LV}
    for lv in LV:
        for n in ('S1', 'S2'):
            # every subset row flagged at a validation-FPR level was attacked in part C (targets: flagged at the lowest threshold)
            assert set(s.index[flag_s[lv]]) <= set(A[n].index), (n, lv)
            assert np.abs(A[n].score_initial.loc[s.index[flag_s[lv]]] - s.score_bal[flag_s[lv]]).max() < 1e-6
    ev1 = {}
    for n, a in A.items():
        for lv in LV:
            v = np.zeros(len(s), bool)
            ok = flag_s[lv]
            v[ok] = (a.score_min.reindex(s.index[ok]).values < th[lv])
            ev1[(n, lv)] = v
    ev = {(k, lv): np.logical_or.reduce([ev1[(n, lv)] for n in members]) for k, members in SETS.items() for lv in LV}
    cl = clusters(step, z['address'][d.test])
    assert (pd.Series(cl, index=tree).loc[s.index].values == s.group.values).all()
    Asm, Ssm = ClusterSampler(step, cl), ClusterSampler(s.step.values, s.group.values)
    sidx, ss = step - 35, s.step.values - 35
    flag = {lv: (test_score >= th[lv]) & ill for lv in LV}
    att = {lv: flag_s[lv].astype(float) for lv in LV}
    keys = list(SETS)

    def stat(w, v):
        out = []
        wi = w * ill
        for lv in LV:
            f_s = np.bincount(sidx, wi * flag[lv], 15)
            a_s = np.bincount(ss, v * att[lv], 15)
            out.append(f_s.sum() / wi.sum())
            for k in keys:
                e_s = np.bincount(ss, v * ev[(k, lv)], 15)
                o = e_s.sum() / a_s.sum() if a_s.sum() else 0.0
                rate = np.divide(e_s, a_s, out=np.full(15, o), where=a_s > 0)
                out.append((f_s * (1 - rate)).sum() / wi.sum())
        return out

    pt = stat(np.ones(len(y)), np.ones(len(s)))
    rng = np.random.RandomState(1)
    D = np.array([stat(Asm.counts(rng), Ssm.counts(rng)) for _ in range(NB)])
    rows, ci, j = [], [], 0
    for lv in LV:
        rb = pt[j]
        lo, hi = np.percentile(D[:, j], [2.5, 97.5])
        ci.append({'model': NAME, 'level': LVTXT[lv], 'quantity': 'recall before attack', 'estimate': rb, 'ci_low': lo, 'ci_high': hi})

        j += 1
        for k in keys:
            lo, hi = np.percentile(D[:, j], [2.5, 97.5])
            n_att, n_ev = int(flag_s[lv].sum()), int(ev[(k, lv)].sum())
            ci.append({'model': NAME, 'level': LVTXT[lv], 'quantity': k, 'estimate': pt[j], 'ci_low': lo, 'ci_high': hi,
                       'attacked_rows': n_att, 'evaded_rows': n_ev, 'success': n_ev / n_att if n_att else np.nan})
            j += 1
    for n, a in A.items():
        for i in s.index:
            if i not in a.index:
                continue
            r = a.loc[i]
            rec = {'attack': n, 'run': RUNS[n], 'tree_index': i, 'step': int(s.step[i]), 'group': int(s.group[i]), 'address': s.address[i],
                   'score_clean': s.score_bal[i], 'score_min': r.score_min, 'stop': r.stop, 'queries': r.queries, 'seconds': r.seconds,
                   'fee_sat': r.extra_fee_sat, 'new_transactions': r.n_new_tx}
            for lv in LV:
                rec[f'flagged_{LVTXT[lv]}'] = bool(s.score_bal[i] >= th[lv])
                rec[f'evaded_{LVTXT[lv]}'] = bool(s.score_bal[i] >= th[lv] and r.score_min < th[lv])
            rows.append(rec)
    pd.DataFrame(rows).to_csv(outs[0], index=False)
    C = pd.DataFrame(ci)
    C['resamples'], C['seed'] = NB, 1
    C.to_csv(outs[1], index=False)
    pd.set_option('display.width', 250, 'display.max_columns', 30)
    print(C.round(4).to_string())
    old = pd.read_csv(os.path.join(ROOT, 'data', 'v15', 'adaptive_intervals.csv'))
    print(old.round(4).to_string())
    f16 = os.path.join(ROOT, 'data', 'v16', 'subset_intervals.csv')
    if os.path.exists(f16):
        o16 = pd.read_csv(f16)
        print(o16[o16.level == '1%'].round(4).to_string())


if __name__ == '__main__':
    main()

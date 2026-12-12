# -*- coding: utf-8 -*-
# Task 20, parts C and D: robustness of V2-FAAT-solo and V2-FAAT-bal (seed 1).
#   python c20.py targets <split>
#       every illicit test row that the model flags at the lowest of its validation-FPR thresholds (task 13): P2 V2-FAAT-solo and V2-FAAT-bal
#       (seed 1); P3 V2-FAAT-bal-P3. Output: data\v20\targets\<split>test_<key>.csv
#   python c20.py analyse <split>
#       recall after S1, S2 (K = 10) and the strongest of both, on all illicit test rows, with the cluster bootstrap of task 13 (10,000
#       resamples, RandomState(1)); P2 per donor rule D1 and D4, P3 D1 only. The CS-XGBoost and V2-FAAT runs are the task-19 runs (read only,
#       data\v19\attacks\p2_<key>_<D>_<S>; P3: p3_csxgb_p3_<S>, p3_v2r2_p3_<S>); check: their recall and cluster intervals recomputed here
#       equal data\v19\p2_intervals.csv / p1_intervals.csv. Paired differences: V2-FAAT-bal minus CS-XGBoost, minus V2-FAAT-solo, minus
#       V2-FAAT (P2); V2-FAAT-bal-P3 minus CS-XGBoost-P3 and minus V2-FAAT-solo-P3 (the task-19 V2-FAAT-P3).
#       Output: data\v20\robust_<split>_attacks.csv, _intervals.csv, _differences.csv, _check_task19.csv
# Refuses to overwrite.
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task20')
from ev20 import Recall, base, flagged_targets, load_run, model_scores, strongest  # noqa: E402
from t20 import ATTACKS20, LV, LVTXT, REG, ROOT, TARGETS20, V19, V20, key_of, refuse_if_exists, thresholds  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SOLO, BAL, BAL3 = key_of('solo', 2, 1), key_of('bal', 2, 1), key_of('bal', 2, 1, 'P3')
NAME = {'csxgb': 'CS-XGBoost', 'v2r2': 'V2-FAAT', SOLO: 'V2-FAAT-solo', BAL: 'V2-FAAT-bal', 'csxgb_p3': 'CS-XGBoost',
        'v2r2_p3': 'V2-FAAT-solo', BAL3: 'V2-FAAT-bal'}


def targets(split):
    c = base()
    if split == 'P2':
        m = c['step'] >= 35
        for k in (SOLO, BAL):
            flagged_targets('p2test', k, m)
    else:
        m = (c['step'] >= 25) & (c['step'] <= 34)
        flagged_targets('p3test', BAL3, m)


def runs(split, k, D):
    # (folder of S1 run, folder of S2 run, targets file)
    if split == 'P2':
        if k in ('csxgb', 'v2r2'):
            return [os.path.join(V19, 'attacks', f'p2_{k}_{D}_{S}') for S in ('S1', 'S2')], os.path.join(V19, 'targets', f'p2test_{k}.csv')
        return [os.path.join(ATTACKS20, f'p2_{k}_{D}_{S}') for S in ('S1', 'S2')], os.path.join(TARGETS20, f'p2test_{k}.csv')
    if k in ('csxgb_p3', 'v2r2_p3'):
        return [os.path.join(V19, 'attacks', f'p3_{k}_{S}') for S in ('S1', 'S2')], os.path.join(V19, 'targets', f'p3test_{k}.csv')
    return [os.path.join(ATTACKS20, f'p3_{k}_D1_{S}') for S in ('S1', 'S2')], os.path.join(TARGETS20, f'p3test_{k}.csv')


def analyse(split):
    tag = f'robust_{split}'
    outs = [os.path.join(V20, f'{tag}_{x}.csv') for x in ('attacks', 'intervals', 'differences', 'check_task19')]
    refuse_if_exists(*outs)
    c = base()
    pos = pd.Series(np.arange(len(c['tree_index'])), index=c['tree_index'])
    if split == 'P2':
        # the row order of task 13 / task 19 part 2 (so that the resamples are the same)
        from final.evalcommon import Data
        d = Data()
        z = np.load(os.path.join(ROOT, 'data', 'robust', 'eval', 'base_scores.npz'), allow_pickle=True)
        tree, addr, step, y = d.tree_index[d.test], z['address'][d.test], d.step, d.y.astype(int)
        keys, rules = ('csxgb', 'v2r2', SOLO, BAL), ('D1', 'D4')
        ref = pd.read_csv(os.path.join(V19, 'p2_intervals.csv'))
    else:
        m = (c['step'] >= 25) & (c['step'] <= 34)
        tree, addr, step, y = c['tree_index'][m], c['address'][m], c['step'][m], c['y'][m].astype(int)
        keys, rules = ('csxgb_p3', 'v2r2_p3', BAL3), ('D1',)
        ref = pd.read_csv(os.path.join(V19, 'p1_intervals.csv'))
        ref['donor'] = 'D1'
    rc = Recall(step, addr, tree, y)
    print(f'{split} test: {len(rc.y)} rows in {rc.groups_all} linked groups; {rc.n_ill} illicit rows in {rc.groups_ill} groups', flush=True)
    for k in keys:
        score = model_scores(k)[pos.loc[tree].values]
        for D in rules:
            (p1, p2), tf = runs(split, k, D)
            tg = pd.read_csv(tf)
            R = {}
            for S, p in zip(('S1', 'S2'), (p1, p2)):
                R[S] = load_run(p, tg)
                x = np.abs(R[S].score_initial.values - tg.score_clean.values).max()
                assert x < 1e-6, (k, D, S, x)
                R[S]['score_clean'] = R[S].score_initial
            R['strongest'] = strongest(R['S1'], R['S2'])
            rc.add((k, D), R, score, thresholds(k), {'split': split, 'donor': D, 'model': NAME[k], 'model_key': k})
    if split == 'P2':
        pairs = [((BAL, D), (b, D)) for D in rules for b in ('csxgb', SOLO, 'v2r2')] + [((SOLO, D), ('csxgb', D)) for D in rules]
        pairs += [((k, 'D4'), (k, 'D1')) for k in keys]
    else:
        pairs = [((BAL3, 'D1'), (b, 'D1')) for b in ('csxgb_p3', 'v2r2_p3')]
    iv, dif = rc.boot(pairs)
    tb = pd.DataFrame(rc.rows)
    tb['ci_low'], tb['ci_high'] = np.nan, np.nan
    rows, chk = [], []
    for ((k, D), lv), (e, lo, hi) in iv.items():
        q = (tb.model_key == k) & (tb.donor == D) & (tb.level == LVTXT[lv]) & (tb.attack == 'strongest')
        assert q.sum() == 1 and abs(tb[q].recall_after.iloc[0] - e) < 1e-12
        tb.loc[q, ['ci_low', 'ci_high']] = lo, hi
        rows.append({'split': split, 'donor': D, 'model': NAME[k], 'model_key': k, 'level': LVTXT[lv], 'recall_before': tb[q].recall_before.iloc[0],
                     'recall_after_strongest': e, 'ci_low': lo, 'ci_high': hi, 'resamples': 10000, 'seed': 1})
        o = ref[(ref.model_key == k) & (ref.donor == D) & (ref.level == LVTXT[lv])]
        if len(o):
            o = o.iloc[0]
            chk.append({'model': NAME[k], 'model_key': k, 'donor': D, 'level': LVTXT[lv], 'task19_estimate': o.recall_after_strongest,
                        'estimate': e, 'task19_ci': f'[{o.ci_low:.6f}, {o.ci_high:.6f}]', 'ci': f'[{lo:.6f}, {hi:.6f}]',
                        'max_abs_diff': max(abs(o.recall_after_strongest - e), abs(o.ci_low - lo), abs(o.ci_high - hi))})
    dd = [{'split': split, 'comparison': f'{NAME[a[0]]} {a[1]} minus {NAME[b[0]]} {b[1]}', 'model_a': a[0], 'rule_a': a[1], 'model_b': b[0],
           'rule_b': b[1], 'level': LVTXT[lv], 'difference': e, 'ci_low': lo, 'ci_high': hi, 'share_of_resamples_le_0': p}
          for (a, b, lv), (e, lo, hi, p) in dif.items()]
    tb.to_csv(outs[0], index=False)
    pd.DataFrame(rows).to_csv(outs[1], index=False)
    pd.DataFrame(dd).to_csv(outs[2], index=False)
    ck = pd.DataFrame(chk)
    ck.to_csv(outs[3], index=False)
    pd.set_option('display.width', 250, 'display.max_columns', 40)
    print(ck.to_string())
    assert (ck.max_abs_diff < 1e-12).all(), 'task-19 results not reproduced'
    print(pd.DataFrame(rows).pivot_table(index=['level', 'model'], columns='donor', values='recall_after_strongest').round(4).to_string())
    print(pd.DataFrame(rows).round(4).to_string())
    print(pd.DataFrame(dd).round(4).to_string())


if __name__ == '__main__':
    {'targets': targets, 'analyse': analyse}[sys.argv[1]](sys.argv[2])

# -*- coding: utf-8 -*-
# Task 21, parts C4, C5 and D: robustness. Copy of tools\task20\c20.py, generalised to the ratio grid.
#   python c21.py targets <split> <variant>
#       every illicit test row that the round-2 model (seed 1) flags at the lowest of its validation-FPR thresholds (task 13).
#       Output: data\v21\targets\<split>test_<key>.csv
#   python c21.py analyse <split>
#       recall after S1, S2 (K = 10) and the strongest of both on all illicit test rows, cluster bootstrap of task 13 (10,000 resamples,
#       RandomState(1)). P2: CS-XGBoost and V2-FAAT (task-19 runs, read only), licit ratio 0 and 1 (task-20 runs, read only), licit ratio
#       0.10, 0.25, 0.50 (task-21 runs, data\v21\attacks\p2_<key>_<D>_<S>); D1 for all, D4 also where a D4 run exists (task 19, task 20
#       and the selected ratio). Check: the reused models give exactly the task-20 recall and intervals (data\v20\robust_P2_intervals.csv).
#       Paired differences: the selected ratio minus CS-XGBoost, V2-FAAT and V2-FAAT-solo (D1, and D4 where both ran).
#       P3: CS-XGBoost-P3, V2-FAAT-solo-P3 (task 19), the selected ratio on P3 (task 21), V2-FAAT-bal-P3 (task 20), D1; pairs: the selected
#       ratio minus each of the others; check against data\v20\robust_P3_intervals.csv.
#       Output: data\v21\robust_<split>_attacks.csv, _intervals.csv, _differences.csv, _check_task20.csv
# Refuses to overwrite.
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task21')
from ev21 import Recall, base, flagged_targets, load_run, model_scores, strongest  # noqa: E402
from far21 import selected  # noqa: E402
from t21 import ATTACKS20, ATTACKS21, LV, LVTXT, ROOT, TABLE_NAME, TARGETS20, TARGETS21, V19, V20, V21, key_of, refuse_if_exists, \
    thresholds  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def name(k):
    if k in ('csxgb', 'csxgb_p3'):
        return 'CS-XGBoost'
    if k == 'v2r2':
        return 'V2-FAAT'
    if k == 'v2r2_p3':
        return TABLE_NAME['solo']
    return TABLE_NAME[k.split('_')[0]]


def targets(split, variant):
    c = base()
    if split == 'P2':
        flagged_targets('p2test', key_of(variant, 2, 1), c['step'] >= 35)
    else:
        flagged_targets('p3test', key_of(variant, 2, 1, 'P3'), (c['step'] >= 25) & (c['step'] <= 34))


def runs(split, k, D):
    # (folders of the S1 and S2 runs, targets file); None if the run does not exist
    if split == 'P2':
        if k in ('csxgb', 'v2r2'):
            p, t = [os.path.join(V19, 'attacks', f'p2_{k}_{D}_{S}') for S in ('S1', 'S2')], os.path.join(V19, 'targets', f'p2test_{k}.csv')
        elif k.startswith(('solo', 'bal')):
            p, t = [os.path.join(ATTACKS20, f'p2_{k}_{D}_{S}') for S in ('S1', 'S2')], os.path.join(TARGETS20, f'p2test_{k}.csv')
        else:
            p, t = [os.path.join(ATTACKS21, f'p2_{k}_{D}_{S}') for S in ('S1', 'S2')], os.path.join(TARGETS21, f'p2test_{k}.csv')
    elif k in ('csxgb_p3', 'v2r2_p3'):
        p, t = [os.path.join(V19, 'attacks', f'p3_{k}_{S}') for S in ('S1', 'S2')], os.path.join(V19, 'targets', f'p3test_{k}.csv')
    elif k.startswith('bal'):
        p, t = [os.path.join(ATTACKS20, f'p3_{k}_D1_{S}') for S in ('S1', 'S2')], os.path.join(TARGETS20, f'p3test_{k}.csv')
    else:
        p, t = [os.path.join(ATTACKS21, f'p3_{k}_D1_{S}') for S in ('S1', 'S2')], os.path.join(TARGETS21, f'p3test_{k}.csv')
    return (p, t) if all(os.path.exists(x) for x in p) else None


def analyse(split):
    tag = f'robust_{split}'
    outs = [os.path.join(V21, f'{tag}_{x}.csv') for x in ('attacks', 'intervals', 'differences', 'check_task20')]
    refuse_if_exists(*outs)
    v = selected()
    c = base()
    pos = pd.Series(np.arange(len(c['tree_index'])), index=c['tree_index'])
    if split == 'P2':
        # the row order of task 13 / task 19 part 2 (so that the resamples are the same)
        from final.evalcommon import Data
        d = Data()
        z = np.load(os.path.join(ROOT, 'data', 'robust', 'eval', 'base_scores.npz'), allow_pickle=True)
        tree, addr, step, y = d.tree_index[d.test], z['address'][d.test], d.step, d.y.astype(int)
        keys = ['csxgb', 'v2r2'] + [key_of(x, 2, 1) for x in ('solo', 'r010', 'r025', 'r050', 'bal')]
        rules = ('D1', 'D4')
        ref = pd.read_csv(os.path.join(V20, 'robust_P2_intervals.csv'))
        sel = key_of(v, 2, 1)
        others = ['csxgb', 'v2r2', key_of('solo', 2, 1)]
    else:
        m = (c['step'] >= 25) & (c['step'] <= 34)
        tree, addr, step, y = c['tree_index'][m], c['address'][m], c['step'][m], c['y'][m].astype(int)
        sel = key_of(v, 2, 1, 'P3')
        keys, rules = ['csxgb_p3', 'v2r2_p3', sel, key_of('bal', 2, 1, 'P3')], ('D1',)
        ref = pd.read_csv(os.path.join(V20, 'robust_P3_intervals.csv'))
        others = ['csxgb_p3', 'v2r2_p3', key_of('bal', 2, 1, 'P3')]
    rc = Recall(step, addr, tree, y)
    print(f'{split} test: {len(rc.y)} rows in {rc.groups_all} linked groups; {rc.n_ill} illicit rows in {rc.groups_ill} groups', flush=True)
    done = set()
    for k in keys:
        score = model_scores(k)[pos.loc[tree].values]
        for D in rules:
            q = runs(split, k, D)
            if q is None:
                print(f'no {D} run for {k}: not analysed')
                continue
            (p1, p2), tf = q
            tg = pd.read_csv(tf)
            R = {}
            for S, p in zip(('S1', 'S2'), (p1, p2)):
                R[S] = load_run(p, tg)
                x = np.abs(R[S].score_initial.values - tg.score_clean.values).max()
                assert x < 1e-6, (k, D, S, x)
                R[S]['score_clean'] = R[S].score_initial
            R['strongest'] = strongest(R['S1'], R['S2'])
            rc.add((k, D), R, score, thresholds(k), {'split': split, 'donor': D, 'model': name(k), 'model_key': k})
            done.add((k, D))
    pairs = [((sel, D), (b, D)) for D in rules for b in others if (sel, D) in done and (b, D) in done]
    iv, dif = rc.boot(pairs)
    tb = pd.DataFrame(rc.rows)
    tb['ci_low'], tb['ci_high'] = np.nan, np.nan
    rows, chk = [], []
    for ((k, D), lv), (e, lo, hi) in iv.items():
        q = (tb.model_key == k) & (tb.donor == D) & (tb.level == LVTXT[lv]) & (tb.attack == 'strongest')
        assert q.sum() == 1 and abs(tb[q].recall_after.iloc[0] - e) < 1e-12
        tb.loc[q, ['ci_low', 'ci_high']] = lo, hi
        rows.append({'split': split, 'donor': D, 'model': name(k), 'model_key': k, 'level': LVTXT[lv], 'recall_before': tb[q].recall_before.iloc[0],
                     'recall_after_strongest': e, 'ci_low': lo, 'ci_high': hi, 'resamples': 10000, 'seed': 1})
        o = ref[(ref.model_key == k) & (ref.donor == D) & (ref.level == LVTXT[lv])]
        if len(o):
            o = o.iloc[0]
            chk.append({'model': name(k), 'model_key': k, 'donor': D, 'level': LVTXT[lv], 'task20_estimate': o.recall_after_strongest,
                        'estimate': e, 'max_abs_diff': max(abs(o.recall_after_strongest - e), abs(o.ci_low - lo), abs(o.ci_high - hi))})
    dd = [{'split': split, 'comparison': f'{name(a[0])} {a[1]} minus {name(b[0])} {b[1]}', 'model_a': a[0], 'rule_a': a[1], 'model_b': b[0],
           'rule_b': b[1], 'level': LVTXT[lv], 'difference': e, 'ci_low': lo, 'ci_high': hi, 'share_of_resamples_le_0': p}
          for (a, b, lv), (e, lo, hi, p) in dif.items()]
    tb.to_csv(outs[0], index=False)
    pd.DataFrame(rows).to_csv(outs[1], index=False)
    pd.DataFrame(dd).to_csv(outs[2], index=False)
    ck = pd.DataFrame(chk)
    ck.to_csv(outs[3], index=False)
    pd.set_option('display.width', 250, 'display.max_columns', 40)
    print(ck.to_string())
    assert (ck.max_abs_diff < 1e-12).all(), 'task-20 results not reproduced'
    print(pd.DataFrame(rows).round(4).to_string())
    print(pd.DataFrame(dd).round(4).to_string())


if __name__ == '__main__':
    a = sys.argv
    if a[1] == 'targets':
        targets(a[2], a[3])
    else:
        analyse(a[2])

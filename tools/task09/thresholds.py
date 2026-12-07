# -*- coding: utf-8 -*-
# Task 9: own threshold and the 0.5% / 1% / 2% validation licit false-positive thresholds of the new models, with the
# task-8 rule (tools\task08\thresholds.fpr_threshold, imported unchanged; clean validation rows only), and the targets
# of their attacks (illicit test sample rows flagged at the lowest of the four thresholds, as task 8).
# Usage: python thresholds.py <part>      part: sage | aug | sgnn (src\final\models.PARTS)
# Outputs: data\final\eval\thresholds_<part>.csv, base_scores_<part>.npz; data\final\targets\s_<short>.csv (500-row
# task-8 sample) and sub_<short>.csv (250-row sub-sample, data\final\targets\sub250.csv). Refuses to overwrite.
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task08')
from final.common import EVAL, FPR_LEVELS, ROBUST, TARGETS, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def sub250():
    # stratified (by step, seed 1) sub-sample of 250 rows of the task-8 sample: rse.rows.stratified with n = 251 gives
    # the 251 rows of data\robust\targets\sub250.csv (n = 250 gives fewer, because of rounding per step); one of them,
    # drawn with RandomState(1), is dropped
    p = os.path.join(TARGETS, 'sub250.csv')
    if not os.path.exists(p):
        from rse.rows import stratified
        s = stratified(pd.read_csv(os.path.join(ROBUST, 'targets', 'sample.csv')), 251, 1).reset_index(drop=True)
        ref = pd.read_csv(os.path.join(ROBUST, 'targets', 'sub250.csv'))
        assert len(s) == 251 and (s.address.values == ref.address.values).all()
        s = s.drop(index=np.random.RandomState(1).choice(len(s)))
        assert len(s) == 250
        s.to_csv(p, index=False)
    return pd.read_csv(p)


def main():
    from thresholds import fpr_threshold
    from final.models import NEW_MODELS, PARTS, score_rows
    from rse.rows import base
    part = sys.argv[1]
    f_th, f_bs = os.path.join(EVAL, f'thresholds_{part}.csv'), os.path.join(EVAL, f'base_scores_{part}.npz')
    tg = [os.path.join(TARGETS, f'{k}_{NEW_MODELS[m][1]}.csv') for m in PARTS[part] for k in ('s', 'sub')]
    refuse_if_exists(f_th, f_bs, *tg)
    os.makedirs(EVAL, exist_ok=True)
    os.makedirs(TARGETS, exist_ok=True)
    c = base()
    val, test, y = c['split'] == 'val', c['split'] == 'test', c['y'].astype('int64')
    z8 = np.load(os.path.join(ROBUST, 'eval', 'base_scores.npz'), allow_pickle=True)
    assert (z8['tree_index'] == c['tree_index']).all()
    sample, sub = pd.read_csv(os.path.join(ROBUST, 'targets', 'sample.csv')), sub250()
    rows, scores = [], {}
    for label in PARTS[part]:
        spec, short = NEW_MODELS[label]
        sc, own = score_rows(spec, c)
        scores[short] = sc
        lic = sc[val & (y == 0)]
        lv = [('own', float(own))] + [(f'fpr{x:g}', fpr_threshold(lic, x)) for x in FPR_LEVELS]
        for name, t in lv:
            rows.append({'model': label, 'spec': spec, 'level': name, 'threshold': t, 'val_FPR': float((lic >= t).mean()),
                         'val_recall': float((sc[val & (y == 1)] >= t).mean()),
                         'test_FPR': float((sc[test & (y == 0)] >= t).mean()),
                         'test_recall': float((sc[test & (y == 1)] >= t).mean())})
        s = pd.Series(sc, index=c['tree_index'])
        lo = min(t for _, t in lv)
        for k, df in (('s', sample), ('sub', sub)):
            q = df.copy()
            q['score_clean'] = s.loc[q.tree_index.values].values
            q['flag_own'] = q.score_clean >= own
            q = q[q.score_clean >= lo]
            q.to_csv(os.path.join(TARGETS, f'{k}_{short}.csv'), index=False)
            print(f'{label}: {k} targets {len(q)} of {len(df)} ({int(q.flag_own.sum())} at the own threshold)')
    th = pd.DataFrame(rows)
    th.to_csv(f_th, index=False)
    np.savez_compressed(f_bs, tree_index=c['tree_index'], **scores)
    print(th.to_string(index=False))


if __name__ == '__main__':
    main()

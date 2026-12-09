# -*- coding: utf-8 -*-
# Task 10: result tables of steps 5-9 from the saved runs. Usage: python analyse.py <5|6|7|8|9>
# Definitions as tasks 8 and 9 (flagged iff clean score >= t; evaded iff the lowest max score < t; recall after attack = per-step
# success on the sample times the flagged illicit test rows of the step; 'best' = strongest of the listed strategies per row).
# Outputs: data\review\eval\step<k>.csv (refuses to overwrite).
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from review.common import ATTACKS, EVAL, FINAL, ROBUST, TARGETS, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from review.evalreview import LEVELS, MAIN, RData, recall_after, short  # noqa: E402

pd.set_option('display.width', 250)
S3 = ('S1', 'S2', 'S3')


def base_cols(d, label, lv):
    m = d.clean(label, lv)
    return {'model': label, 'level': lv, 'threshold': d.thr[(label, lv)], 'clean_F1': m['F1'], 'clean_precision':
            m['precision'], 'clean_recall': m['recall'], 'test_FPR': m['FPR_licit'], 'AUPRC': m['AUPRC']}


def step5(d):
    rows = []
    for label in MAIN:
        sh = short(label)
        a = pd.read_csv(os.path.join(ATTACKS, f's4_{sh}_K10', 'attacks.csv'))
        r = d.rows_for(label, {S: d.dir_of(label, S) for S in S3})
        for lv in LEVELS:
            t = d.thr[(label, lv)]
            for S in S3 + ('best',):
                rows.append({**base_cols(d, label, lv), 'setting': S, **d.line(label, r, S, lv)})
            q = a[a.level == lv].set_index('tree_index')
            fl = r[r.score_clean >= t]
            assert set(fl.tree_index) == set(q.index) and np.allclose(q.threshold, t, rtol=0, atol=1e-15)
            for Q in (200, 1000):
                ok = q.success & (q.queries <= Q)
                ev = set(q.index[ok])
                x = r.copy()
                x['S4'] = np.where(x.tree_index.isin(ev), -np.inf, np.inf)
                o = d.line(label, x, 'S4', lv)
                o.update({'mean_fee_BTC': q.extra_fee_sat[ok].mean() / 1e8, 'queries_success': q.queries[ok].mean(),
                          'queries_success_median': q.queries[ok].median(), 'mean_ops': q.iterations[ok].mean(),
                          'mean_new_txs': q.n_new_tx[ok].mean(),
                          'mean_queries': np.where(ok, q.queries, np.minimum(q.queries, Q)).mean(),
                          'stream_ended': int((q.stream_ended & ~ok).sum())})
                rows.append({**base_cols(d, label, lv), 'setting': f'S4 Q={Q}', **o})
                # rows that S4 evades and none of S1-S3 does
                rows[-1]['evaded_only_by_S4'] = int((x.tree_index.isin(ev) & (x.best >= t)).sum())
            print(label, lv, flush=True)
    return pd.DataFrame(rows)


def step6(d):
    rows = []
    for label, sh in (('V2_r2 alone', 'v2r2'), ('RSE main', 'rse_main'), ('RSE clean', 'rse_clean'), ('CS-XGB', 'csxgb')):
        dirs = {'D0': os.path.join(ATTACKS, f'D0_{sh}_S2_K10'), 'D1': d.run_dir(label, 'S2'),
                'D2': os.path.join(ATTACKS, f'D2_{sh}_S2_K10')}
        # a run that did not finish is named and left out
        for c in [c for c, p in dirs.items() if not os.path.exists(os.path.join(p, 'attacks.csv'))]:
            print('missing', label, c)
            del dirs[c]
        r = d.rows_for(label, dirs)
        for lv in LEVELS:
            for c in dirs:
                rows.append({**base_cols(d, label, lv), 'setting': f'S2 {c}', **d.line(label, r, c, lv)})
    return pd.DataFrame(rows)


def models_table(d, labels):
    rows = []
    for label in labels:
        r = d.rows_for(label, {S: d.dir_of(label, S) for S in S3})
        for lv in LEVELS:
            for S in S3 + ('best',):
                rows.append({**base_cols(d, label, lv), 'setting': S, **d.line(label, r, S, lv)})
    return pd.DataFrame(rows)


def step8(d):
    rows = []
    models = {'V2_r2 alone': 'v2r2', 'RSE main': 'rse_main', 'RSE clean': 'rse_clean', 'CS-XGB': 'csxgb',
              'GraphSAGE': 'sage', 'SGNN': 'sgnn'}
    for label, sh in models.items():
        for k in (1, 2, 3, 4):
            if k == 1:
                dirs = {S: d.run_dir(label, S) for S in ('S1', 'S2')}
                f = os.path.join(FINAL, 'targets', 'sub250.csv') if sh == 'sgnn' else os.path.join(ROBUST, 'targets',
                                                                                                   'sample.csv')
            else:
                dirs = {S: os.path.join(ATTACKS, f't{k}_{sh}_{S}_K10') for S in ('S1', 'S2')}
                f = os.path.join(TARGETS, f'sample{k}_sub250.csv' if sh == 'sgnn' else f'sample{k}.csv')
            if not all(os.path.exists(os.path.join(p, 'comps.npz')) for p in dirs.values()):
                print('missing', label, k)
                continue
            r = d.rows_for(label, dirs, pd.read_csv(f))
            for lv in LEVELS:
                for c in ('S1', 'S2', 'best'):
                    rows.append({**base_cols(d, label, lv), 'sample': k, 'sample_rows': len(r), 'setting': c,
                                 **d.line(label, r, c, lv)})
    return pd.DataFrame(rows)


def main():
    k = sys.argv[1]
    out = os.path.join(EVAL, f'step{k}.csv')
    refuse_if_exists(out)
    d = RData()
    if k == '5':
        r = step5(d)
    elif k == '6':
        r = step6(d)
    elif k == '7':
        r = models_table(d, ['V2A clean', 'V2A FAAT', 'CS-XGB', 'V2_r2 alone'])
    elif k == '8':
        r = step8(d)
    elif k == '9':
        labs = ['V2_r2 alone', 'V2 feature-space AT', 'CS-XGB', 'GraphSAGE', 'GraphSAGE-FAAT']
        if os.path.exists(os.path.join(EVAL, 'thresholds_sageself.csv')):
            labs.append('GraphSAGE own FAAT')
        r = models_table(d, labs)
    r.to_csv(out, index=False)
    idx = ['model', 'level'] + (['sample'] if 'sample' in r else [])
    print(r.pivot_table(index=idx, columns='setting', values='recall_after', sort=False).round(3).to_string())
    print(r.pivot_table(index=idx, columns='setting', values='success', sort=False).round(3).to_string())
    if k == '8':
        b = r[r.setting == 'best']
        print(b.groupby(['model', 'level'], sort=False).recall_after.agg(['mean', 'std', 'min', 'max']).round(4).to_string())


if __name__ == '__main__':
    main()

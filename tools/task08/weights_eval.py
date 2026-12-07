# -*- coding: utf-8 -*-
# Task 8, step 4: evaluation of the weighted round-1 RSE models RSE_w{w} (tools\task08\build_weighted.py).
# Per w:
#   - validation (choice rule, validation only): clean validation OOF precision / recall / F1 / FPR and V2 clean
#     validation F1 (data\robust\eval\weights_validation.csv); recall after the K=10 S1 (score-minimising greedy)
#     attack on the 301-row stratified sample of illicit validation rows = (flagged and not evaded) / 301
#     (runs RSE_w<w>_val_S1_K10);
#   - test (reported, never used to choose): clean P2 test precision, recall, F1, AUPRC, licit FPR, FPR on licit
#     addresses with exactly 2 transactions; S2 beam success at K=10 (floor = own threshold) on the 500-row
#     step-2 sample (runs RSE_w<w>_S2_K10) and the recall after (per-step extrapolation as in analyse.py);
#     reference: RSE main (rounds 1+2, w=1) on the same sample (run rse_main_S2_K10).
# Rule: the recommended w is the smallest w whose validation recall after the K=10 greedy attack is within 2 points
# (0.02) of w = 1.0.
# Output: data\robust\eval\weights_table.csv (refuses to overwrite).
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from robust.common import ATTACKS, EVAL, TARGETS, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

WS = (0.1, 0.25, 0.5, 1.0)


def main():
    out = os.path.join(EVAL, 'weights_table.csv')
    refuse_if_exists(out)
    from rse.analysis import clean_metrics
    from rse.rows import base
    from robust.models import score_rows
    c = base()
    test, val = c['split'] == 'test', c['split'] == 'val'
    y = c['y'].astype(int)
    two = c['X'][:, 5] == 2
    vt = pd.read_csv(os.path.join(EVAL, 'weights_validation.csv')).set_index('w')
    nval = len(pd.read_csv(os.path.join(TARGETS, 'val_sample.csv')))
    sub = pd.read_csv(os.path.join(TARGETS, 'sample.csv'))
    recs = []
    specs = [(w, f'rsew:RSE_w{w:g}', f'RSE_w{w:g}') for w in WS] + [('RSE main (r2)', 'rse:RSE_r2', 'rse_main')]
    for w, spec, run in specs:
        sc, thr = score_rows(spec, c)
        cm = clean_metrics(y[test], sc[test], thr)
        rec = {'w': w, 'threshold': thr, 'test_precision': cm['precision'], 'test_recall': cm['recall'],
               'test_F1': cm['F1'], 'test_AUPRC': cm['AUPRC'], 'test_FPR': cm['FPR_licit'],
               'test_FPR_licit_2tx': float((sc[test & (y == 0) & two] >= thr).mean())}
        if w in WS:
            for k, v in vt.loc[w].items():
                if k.startswith('clean_val') or k.startswith('V2_'):
                    rec[k] = v
            va = pd.read_csv(os.path.join(ATTACKS, f'{run}_val_S1_K10', 'attacks.csv'))
            rec['val_attacked_rows'] = len(va)
            rec['val_S1_success'] = float(va.success.mean())
            rec['val_recall_before'] = len(va) / nval
            rec['val_recall_after_S1_K10'] = float((~va.success).sum()) / nval
            ta = pd.read_csv(os.path.join(ATTACKS, f'{run}_S2_K10', 'attacks.csv'))
        else:
            ta = pd.read_csv(os.path.join(ATTACKS, 'rse_main_S2_K10', 'attacks.csv'))
            keys = set(zip(sub.step, sub.address))
            ta = ta[[(s, a) in keys for s, a in zip(ta.step, ta.address)] & ta.flag_own]
        # recall after the S2 beam at the own threshold, extrapolated per step to all illicit test rows
        ill = test & (y == 1)
        fl = pd.Series((sc >= thr)[ill]).groupby(c['step'][ill]).sum()
        il = pd.Series(np.ones(ill.sum())).groupby(c['step'][ill]).sum()
        ev = ta.score_min < thr
        rate = ev.groupby(ta.step).mean().reindex(fl.index).fillna(float(ev.mean()))
        rec.update({'test_S2_attacked_rows': len(ta), 'test_S2_success_K10': float(ev.mean()),
                    'test_recall_after_S2_K10': float((fl.sum() - (rate * fl).sum()) / il.sum()),
                    'test_S2_median_lowest_score': float(ta.score_min.median()),
                    'test_S2_mean_fee_success_BTC': float(ta[ev].extra_fee_sat.mean() / 1e8) if ev.any() else np.nan})
        recs.append(rec)
    d = pd.DataFrame(recs)
    ref = float(d.loc[d.w == 1.0, 'val_recall_after_S1_K10'].iloc[0])
    ok = d[d.w.isin(WS) & (d.val_recall_after_S1_K10 >= ref - 0.02)]
    chosen = float(ok.w.astype(float).min())
    d['chosen_by_rule'] = d.w.map(lambda v: v == chosen)
    d.to_csv(out, index=False)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 40)
    print(d.T.to_string())
    print(f'rule: smallest w with validation recall after K=10 S1 within 0.02 of w=1.0 ({ref:.4f}) -> w = {chosen:g}')


if __name__ == '__main__':
    main()

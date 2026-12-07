# -*- coding: utf-8 -*-
# Task 8: fixed target samples (illicit P2 test rows only; no score is used to choose the sample).
#   sample <n> <out.csv>                         stratified sample (by step, numpy RandomState(seed)) of n illicit P2
#                                                test rows, flagged or not (src\rse\rows.stratified, as task 7)
#   sub <in.csv> <n> <out.csv>                   stratified sub-sample (by step, RandomState(1)) of a target file
#   within <sample.csv> <model label> <out.csv>  the sample rows the model flags at the LOWEST of its own threshold and
#                                                its three equal-FPR thresholds (data\robust\eval\thresholds.csv), so
#                                                one score-minimising run serves every operating point; the column
#                                                flag_own marks the rows flagged at the own threshold
#   val <n> <out.csv>                            stratified sample (RandomState(1)) of n illicit P2 VALIDATION rows
# Refuses to overwrite.
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from robust.common import EVAL, MODEL_SPECS, SHORT, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def illicit(split):
    z = np.load(os.path.join(EVAL, 'base_scores.npz'), allow_pickle=True)
    m = (z['split'] == split) & (z['y'] == 1)
    return pd.DataFrame({'step': z['step'][m].astype(int), 'address': z['address'][m], 'split': split,
                         'tree_index': z['tree_index'][m]}), z, m


def main():
    mode = sys.argv[1]
    out = sys.argv[-1]
    refuse_if_exists(out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    from rse.rows import stratified
    if mode == 'sample':
        df, _, _ = illicit('test')
        s = stratified(df, int(sys.argv[2]), 1)
        print(f'sample of {len(s)} of {len(df)} illicit test rows (stratified by step, seed 1)')
    elif mode == 'val':
        df, _, _ = illicit('val')
        s = stratified(df, int(sys.argv[2]), 1)
        print(f'sample of {len(s)} of {len(df)} illicit validation rows (stratified by step, seed 1)')
    elif mode == 'sub':
        df = pd.read_csv(sys.argv[2])
        s = stratified(df, int(sys.argv[3]), 1)
        print(f'sub-sample of {len(s)} of {len(df)} rows (stratified by step, seed 1)')
    elif mode == 'within':
        smp = pd.read_csv(sys.argv[2])
        label = sys.argv[3]
        th = pd.read_csv(os.path.join(EVAL, 'thresholds.csv'))
        th = th[th.model == label].set_index('level')['threshold']
        z = np.load(os.path.join(EVAL, 'base_scores.npz'), allow_pickle=True)
        sc = pd.Series(z[SHORT[label]], index=z['tree_index'])
        s = smp.copy()
        s['score_clean'] = sc.loc[s.tree_index.values].values
        lo = float(th.min())
        s['flag_own'] = s.score_clean >= th['own']
        s = s[s.score_clean >= lo]
        print(f'{label} ({MODEL_SPECS[label]}): {len(s)} of {len(smp)} sampled rows flagged at the lowest threshold '
              f'{lo:.6f}; {int(s.flag_own.sum())} at the own threshold {th["own"]:.6f}')
    elif mode == 'ownspec':
        # ownspec <sample.csv> <spec> <out.csv>: the sample rows (test or validation) the model flags at its own
        # threshold (used for the step-4 weighted RSE models)
        from robust.models import score_rows
        from rse.rows import base
        smp = pd.read_csv(sys.argv[2])
        c = base()
        sc, thr = score_rows(sys.argv[3], c)
        scs = pd.Series(sc, index=c['tree_index'])
        s = smp.copy()
        s['score_clean'] = scs.loc[s.tree_index.values].values
        s['flag_own'] = s.score_clean >= thr
        s = s[s.flag_own]
        print(f'{sys.argv[3]}: {len(s)} of {len(smp)} sampled rows flagged at the own threshold {thr:.6f}')
    else:
        raise ValueError(mode)
    s.to_csv(out, index=False)


if __name__ == '__main__':
    main()

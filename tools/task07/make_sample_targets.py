# -*- coding: utf-8 -*-
# Task 7: fixed target samples.
#   sample <n> <out.csv>                      a stratified sample (by step, numpy RandomState(1)) of n illicit P2 test
#                                             rows, flagged or not (the ablation sample)
#   within <sample.csv> <model spec> <out.csv> the rows of a sample that the model flags (its attack targets)
#   task6sgnn <out.csv>                       the 1,499 rows of the task-6 direct SGNN attack (same rows as task 6)
# Refuses to overwrite.
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from rse.common import TASK06, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def main():
    mode = sys.argv[1]
    out = sys.argv[-1]
    refuse_if_exists(out)
    from rse.rows import base, score_rows, stratified
    c = base()
    ill = (c['split'] == 'test') & (c['y'] == 1)
    df = pd.DataFrame({'step': c['step'][ill].astype(int), 'address': c['address'][ill], 'split': 'test',
                       'tree_index': c['tree_index'][ill]})
    if mode == 'sample':
        s = stratified(df, int(sys.argv[2]), 1)
        print(f'sample of {len(s)} of {len(df)} illicit test rows (stratified by step, seed 1)')
    elif mode == 'within':
        smp = pd.read_csv(sys.argv[2])
        sc, thr = score_rows(sys.argv[3], c)
        fl = {(int(a), b) for a, b in zip(c['step'][ill & (sc >= thr)], c['address'][ill & (sc >= thr)])}
        s = smp[[(int(a), b) in fl for a, b in zip(smp.step, smp.address)]]
        print(f'{sys.argv[3]}: flags {len(s)} of the {len(smp)} sampled rows')
    elif mode == 'task6sgnn':
        a = pd.read_csv(os.path.join(TASK06, 'direct_K2', 'attacks.csv'))
        s = a[['step', 'address']].drop_duplicates()
        s = s.merge(df, on=['step', 'address'], how='left')
        assert s.tree_index.notna().all()
        print(f'task-6 SGNN direct sample: {len(s)} rows')
    else:
        raise ValueError(mode)
    s.to_csv(out, index=False)


if __name__ == '__main__':
    main()

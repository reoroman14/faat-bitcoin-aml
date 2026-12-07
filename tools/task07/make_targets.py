# -*- coding: utf-8 -*-
# Task 7: target rows for an attack run = the illicit labelled P2 rows of the given splits that the given model flags
# (score >= its threshold), optionally a sample stratified by time step (numpy RandomState(seed), default 1).
# Usage: python make_targets.py <model spec> <splits e.g. fit,val> <out.csv> [n_sample|all] [seed]
#   model spec: rse:<name> | v2:<file> | sgnn | RF | XGB | CS-XGB | or
# Writes out.csv (step, address, split, tree_index, score). Refuses to overwrite.
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from rse.common import refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def main():
    spec, splits, out = sys.argv[1], sys.argv[2].split(','), sys.argv[3]
    n = sys.argv[4] if len(sys.argv) > 4 else 'all'
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 1
    refuse_if_exists(out)
    from rse.rows import base, score_rows, stratified
    c = base()
    s, thr = score_rows(spec, c)
    m = np.isin(c['split'], splits) & (c['y'] == 1) & (s >= thr)
    df = pd.DataFrame({'step': c['step'][m].astype(int), 'address': c['address'][m], 'split': c['split'][m],
                       'tree_index': c['tree_index'][m], 'score': s[m]})
    tot = int((np.isin(c['split'], splits) & (c['y'] == 1)).sum())
    print(f'{spec}: illicit rows in {splits}: {tot}; flagged: {len(df)} (threshold {thr})')
    if n != 'all':
        df = stratified(df, int(n), seed)
        print(f'stratified sample by step: {len(df)} rows (seed {seed})')
    df.to_csv(out, index=False)


if __name__ == '__main__':
    main()

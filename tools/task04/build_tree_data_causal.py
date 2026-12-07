# -*- coding: utf-8 -*-
# Task 4, step 5 (data): the tree-baseline rows of task 3 (tools\task03\out\tree_data.npz: labelled address rows,
# 237 features = columns [:, 2:] of the SGNN address arrays) with the first 55 feature columns (the wallet features)
# replaced by the causal values of data\causal_features\causal_wallet_features.npz. The 182 transaction-mean columns,
# the rows, their order and the labels are unchanged.
# Output: tools\task04\out\tree_data_causal.npz (same keys as tree_data.npz).
import os

import numpy as np

T3 = r'D:\BitcoinAML_SGNN\tools\task03\out'
OUT = r'D:\BitcoinAML_SGNN\tools\task04\out'
CAUSAL = r'D:\BitcoinAML_SGNN\data\causal_features\causal_wallet_features.npz'

d = dict(np.load(os.path.join(T3, 'tree_data.npz'), allow_pickle=False))
c = np.load(CAUSAL, allow_pickle=False)
# global index of every (step, row) in the causal file, which holds every address row of every step in order
step_sizes = np.bincount(c['step'], minlength=50)[1:]
offsets = np.concatenate([[0], np.cumsum(step_sizes)[:-1]])
gidx = offsets[d['step'] - 1] + d['row']
assert (c['step'][gidx] == d['step']).all() and (c['row'][gidx] == d['row']).all()
assert (c['address'][gidx] == d['address']).all(), 'address of a tree row differs from the causal file'
X = d['X'].copy()
assert X.shape[1] == 237
X[:, :55] = c['X'][gidx]
assert (X[:, 55:] == d['X'][:, 55:]).all()
assert np.isfinite(X).all()
changed = ~np.all(np.isclose(X[:, :55], d['X'][:, :55], rtol=1e-6, atol=1e-12), axis=1)
d['X'] = X
np.savez(os.path.join(OUT, 'tree_data_causal.npz'), **d)
print(f'rows {len(X):,}; rows whose 55 wallet features differ from task 3 (whole history): {changed.sum():,} '
      f'({changed.mean():.4f}); per step changed share:')
for s in range(1, 50):
    m = d['step'] == s
    print(f'  step {s}: rows {m.sum()}, changed {changed[m].mean():.4f}')

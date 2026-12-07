# -*- coding: utf-8 -*-
# Task 4 (builder test): for 5 cutoffs, the features of 2,000 random addresses computed with the `addresses=` subset
# path must equal the rows of the same addresses in a build over all addresses with the same cutoff; a block-number
# cutoff at the last block of a time step must equal the time-step cutoff.
import sys
import time

import numpy as np

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from features.address_features import build_address_features
from features.raw_edges import load_elliptic_edges

t0 = time.time()
e = load_elliptic_edges()
rng = np.random.RandomState(0)
for cutoff in [3, 17, 30, 34, 42]:
    full = build_address_features(e, cutoff=cutoff)
    pick = rng.choice(full.index.values, size=2000, replace=False)
    sub = build_address_features(e, cutoff=cutoff, addresses=pick)
    a, b = sub.values, full.loc[pick].values
    ok = np.all(np.abs(a - b) <= 1e-12 * np.abs(b) + 1e-15)
    last_block = int(e.loc[e['time_step'] == cutoff, 'block_number'].max())
    byblock = build_address_features(e, cutoff=last_block, cutoff_on='block_number', addresses=pick)
    ok_b = np.allclose(byblock.values, a, rtol=0, atol=0)
    print(f'cutoff {cutoff}: {len(full):,} addresses with edges <= cutoff; subset == full build: {ok}; '
          f'block cutoff {last_block} == step cutoff: {ok_b} ({time.time() - t0:.0f} s)', flush=True)
    assert ok and ok_b
# an address without edges up to the cutoff gets NaN
late = e.groupby('address')['time_step'].min()
a_late = late.index[late.values == 49][0]
r = build_address_features(e, cutoff=10, addresses=[a_late])
assert r.isna().all(axis=None)
print(f'address first active in step 49, cutoff 10 -> all NaN: True. done {time.time() - t0:.0f} s')

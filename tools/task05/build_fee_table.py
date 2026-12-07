# -*- coding: utf-8 -*-
# Task 5: the fee table (computed once from the raw edges, src\attack\market.py) and a resolved view of it.
# Outputs (data\attacks\, refuses to run if any exists):
#   fee_table.csv           every observed (time_step, n_in, n_out): n_txs, p10_sat, median_sat, p90_sat
#   fee_table_resolved.csv  for every step 1..49 and every shape with n_in, n_out in 1..6: the values lookup()
#                           returns (with the shape used and whether it is exact), i.e. the fees the attack pays
#   donor_shape_coverage.csv  per step: number of non-illicit transactions available as donors and of distinct shapes
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from attack.data import load_edges, CACHE  # noqa: E402
from attack.market import build_fee_table, FeeTable, tx_table, MIN_TXS  # noqa: E402

OUT = r'D:\BitcoinAML_SGNN\data\attacks'
files = [os.path.join(OUT, f) for f in ('fee_table.csv', 'fee_table_resolved.csv', 'donor_shape_coverage.csv')]
for p in files:
    if os.path.exists(p):
        sys.exit(f'refusing to run: {p} exists')
t0 = time.time()
e = load_edges()
ft = build_fee_table(e)
ft.to_csv(files[0], index=False)
F = FeeTable(ft)
rows = []
for s in range(1, 50):
    for i in range(1, 7):
        for o in range(1, 7):
            p10, med, p90, used, exact = F.lookup(s, i, o)
            rows.append({'time_step': s, 'n_in': i, 'n_out': o, 'p10_sat': p10, 'median_sat': med, 'p90_sat': p90,
                         'shape_used': f'{used[0]}x{used[1]}', 'exact': exact})
res = pd.DataFrame(rows)
res.to_csv(files[1], index=False)
z = np.load(os.path.join(CACHE, 'tx_features.npz'))
cls = pd.Series(z['tx_class'], index=z['txId'])
t = tx_table(e)
t['cls'] = t['txId'].map(cls).values
cov = t[t['cls'] != 1].groupby('time_step').apply(
    lambda g: pd.Series({'donor_txs': len(g), 'shapes': len(g[['n_in', 'n_out']].drop_duplicates())}))
cov.to_csv(files[2])
print(f'fee table: {len(ft):,} (step, shape) cells, {int((ft.n_txs >= MIN_TXS).sum()):,} with >= {MIN_TXS} txs')
for shp in [(1, 1), (1, 2), (2, 1), (1, 3), (2, 2)]:
    r = res[(res.n_in == shp[0]) & (res.n_out == shp[1])]
    print(f'shape {shp}: exact in {int(r.exact.sum())}/49 steps; median fee over steps 35-49 (BTC): '
          + ' '.join(f'{v / 1e8:.5f}' for v in r[r.time_step >= 35]['median_sat']))
r = res[(res.n_in == 1) & (res.n_out == 1) & (res.time_step >= 35)]
print('1x1 p10 / p90 over steps 35-49 (BTC): ' + ' '.join(f'{a / 1e8:.5f}/{b / 1e8:.5f}' for a, b in zip(r.p10_sat, r.p90_sat)))
print(f'done {time.time() - t0:.0f} s')

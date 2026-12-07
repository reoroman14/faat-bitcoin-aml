# -*- coding: utf-8 -*-
# Task 5, step 2: test of src\attack\local_rebuild.py.
# For 3,000 random P2 test rows (address, step) (numpy RandomState(1)), the row rebuilt from the small local edge
# table must equal the task-4 causal row of tools\task04\out\tree_data_causal.npz: the 55 wallet features within
# 1e-9 relative difference, the 182 transaction-mean columns bit for bit. Also checked: the fast csv round trip equals
# the literal DataFrame round trip on the whole transaction-feature matrix; the fee of every local transaction equals
# the raw fee; and the time of one call (extraction + rebuild of one row), single and batched.
import sys
import time

import numpy as np

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from attack.data import load_tree_data, p2_selectors, load_edges, CACHE  # noqa: E402
from attack.local_rebuild import (GlobalData, extract_state, rebuild_rows, csv_round_trip,  # noqa: E402
                                  csv_round_trip_dataframe)

SEED = 1
N = 3000
t0 = time.time()
z = np.load(CACHE + r'\tx_features.npz')
raw = z['X']
fast, slow = csv_round_trip(raw), csv_round_trip_dataframe(raw)
# NaN occur only in the 17 non-anonymous columns of the 965 transactions that have no edge (never used); NaN == NaN here
same = np.array_equal(fast, slow, equal_nan=True)
changed = np.mean((fast != raw) & ~np.isnan(raw))
print(f'csv round trip, fast vs DataFrame form, on the {raw.shape} transaction-feature matrix: identical {same} '
      f'(NaN cells: {int(np.isnan(raw).sum()):,}, all in {int(np.isnan(raw).any(axis=1).sum())} rows); values changed by '
      f'the round trip: {changed:.6f} ({time.time() - t0:.0f} s)', flush=True)
assert same
G = GlobalData()
print(f'global data loaded ({time.time() - t0:.0f} s)', flush=True)
d = load_tree_data()
sel = p2_selectors(d)
idx_test = np.where(sel['test'])[0]
pick = np.random.RandomState(SEED).choice(idx_test, size=N, replace=False)
ref = d['X'][pick]
states = []
t1 = time.time()
for i in pick:
    states.append(extract_state(G, d['address'][i], int(d['step'][i])))
t_extract = (time.time() - t1) / N
# fees of the local transactions vs the raw edge table
e = G.edges
raw_fee = dict(zip(e['txId'].values, np.round(e['tx_fee_btc'].values * 1e8).astype(np.int64)))
bad_fee = sum(tx.fee != raw_fee[tx.txId] for s in states for tx in s.txs.values())
n_tx = sum(len(s.txs) for s in states)
print(f'local states: {N:,}, transactions {n_tx:,} (mean {n_tx / N:.1f}, max {max(len(s.txs) for s in states)}), '
      f'edges mean {np.mean([sum(len(t.ins) + len(t.outs) for t in s.txs.values()) for s in states]):.1f}; '
      f'fee differs from the raw fee: {bad_fee}', flush=True)
assert bad_fee == 0
got = np.vstack([rebuild_rows(G, [(s, [s.a])]) for s in states[:200]] +
                [rebuild_rows(G, [(s, [s.a]) for s in states[200:]])])
w_ok = np.all(np.isclose(got[:, :55], ref[:, :55], rtol=1e-9, atol=0), axis=1)
m_ok = np.all(got[:, 55:] == ref[:, 55:], axis=1)
w_max = np.max(np.abs(got[:, :55] - ref[:, :55]) / np.maximum(np.abs(ref[:, :55]), 1e-300))
w_exact = np.mean(np.all(got[:, :55] == ref[:, :55], axis=1))
print(f'rows {N:,} (200 rebuilt one by one, the rest in one batch): 55 wallet features within 1e-9 relative: '
      f'{w_ok.sum():,}/{N:,} (bit-identical {w_exact:.4f}, max relative diff {w_max:.3g}); 182 mean columns bit-identical: '
      f'{m_ok.sum():,}/{N:,}; illicit rows among them {int(d["y"][pick].sum())}')
for i in np.where(~(w_ok & m_ok))[0][:5]:
    print('  mismatch', d['address'][pick[i]], d['step'][pick[i]])
assert w_ok.all() and m_ok.all()
# timing of one call
reps = 200
t1 = time.time()
for i in pick[:reps]:
    s = extract_state(G, d['address'][i], int(d['step'][i]))
    rebuild_rows(G, [(s, [s.a])])
t_one = (time.time() - t1) / reps
t1 = time.time()
rebuild_rows(G, [(s, [s.a]) for s in states[:50]])
t_b50 = time.time() - t1
print(f'time per call: extraction {t_extract * 1e3:.1f} ms; extraction + rebuild of one row {t_one * 1e3:.1f} ms; '
      f'one batched rebuild of 50 rows {t_b50 * 1e3:.1f} ms ({t_b50 / 50 * 1e3:.1f} ms per row)')
print(f'done {time.time() - t0:.0f} s')

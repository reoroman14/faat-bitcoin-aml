# -*- coding: utf-8 -*-
# Task 5: exact emulation of the summation order and the csv round trips behind SGNN's 182 transaction-mean columns.
# SGNN (dataloader\preprocess\process_address.py) computes, with pandas 2.1.1:
#   f1 = merge(addr_tx, wallets_features without Time step and without duplicate rows, on='address')   (inner)
#   f2 = merge(f1, txs_features.csv, on='txId')                                                        (inner)
#   f2.drop_duplicates() -> wallets_features_with_tx_features.csv   (written with to_csv, read back with read_csv)
#   groupby(['address', 'Time step']).mean() -> wallets_features_with_tx_features_mean.csv  (to_csv, then read_csv
#   in utils\dataset_utils.get_all_np_list)
# The mean depends (in the last bit) on the order of the rows inside each group and on how often a row repeats (an
# address with k distinct wallet rows repeats each of its transactions k times). This script replays the two merges
# on key columns only, so the row order and multiplicity of every (address, txId) pair are exactly those of SGNN.
# Output: data\attacks\cache\addr_tx_order.pkl with columns address, txId, time_step, mult (number of copies of the
#         pair in SGNN's frame), order (position of the first copy in SGNN's frame). Refuses to run if it exists.
# Check: the 182 means of every labelled tree row, recomputed in this order with mult copies and passed through the
# same csv round trip, are compared bit by bit with tools\task04\out\tree_data_causal.npz.
import io
import os
import sys
import time

import numpy as np
import pandas as pd

DATA = r'D:\BitcoinAML_SGNN\baseline\SGNN_work\data'
CACHE = r'D:\BitcoinAML_SGNN\data\attacks\cache'
OUT = os.path.join(CACHE, 'addr_tx_order.pkl')
if os.path.exists(OUT):
    sys.exit(f'refusing to run: {OUT} exists')
t0 = time.time()
a_in = pd.read_csv(os.path.join(DATA, 'AddrTx_edgelist.csv'))
a_out = pd.read_csv(os.path.join(DATA, 'TxAddr_edgelist.csv'))
a_in.columns = ['address', 'txId']
a_out.columns = ['txId', 'address']
addr_tx = pd.concat([a_in[['address', 'txId']], a_out[['address', 'txId']]], axis=0)
# wallet rows after dropping Time step and duplicate rows: wid numbers the distinct rows of each address
w = pd.read_csv(os.path.join(DATA, 'wallets_features.csv'))
w = w.drop(columns=['Time step']).drop_duplicates()
w_keys = pd.DataFrame({'address': w['address'].values, 'wid': np.arange(len(w))})
print(f'wallet rows without Time step and duplicates: {len(w):,} for {w["address"].nunique():,} addresses '
      f'({time.time() - t0:.0f} s)', flush=True)
del w
tf = np.load(os.path.join(CACHE, 'tx_features.npz'), allow_pickle=False)
tx_keys = pd.DataFrame({'txId': tf['txId'], 'time_step': tf['time_step'].astype(np.int64)})
f1 = pd.merge(addr_tx, w_keys, on='address')
f2 = pd.merge(f1, tx_keys, on='txId')
f2 = f2.drop_duplicates(['address', 'txId', 'wid']).reset_index(drop=True)
f2['pos'] = np.arange(len(f2))
print(f'SGNN frame rows {len(f2):,} ({time.time() - t0:.0f} s)', flush=True)
g = f2.groupby(['address', 'txId'], sort=False)
order = pd.DataFrame({'time_step': g['time_step'].first(), 'mult': g.size(), 'order': g['pos'].min()}).reset_index()
order = order.sort_values('order', kind='mergesort').reset_index(drop=True)
print(f'pairs {len(order):,}; pairs repeated (address with several wallet rows): {(order["mult"] > 1).sum():,}')


def csv_round_trip(a):
    # the value of `a` after DataFrame.to_csv and pandas.read_csv with default settings
    b = io.StringIO()
    pd.DataFrame(a).to_csv(b, index=False)
    b.seek(0)
    return pd.read_csv(b).values


# check on all labelled tree rows
d = np.load(r'D:\BitcoinAML_SGNN\tools\task04\out\tree_data_causal.npz', allow_pickle=False)
rows = pd.DataFrame({'address': d['address'], 'time_step': d['step'].astype(np.int64)})
sel = order.merge(rows.drop_duplicates(), on=['address', 'time_step'], how='inner').sort_values('order', kind='mergesort')
sel = sel.loc[sel.index.repeat(sel['mult'])]
pos = pd.Series(np.arange(len(tf['txId'])), index=tf['txId'])
X = csv_round_trip(tf['X'])[pos[sel['txId']].values]
fr = pd.DataFrame(X)
fr.insert(0, 'address', sel['address'].values)
fr.insert(1, 'time_step', sel['time_step'].values)
got = fr.groupby(['address', 'time_step']).mean().reindex(pd.MultiIndex.from_frame(rows)).values
got = csv_round_trip(got)
ref = d['X'][:, 55:]
exact = np.all(got == ref, axis=1)
print(f'tree rows {len(rows):,}: 182 columns bit-identical in {exact.sum():,} rows ({exact.mean():.6f}); values '
      f'bit-identical {np.mean(got == ref):.8f}; max abs diff {np.abs(got - ref).max():.3g}')
for i in np.where(~exact)[0][:5]:
    j = int(np.argmax(np.abs(got[i] - ref[i]) / np.maximum(np.abs(ref[i]), 1e-300)))
    print(f'  example {rows.iloc[i].tolist()}: column {tf["columns"][j]} got {got[i, j]!r} ref {ref[i, j]!r}')
order.to_pickle(OUT)
print(f'saved {OUT} ({time.time() - t0:.0f} s)')

# -*- coding: utf-8 -*-
# Task 5, check of the 182 transaction-mean columns. SGNN's preprocessing (dataloader\preprocess\process_address.py,
# functions get_address_feature_with_tx_feature_repeat() and get_addr_feature_with_tx_feature_mean()) builds them as:
#   addr_tx = concat(AddrTx_edgelist[address, txId], TxAddr_edgelist[address, txId])   (inputs first, then outputs)
#   merge with wallets_features (Time step dropped, duplicates dropped) on address, merge with txs_features.csv on
#   txId (Time step taken from the transaction), drop duplicate rows, group by (address, Time step), mean.
# This script recomputes the 182 means the same way for every labelled tree row (tools\task04\out\tree_data_causal.npz)
# and compares them with columns 55..236 of the tree data (= columns 57..238 of SGNN's address arrays).
# It also compares the (address, txId) pairs of AddrTx/TxAddr with those of the value edge table used by the builder.
# Output: printed statistics (log logs\task05_step0_check_tx_mean.log) and data\attacks\cache\addr_tx_pairs.pkl
# (the deduplicated address-transaction pairs in SGNN order, used by src\attack\local_rebuild.py).
import os
import sys
import time

import numpy as np
import pandas as pd

DATA = r'D:\BitcoinAML_SGNN\baseline\SGNN_work\data'
CACHE = r'D:\BitcoinAML_SGNN\data\attacks\cache'
OUT = os.path.join(CACHE, 'addr_tx_pairs.pkl')
if os.path.exists(OUT):
    sys.exit(f'refusing to run: {OUT} exists')
t0 = time.time()
a_in = pd.read_csv(os.path.join(DATA, 'AddrTx_edgelist.csv'))
a_out = pd.read_csv(os.path.join(DATA, 'TxAddr_edgelist.csv'))
print('AddrTx columns', list(a_in.columns), len(a_in), '| TxAddr columns', list(a_out.columns), len(a_out))
a_in.columns = ['address', 'txId']
a_out.columns = ['txId', 'address']
pairs = pd.concat([a_in[['address', 'txId']].assign(direction='in'), a_out[['address', 'txId']].assign(direction='out')],
                  ignore_index=True)
tf = np.load(os.path.join(CACHE, 'tx_features.npz'), allow_pickle=False)
tx_step = pd.Series(tf['time_step'], index=tf['txId'])
pairs['time_step'] = pairs['txId'].map(tx_step)
print(f'pairs {len(pairs):,}; pairs whose tx is not in txs_features.csv: {pairs["time_step"].isna().sum():,}')
pairs = pairs[pairs['time_step'].notna()]
pairs['time_step'] = pairs['time_step'].astype(np.int64)
# SGNN drops duplicate rows after the merge: an address that is input and output of the same tx counts the tx once
dedup = pairs.drop_duplicates(['address', 'txId']).reset_index(drop=True)
print(f'deduplicated (address, txId) pairs {len(dedup):,}')

e = pd.read_pickle(os.path.join(CACHE, 'edges.pkl'))
ep = e[['address', 'txId']].drop_duplicates()
m = dedup.merge(ep.assign(in_edges=1), on=['address', 'txId'], how='left')
only_pairs = m['in_edges'].isna()
m2 = ep.merge(dedup[['address', 'txId']].assign(in_pairs=1), on=['address', 'txId'], how='left')
print(f'pairs not in the value edge table: {only_pairs.sum():,} (txs {m.loc[only_pairs, "txId"].nunique():,}); '
      f'edge-table pairs not in AddrTx/TxAddr: {m2["in_pairs"].isna().sum():,}')
edge_txs = set(e['txId'].unique())
print(f'txs of txs_features.csv not in the edge table: {len(set(tf["txId"]) - edge_txs):,}; '
      f'of these, txs that appear in AddrTx/TxAddr pairs: {dedup.loc[~dedup["txId"].isin(edge_txs), "txId"].nunique():,}')
dedup.to_pickle(OUT)

# recompute the 182 means for every labelled tree row and compare
d = np.load(r'D:\BitcoinAML_SGNN\tools\task04\out\tree_data_causal.npz', allow_pickle=False)
rows = pd.DataFrame({'address': d['address'], 'time_step': d['step'].astype(np.int64)})
sel = dedup.merge(rows.drop_duplicates(), on=['address', 'time_step'], how='inner')
pos = pd.Series(np.arange(len(tf['txId'])), index=tf['txId'])
X = tf['X'][pos[sel['txId']].values]
fr = pd.DataFrame(X, columns=[str(c) for c in tf['columns']])
fr.insert(0, 'address', sel['address'].values)
fr.insert(1, 'time_step', sel['time_step'].values)
mean = fr.groupby(['address', 'time_step']).mean()
got = mean.reindex(pd.MultiIndex.from_frame(rows)).values
ref = d['X'][:, 55:]
exact = np.all(got == ref, axis=1)
close = np.all(np.isclose(got, ref, rtol=1e-12, atol=0), axis=1)
print(f'tree rows {len(rows):,}: 182 columns bit-identical in {exact.sum():,} rows ({exact.mean():.6f}); '
      f'within 1e-12 relative in {close.sum():,} ({close.mean():.6f}); max abs diff {np.nanmax(np.abs(got - ref)):.3g}')
n_tx = sel.groupby(['address', 'time_step']).size().reindex(pd.MultiIndex.from_frame(rows)).values
print(f'rows with a tx that is not in the edge table: '
      f'{rows.merge(sel[~sel["txId"].isin(edge_txs)][["address", "time_step"]].drop_duplicates(), how="inner").shape[0]:,}')
print(f'txs per row: mean {n_tx.mean():.3f}, max {n_tx.max()}, share with 1 tx {np.mean(n_tx == 1):.4f}')
bad = np.where(~exact)[0][:5]
for i in bad:
    j = np.argmax(np.abs(got[i] - ref[i]))
    print(f'  example {rows.iloc[i].tolist()}: column {tf["columns"][j]} got {got[i, j]!r} ref {ref[i, j]!r}, txs {n_tx[i]}')
print(f'done {time.time() - t0:.0f} s')

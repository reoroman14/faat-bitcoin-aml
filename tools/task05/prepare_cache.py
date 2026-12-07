# -*- coding: utf-8 -*-
# Task 5, preparation: cache the inputs that every later task-5 script needs, so they are read from the raw csv once.
# Outputs (data\attacks\cache\, the script refuses to run if any exists):
#   edges.pkl        the Elliptic++ edge table of src\features\raw_edges.load_elliptic_edges() (1,314,241 rows),
#                    in its original row order, plus an integer column value_sat (= round(value_btc * 1e8))
#   tx_features.npz  txId, time_step, class (1 illicit, 2 licit, 3 unknown, from txs_classes.csv, 203,769 txs) and the 182
#                    Elliptic++ transaction features (txs_features.csv without txId and Time step), in file order,
#                    plus the 182 column names
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from features.raw_edges import load_elliptic_edges, SATOSHI_PER_BTC

DATA = r'D:\BitcoinAML_SGNN\baseline\SGNN_work\data'
CACHE = r'D:\BitcoinAML_SGNN\data\attacks\cache'
OUTS = [os.path.join(CACHE, 'edges.pkl'), os.path.join(CACHE, 'tx_features.npz')]
for p in OUTS:
    if os.path.exists(p):
        sys.exit(f'refusing to run: {p} exists')
os.makedirs(CACHE, exist_ok=True)
t0 = time.time()
e = load_elliptic_edges()
e['value_sat'] = np.round(e['value_btc'].values * SATOSHI_PER_BTC).astype(np.int64)
assert np.allclose(e['value_sat'].values / SATOSHI_PER_BTC, e['value_btc'].values, rtol=0, atol=1e-12)
print(f'edges {len(e):,} rows, {e["txId"].nunique():,} txs, {e["address"].nunique():,} addresses ({time.time() - t0:.0f} s)', flush=True)
e.to_pickle(OUTS[0])

tf = pd.read_csv(os.path.join(DATA, 'txs_features.csv'))
cols = [c for c in tf.columns if c not in ('txId', 'Time step')]
assert len(cols) == 182, len(cols)
cl = pd.read_csv(os.path.join(DATA, 'txs_classes.csv'))
cls = tf[['txId']].merge(cl, on='txId', how='left')['class']
assert cls.notna().all()
np.savez(OUTS[1], txId=tf['txId'].values.astype(np.int64), time_step=tf['Time step'].values.astype(np.int16),
         tx_class=cls.values.astype(np.int8), X=tf[cols].values.astype(np.float64), columns=np.array(cols))
print(f'tx features {tf.shape}, classes {cls.value_counts().to_dict()} ({time.time() - t0:.0f} s)')

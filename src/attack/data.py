# -*- coding: utf-8 -*-
# Shared data access for the attack code: cached edge table, transaction features, SGNN pair order, tree data rows
# and the P2 row selectors (the same selection as tools\task03\tree_baselines.py / tools\task04\tree_baselines.py).
import os

import numpy as np
import pandas as pd

ROOT = r'D:\BitcoinAML_SGNN'
CACHE = os.path.join(ROOT, 'data', 'attacks', 'cache')
T3 = os.path.join(ROOT, 'tools', 'task03', 'out')
TREE_DATA = os.path.join(ROOT, 'tools', 'task04', 'out', 'tree_data_causal.npz')
DUST_SAT = 546
SAT = 100_000_000


def load_edges():
    # Elliptic++ edge table (src\features\raw_edges format) plus value_sat (integer satoshi), original row order
    return pd.read_pickle(os.path.join(CACHE, 'edges.pkl'))


def load_tx_features():
    # dict with txId, time_step, tx_class, X (203,769 x 182, values after SGNN's csv round trip) and columns
    # (cached by tools\task05\cache_tx_features_rt.py; computed here if the cache does not exist)
    z = np.load(os.path.join(CACHE, 'tx_features.npz'), allow_pickle=False)
    out = {k: z[k] for k in z.files}
    rt = os.path.join(CACHE, 'tx_features_X_roundtrip.npy')
    if os.path.exists(rt):
        out['X'] = np.load(rt)
    else:
        from attack.local_rebuild import csv_round_trip
        out['X'] = csv_round_trip(out['X'])
    return out


def load_pair_order():
    # (address, txId) pairs with SGNN's summation order of the 182 means (tools\task05\build_tx_mean_order.py)
    return pd.read_pickle(os.path.join(CACHE, 'addr_tx_order.pkl'))


def load_tree_data():
    z = np.load(TREE_DATA, allow_pickle=False)
    return {k: z[k] for k in z.files}


def p2_selectors(data):
    # boolean selectors over the tree rows: fit (P2 train mask), val, test; identical to the task 3/4 tree scripts
    steps_all = np.load(os.path.join(T3, 'address_steps.npz'), allow_pickle=False)
    step_sizes = np.bincount(steps_all['step'], minlength=50)[1:]
    offsets = np.concatenate([[0], np.cumsum(step_sizes)[:-1]])
    gidx = offsets[data['step'] - 1] + data['row']
    p2 = np.load(os.path.join(T3, 'masks_SGNN_temporal_P2.npz'))
    assert (p2['address_y'][gidx] == data['y']).all()
    return {'fit': p2['address_train_mask'][gidx], 'val': p2['address_val_mask'][gidx],
            'test': p2['address_test_mask'][gidx]}

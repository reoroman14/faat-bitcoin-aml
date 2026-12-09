# -*- coding: utf-8 -*-
# Task 14: the part of src\attack\local_rebuild.GlobalData that the attacks on the subset need (the starting states of the 100 rows,
# and the transaction features, donors and fees of steps 35-49), saved once in data\v15\work\slim.pkl, so that a worker process needs
# about 0.5 GB less of RAM. The code that uses it (rebuild_rows, TreeScorer, VecDonor, FeeTable, check) is imported unchanged.
# Usage: python slim.py   (writes the file)
import os
import pickle
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task14')
from t14 import SUBSET, WORK  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FILE = os.path.join(WORK, 'slim.pkl')


class SlimData:
    keep_changed_features = False


def build():
    from attack.local_rebuild import extract_state
    from review.models import global_data
    G, _ = global_data('D1')
    s = pd.read_csv(SUBSET)
    steps = set(range(35, 50))
    m = G.edges.time_step.isin(steps).values
    ids = np.unique(G.edges.txId.values[m])
    pos = G.tx_pos.loc[ids].values
    tx_pos = pd.Series(np.arange(len(ids)), index=ids)
    vd = G.vecdonor
    d = {'s0': {(r.address, int(r.step)): extract_state(G, r.address, int(r.step)) for r in s.itertuples()}, 'tx_ids': ids,
         'tx_X': G.tx_X[pos], 'fees': G.fees, 'mode': vd.mode, 'by_step': {t: v for t, v in vd.by_step.items() if t in steps},
         'block_range': {t: G.block_range[t] for t in steps}}
    assert len(tx_pos) == len(d['tx_X'])
    os.makedirs(WORK, exist_ok=True)
    with open(FILE, 'wb') as f:
        pickle.dump(d, f, protocol=5)
    print(len(d['s0']), 'states;', len(ids), 'transactions;', round(os.path.getsize(FILE) / 1e6), 'MB')


def load():
    from attack2.donors2 import VecDonor
    with open(FILE, 'rb') as f:
        d = pickle.load(f)
    G = SlimData()
    G.s0, G.tx_X, G.fees, G.block_range = d['s0'], d['tx_X'], d['fees'], d['block_range']
    G.tx_pos = pd.Series(np.arange(len(d['tx_ids'])), index=d['tx_ids'])
    v = VecDonor.__new__(VecDonor)
    v.mode, v.k, v.tx_X, v.tx_pos, v.by_step, v.cls = d['mode'], 1, G.tx_X, G.tx_pos, d['by_step'], {}
    v._ids_cache, v._vec_cache = {}, {}
    assert v.mode == 'D1'
    G.vecdonor = v
    return G


if __name__ == '__main__':
    build()

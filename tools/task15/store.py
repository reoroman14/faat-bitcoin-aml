# -*- coding: utf-8 -*-
# Task 15: the data the attacks need, saved once so that a worker process stays small (idea of tools\task14\slim.py):
#   data\v16\work\store\tx_X.npy   the 182 transaction features of all transactions (opened memory-mapped, shared by the processes)
#   meta.pkl                       transaction ids, fees, D1 donor index, block ranges (all steps)
#   states.bin / states.npz        the starting state (src\attack\local_rebuild.extract_state) of every illicit P2 row (fit, val, test)
# The code that uses them (rebuild_rows, VecDonor, FeeTable, check) is imported unchanged.
# Usage: python store.py   (writes the files, refuses to overwrite)
import os
import pickle
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task15')
from t15 import STORE, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


class StoreData:
    keep_changed_features = False


def build():
    refuse_if_exists(STORE)
    os.makedirs(STORE)
    from attack.local_rebuild import extract_state
    from review.models import global_data
    from rse.rows import base
    G, _ = global_data('D1')
    np.save(os.path.join(STORE, 'tx_X.npy'), np.ascontiguousarray(G.tx_X))
    vd = G.vecdonor
    with open(os.path.join(STORE, 'meta.pkl'), 'wb') as f:
        pickle.dump({'tx_ids': G.tx_pos.index.values, 'fees': G.fees, 'mode': vd.mode, 'by_step': vd.by_step,
                     'block_range': G.block_range}, f, protocol=5)
    assert (G.tx_pos.values == np.arange(len(G.tx_pos))).all()
    c = base()
    ok = c['y'] == 1
    off, tree = [0], []
    with open(os.path.join(STORE, 'states.bin'), 'wb') as f:
        for a, t, i in zip(c['address'][ok], c['step'][ok], c['tree_index'][ok]):
            f.write(pickle.dumps(extract_state(G, str(a), int(t)), protocol=5))
            off.append(f.tell())
            tree.append(int(i))
    np.savez(os.path.join(STORE, 'states.npz'), tree_index=np.array(tree), offset=np.array(off, dtype=np.int64),
             split=c['split'][ok], step=c['step'][ok], address=c['address'][ok])
    print(len(tree), 'states', off[-1] / 1e6, 'MB; transactions', G.tx_X.shape, G.tx_X.dtype)


def load():
    from attack2.donors2 import VecDonor
    with open(os.path.join(STORE, 'meta.pkl'), 'rb') as f:
        d = pickle.load(f)
    G = StoreData()
    G.tx_X = np.load(os.path.join(STORE, 'tx_X.npy'), mmap_mode='r')
    G.tx_pos = pd.Series(np.arange(len(d['tx_ids'])), index=d['tx_ids'])
    G.fees, G.block_range = d['fees'], d['block_range']
    v = VecDonor.__new__(VecDonor)
    v.mode, v.k, v.tx_X, v.tx_pos, v.by_step, v.cls = d['mode'], 1, G.tx_X, G.tx_pos, d['by_step'], {}
    v._ids_cache, v._vec_cache = {}, {}
    assert v.mode == 'D1'
    G.vecdonor = v
    z = np.load(os.path.join(STORE, 'states.npz'))
    G.state_pos = {int(i): (int(a), int(b)) for i, a, b in zip(z['tree_index'], z['offset'][:-1], z['offset'][1:])}
    G.s0 = {}
    return G


def state(tree_index, G):
    a, b = G.state_pos[int(tree_index)]
    with open(os.path.join(STORE, 'states.bin'), 'rb') as f:
        f.seek(a)
        return pickle.loads(f.read(b - a))


if __name__ == '__main__':
    build()

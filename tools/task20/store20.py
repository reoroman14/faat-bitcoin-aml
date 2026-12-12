# -*- coding: utf-8 -*-
# Task 20: starting states of licit addresses, saved once so that a worker process stays small (the idea of tools\task15\store.py, which
# holds the illicit rows only). The transaction features and the meta data (fees, D1 donor index, block ranges) are those of the task-15
# store (data\v16\work\store\tx_X.npy, meta.pkl; read only, memory-mapped). Here only the starting states are added:
#   data\v20\store\states.bin / states.npz   src\attack\local_rebuild.extract_state of every labelled licit row of steps 1-34 and of the
#                                            2,000 task-19 sample rows (P2 test). P3 test rows are steps 25-34, so they are included.
# Usage: python store20.py build   (refuses to overwrite)
# load() returns the task-15 store data object (tools\task15\store.load, imported) with the licit states in G.state_pos; state() reads one.
import os
import pickle
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task20')
from t20 import ROOT, V19, V20, refuse_if_exists  # noqa: E402

sys.path.insert(1, os.path.join(ROOT, 'tools', 'task15'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

STORE20 = os.path.join(V20, 'store')


def build():
    import time
    refuse_if_exists(STORE20)
    os.makedirs(STORE20)
    from attack.local_rebuild import extract_state
    from review.models import global_data
    from rse.rows import base
    t0 = time.time()
    G, _ = global_data('D1')
    c = base()
    ok = (c['y'] == 0) & (c['step'] <= 34)
    s19 = set(pd.read_csv(os.path.join(V19, 'p3_sample.csv')).tree_index)
    ok |= np.isin(c['tree_index'], list(s19))
    off, tree = [0], []
    with open(os.path.join(STORE20, 'states.bin'), 'wb') as f:
        for a, t, i in zip(c['address'][ok], c['step'][ok], c['tree_index'][ok]):
            f.write(pickle.dumps(extract_state(G, str(a), int(t)), protocol=5))
            off.append(f.tell())
            tree.append(int(i))
    np.savez(os.path.join(STORE20, 'states.npz'), tree_index=np.array(tree), offset=np.array(off, dtype=np.int64),
             step=c['step'][ok], address=c['address'][ok])
    print(f'{len(tree)} licit states ({int((c["step"][ok] <= 34).sum())} of steps 1-34, {len(s19)} task-19 sample rows); '
          f'{off[-1] / 1e6:.0f} MB; {time.time() - t0:.0f} s')


def load():
    import store
    G = store.load()
    z = np.load(os.path.join(STORE20, 'states.npz'))
    G.state_pos = {int(i): (int(a), int(b)) for i, a, b in zip(z['tree_index'], z['offset'][:-1], z['offset'][1:])}
    return G


def state(tree_index, G):
    a, b = G.state_pos[int(tree_index)]
    with open(os.path.join(STORE20, 'states.bin'), 'rb') as f:
        f.seek(a)
        return pickle.loads(f.read(b - a))


if __name__ == '__main__':
    build()

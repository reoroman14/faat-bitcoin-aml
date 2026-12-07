# -*- coding: utf-8 -*-
# Task 6, step 1: local rebuild of address rows, generalised to a vector-returning donor (VecDonor, src\attack2\
# donors2.py) so the label-blind rules D1 (nearest) and D2 (mean of 5) can be used as well as the task-5 rule D0.
#
# This is a copy of src\attack\local_rebuild.rebuild_rows / tx_vector_source (imported and unchanged in task 5), with
# ONE change: the 182-feature vector of a new or changed transaction comes from G.vecdonor.vector(ids) (ids chosen by
# the donor rule) instead of a single donor txId indexed into G.tx_X. Everything else - the 55 wallet features through
# the task-4 builder, SGNN's summation order for the 182 means, the csv round trip - is identical. The change is
# recorded in reports\task_06_changes.md.
import numpy as np
import pandas as pd

from attack.local_rebuild import csv_round_trip, NEW_ORDER_BASE, STATE_TX_OFFSET  # noqa: F401
from attack.state import frame_for, FRAME_COLUMNS
from features.address_features import build_address_features


def tx_vector(G, state, tx):
    # returns (182-vector, source ids tuple, donor used?, exact donor shape?) for a transaction of the state
    if tx.kind == 'orig' and (not tx.changed or getattr(G, 'keep_changed_features', False)):
        return G.tx_X[G.tx_pos[tx.txId]], (int(tx.txId),), False, True
    nin, nout = tx.shape
    ids, exact = G.vecdonor.donor_ids(tx.step, nin, nout, tx.in_sat)
    return G.vecdonor.vector(ids), ids, True, exact


def rebuild_rows(G, items, round_trip=True):
    # items: list of (state, [addresses]); returns an array (sum of len(addresses), 237) in the same order
    recs, targets = [], []
    vecs, vec_keys = [], []
    k_row = 0
    for k, (state, addrs) in enumerate(items):
        sfx, off = f'#{k}', k * STATE_TX_OFFSET
        recs.extend((r[0] + sfx, r[1] + off) + r[2:] for r in frame_for(state, addrs))
        t = state.t
        step_txs = [tx for tx in state.txs.values() if tx.step == t]
        for addr in addrs:
            targets.append(f'{addr}#{k}')
            own = [tx for tx in step_txs if addr in tx.ins or addr in tx.outs]
            if addr == state.a:
                key = [state.pair_order.get(tx.txId, NEW_ORDER_BASE + tx.txId) if tx.kind == 'orig' and tx.txId in state.pair_order
                       else NEW_ORDER_BASE + tx.txId for tx in own]
            else:
                key = [NEW_ORDER_BASE + tx.txId for tx in own]
            for o, tx in sorted(zip(key, own), key=lambda z: z[0]):
                vec, _, _, _ = tx_vector(G, state, tx)
                vecs.append(vec)
                vec_keys.append(k_row)
            k_row += 1
    edges = pd.DataFrame(recs, columns=FRAME_COLUMNS)
    t_all = {s.t for s, _ in items}
    if len(t_all) == 1:
        W = build_address_features(edges, cutoff=t_all.pop(), addresses=targets).values
    else:
        W = np.vstack([build_address_features(edges[edges['address'].str.endswith(f'#{k}')], cutoff=s.t,
                                              addresses=[x for x in targets if x.endswith(f'#{k}')]).values
                       for k, (s, _) in enumerate(items)])
    fr = pd.DataFrame(np.asarray(vecs, dtype=np.float64))
    fr.insert(0, 'k', np.asarray(vec_keys, dtype=np.int64))
    M = fr.groupby('k', sort=True).mean().reindex(np.arange(k_row)).values
    if round_trip:
        M = csv_round_trip(M)
    return np.hstack([W, M])

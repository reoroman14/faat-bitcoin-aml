# -*- coding: utf-8 -*-
# Fast local recomputation of address rows (55 causal wallet features + 182 transaction-mean columns = the 237 model
# features) after an attack changed the transactions of one address in one step.
#
# extract_state(G, a, t): the small edge table needed for (a, t) = every edge of every transaction of T(a) with time
#   step <= t (src\attack\state.AttackState); the attacker's new transactions are added to it by the operations.
# rebuild_rows(G, items): for a list of (state, [addresses]) returns the 237-column rows of these addresses at the
#   state's step t, computed from the state's edges only:
#   - the 55 wallet features with features.address_features.build_address_features(edges, cutoff=t, addresses=...)
#     (the task-4 builder, imported, not copied). All states of the batch are put into one edge table with addresses
#     and txIds made distinct per state, so the builder runs once per batch. The edge table is pruned first
#     (state.frame_for): edges of transactions without a target address, and (input, output) pairs between two
#     non-target addresses, cannot change any feature of a target and are left out.
#   - the 182 columns: as in SGNN (tools\task05\build_tx_mean_order.py), the mean over the address's distinct step-t
#     transactions of the 182 Elliptic++ transaction features, summed in SGNN's row order (original pairs in SGNN
#     order, new pairs after them by txId), with pandas' groupby mean and SGNN's csv round trip. An original
#     transaction that is unchanged keeps its own feature vector; a new or changed transaction (Tx.changed) uses the
#     vector of its donor (src\attack\market.DonorIndex).
import io
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from features.address_features import build_address_features, FEATURE_NAMES  # noqa: E402
from attack.state import state_from_edges, frame_for, FRAME_COLUMNS  # noqa: E402

N_WALLET = 55
N_TXMEAN = 182
STATE_TX_OFFSET = 100_000_000_000   # txId offset per state inside a batch (new txIds are < 2e10)
NEW_ORDER_BASE = 10 ** 15


def csv_round_trip(a):
    # the values of the 2-d float array `a` after pandas DataFrame.to_csv() and pandas.read_csv() with default
    # settings (as in SGNN's preprocessing). Each value is written in its shortest round-trip form and parsed by
    # pandas' default float parser; this one-column form gives the same values as the DataFrame form (checked in
    # tools\task05\test_local_rebuild.py).
    a = np.asarray(a, dtype=np.float64)
    if a.size == 0:
        return a.copy()
    txt = 'v\n' + '\n'.join(map(repr, a.ravel().tolist()))
    v = pd.read_csv(io.StringIO(txt), dtype={'v': np.float64})['v'].values
    return v.reshape(a.shape)


def csv_round_trip_dataframe(a):
    # reference implementation (slow): the literal DataFrame.to_csv / read_csv round trip
    b = io.StringIO()
    pd.DataFrame(np.asarray(a, dtype=np.float64)).to_csv(b, index=False)
    b.seek(0)
    return pd.read_csv(b).values


class GlobalData:
    # everything the local rebuild and the attack need from the full data, loaded once per process
    def __init__(self, edges=None, tx_features=None, pair_order=None, fee_table=None, donor_index=None):
        from attack.data import load_edges, load_tx_features, load_pair_order
        self.edges = load_edges() if edges is None else edges
        self.addr_rows = self.edges.groupby('address', sort=False).indices
        self.tx_rows = self.edges.groupby('txId', sort=False).indices
        tf = load_tx_features() if tx_features is None else tx_features
        self.tx_pos = pd.Series(np.arange(len(tf['txId'])), index=tf['txId'])
        self.tx_X = tf['X']
        self.tx_class = pd.Series(tf['tx_class'], index=tf['txId'])
        po = load_pair_order() if pair_order is None else pair_order
        self.pair_idx = po.groupby('address', sort=False).indices
        self.pair_tx = po['txId'].values
        self.pair_order = po['order'].values
        st = self.edges.groupby('time_step')['block_number'].agg(['min', 'max'])
        self.block_range = {int(s): (int(r['min']), int(r['max'])) for s, r in st.iterrows()}
        self.fees = fee_table
        self.donors = donor_index

    def a_pair_order(self, a):
        i = self.pair_idx.get(a)
        if i is None:
            return {}
        return dict(zip(self.pair_tx[i].tolist(), self.pair_order[i].tolist()))


def extract_state(G, a, t):
    # AttackState with every edge of every transaction of T(a) with time step <= t
    rows_a = G.addr_rows[a]
    e = G.edges
    txids = pd.unique(e['txId'].values[rows_a][e['time_step'].values[rows_a] <= t])
    if len(txids) == 0:
        raise ValueError(f'{a} has no transaction up to step {t}')
    rows = np.concatenate([G.tx_rows[x] for x in txids])
    return state_from_edges(e, np.sort(rows), a, t, G.block_range[int(t)], G.a_pair_order(a))


def tx_vector_source(G, state, tx):
    # (txId whose 182 features are used, donor used?, exact donor shape?) for a transaction of the state
    # G.keep_changed_features (sensitivity variant, default False): changed original transactions keep their own
    # features; only new transactions take a donor's
    if tx.kind == 'orig' and (not tx.changed or getattr(G, 'keep_changed_features', False)):
        return tx.txId, False, True
    nin, nout = tx.shape
    d, exact = G.donors.donor(tx.step, nin, nout, tx.in_sat)
    return d, True, exact


def rebuild_rows(G, items, round_trip=True):
    # items: list of (state, [addresses]); returns an array (sum of len(addresses), 237) in the same order
    recs, targets = [], []
    vec_ids, vec_keys = [], []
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
                src, _, _ = tx_vector_source(G, state, tx)
                vec_ids.append(src)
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
    X = G.tx_X[G.tx_pos[np.asarray(vec_ids, dtype=np.int64)].values]
    fr = pd.DataFrame(X)
    fr.insert(0, 'k', np.asarray(vec_keys, dtype=np.int64))
    M = fr.groupby('k', sort=True).mean().reindex(np.arange(k_row)).values
    if round_trip:
        M = csv_round_trip(M)
    return np.hstack([W, M])

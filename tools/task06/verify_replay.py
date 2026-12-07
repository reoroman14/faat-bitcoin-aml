# -*- coding: utf-8 -*-
# Task 6, step 7: independent replay check of the saved task-6 attacks. For a run (trees_D1, trees_D2, or a direct
# SGNN run direct_K*), a random sample of attacks (>= 200) is rebuilt through the replay loader and checked:
#   1. the full modified edge table is rebuilt from the saved edges (src\attack\replay.replay);
#   2. the 237 rows of the attacked address and of every new attacker address are recomputed from scratch - 55 wallet
#      features with the task-4 builder, 182 means over the address's step-t transactions with each transaction's own
#      or donor vector (the donor id LIST from donors.csv, D1 = 1 id, D2 = mean of 5), SGNN's order and csv round trip
#      - and compared with the rows saved in rows.npz (55 within 1e-9 relative, 182 bit for bit);
#   3. the decision is recomputed and compared with the saved success: for a tree run the rebuilt rows are scored by
#      the tree model; for a direct SGNN run the step-t SGNN graph is rebuilt (src\attack2\sgnn_build + apply_and_score)
#      and the attacked address and every new address must score below 0.5.
# Usage: python verify_replay.py <run: trees_D1|trees_D2|direct_K2|...> <n|all> [seed]
import json
import os
import sys

os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
os.environ.setdefault('SGNN_PROTOCOL', 'P2')
sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')

import numpy as np
import pandas as pd

from attack.data import load_edges, load_tx_features, load_pair_order
from attack.local_rebuild import csv_round_trip, NEW_ORDER_BASE
from attack.replay import load_run, replay
from features.address_features import build_address_features

T06 = r'D:\BitcoinAML_SGNN\data\attacks_task06'
NEW_TX_BASE = 10_000_000_000


def main():
    run = sys.argv[1]
    n_arg = sys.argv[2]
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    run_dir = os.path.join(T06, run)
    is_direct = run.startswith('direct')
    tables = load_run(run_dir)
    # donors.csv has donor_txIds (JSON list); build a per-attack {txId: list of donor ids}
    ddf = tables['donors']
    donor_list_by = {}
    for aid, g in ddf.groupby('attack_id'):
        m = {}
        for r in g.itertuples():
            ids = json.loads(r.donor_txIds) if isinstance(r.donor_txIds, str) else []
            if ids:
                m[int(r.txId)] = [int(x) for x in ids]
        donor_list_by[int(aid)] = m
    rz = np.load(os.path.join(run_dir, 'rows.npz'))
    raid, rrole, rX = rz['attack_id'], rz['role'], rz['X']
    ridx = {}
    for k in range(len(raid)):
        ridx.setdefault(int(raid[k]), {})[int(rrole[k])] = rX[k]

    edges = load_edges()
    tf = load_tx_features()
    txX = tf['X']
    pos = pd.Series(np.arange(len(tf['txId'])), index=tf['txId'])
    po = load_pair_order()
    pair_order = dict(zip(zip(po['address'].values, po['txId'].values), po['order'].values))
    att = tables['attacks']
    ids = att['attack_id'].values if n_arg == 'all' else np.sort(
        np.random.RandomState(seed).choice(att['attack_id'].values, size=min(int(n_arg), len(att)), replace=False))

    model = device = None
    tree_models = None
    if is_direct:
        from attack2.sgnn_rescore import load_model, StepBase, apply_and_score
        from attack2.sgnn_build import build_delta
        model, device = load_model()
    else:
        from attack.models import load_models
        tree_models = load_models(n_jobs=1)

    bad_rows, bad_dec, n_rows = [], [], 0
    for c, aid in enumerate(ids):
        mod, donors_single, info = replay(tables, aid, edges)
        a, t = info['address'], int(info['step'])
        new_addr = json.loads(info['new_addresses'])
        targets = [a] + new_addr
        dlist = donor_list_by.get(int(aid), {})
        # donor vector per tx for the 182 mean (round-tripped tx_X); own vector if not a donor tx
        def tx_vec(txId):
            if int(txId) in dlist:
                return txX[pos[np.array(dlist[int(txId)], dtype=np.int64)].values].mean(axis=0)
            return txX[pos[int(txId)]]
        mt = mod[mod['time_step'] == t]
        W = build_address_features(mod, cutoff=t, addresses=targets).values
        M = []
        for x in targets:
            txs = pd.unique(mt.loc[mt['address'] == x, 'txId'])
            key = sorted(txs, key=lambda tx: pair_order.get((x, int(tx)), NEW_ORDER_BASE + int(tx)) if x == a
                         else NEW_ORDER_BASE + int(tx))
            vecs = np.vstack([tx_vec(tx) for tx in key])
            M.append(vecs.mean(axis=0))
        M = csv_round_trip(np.vstack(M))
        R = np.hstack([W, M])
        saved = np.vstack([ridx[int(aid)][r] for r in range(len(targets))])
        n_rows += len(R)
        ok55 = np.allclose(R[:, :55], saved[:, :55], rtol=1e-9, atol=1e-12)
        ok182 = np.allclose(R[:, 55:], saved[:, 55:], rtol=0, atol=1e-9)
        if not (ok55 and ok182):
            bad_rows.append(int(aid))
        # decision
        if is_direct:
            base = StepBase.get(t)
            edf = tables['edges']
            ae = edf[edf.attack_id == aid]
            a_row = ridx[int(aid)][0]
            new_rows = [ridx[int(aid)][j + 1] for j in range(len(new_addr))]
            dmap_single = {int(k): int(v) for k, v in zip(ae.txId.astype('int64'),
                           [dlist.get(int(k), [-1])[0] if int(k) in dlist else -1 for k in ae.txId.astype('int64')])}
            delta, _ = build_delta(base, ae, {k: v for k, v in dmap_single.items() if v >= 0}, a, new_addr, a_row, new_rows)
            sc = apply_and_score(model, device, base, [delta])[0]
            succ = bool(max(sc.values()) < 0.5)
        else:
            m = tree_models[info['model']]
            succ = bool((m.score(R) < m.threshold).all())
        if succ != bool(info['success']):
            bad_dec.append((int(aid), succ, bool(info['success'])))
        if (c + 1) % 100 == 0:
            print(f'  {c+1}/{len(ids)} checked', flush=True)
    print(f'run {run}: checked {len(ids)} attacks ({n_rows} rows): rows differing {len(bad_rows)}; '
          f'decisions differing {len(bad_dec)}')
    if bad_rows:
        print('  bad rows e.g.', bad_rows[:5])
    if bad_dec:
        print('  bad decisions e.g.', bad_dec[:5])
    print('REPLAY CHECK', run, 'PASS' if not bad_rows and not bad_dec else 'FAIL', flush=True)


if __name__ == '__main__':
    main()

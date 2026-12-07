# -*- coding: utf-8 -*-
# Task 5, step 8 (check): independent re-check of saved attacks through the replay loader.
# Usage: python verify_replay.py <run name> <n attacks or 'all'> [seed]
# For every checked attack:
#   1. src\attack\replay.replay() rebuilds the full modified edge table (1.3 M edges) from the saved csv files;
#   2. the rows of the attacked address and of every new address at step t are recomputed from that full table with
#      features.address_features.build_address_features(full table, cutoff=t, addresses=...) and the 182 means
#      (donor map of the replay) and compared with the rows saved by the attack (rows.npz): 55 features within 1e-9
#      relative, 182 columns bit for bit;
#   3. the model scores of the recomputed rows give the same success decision as saved;
#   4. the feasibility checker (src\attack\feasibility.check, budget of the attack) is run on the modified local
#      edges rebuilt from the saved edges (not the search's in-memory state) and must report no violation.
# Output: printed summary (log logs\task05_*_verify_replay.log).
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from attack.data import load_edges, load_tx_features, load_pair_order  # noqa: E402
from attack.feasibility import check  # noqa: E402
from attack.local_rebuild import GlobalData, extract_state, csv_round_trip, NEW_ORDER_BASE  # noqa: E402
from attack.models import load_models  # noqa: E402
from attack.replay import load_run, replay  # noqa: E402
from attack.state import Tx, NEW_TX_BASE  # noqa: E402
from features.address_features import build_address_features  # noqa: E402

run = sys.argv[1]
n_arg = sys.argv[2]
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
RUN_DIR = os.path.join(r'D:\BitcoinAML_SGNN\data\attacks', run)
t0 = time.time()
tables = load_run(RUN_DIR)
rows = np.load(os.path.join(RUN_DIR, 'rows.npz'))
edges = load_edges()
G = GlobalData(edges=edges)
tf = load_tx_features()
pos = pd.Series(np.arange(len(tf['txId'])), index=tf['txId'])
po = load_pair_order()
pair_order = dict(zip(zip(po['address'].values, po['txId'].values), po['order'].values))
models = load_models()
att = tables['attacks']
ids = att['attack_id'].values if n_arg == 'all' else np.sort(
    np.random.RandomState(seed).choice(att['attack_id'].values, size=min(int(n_arg), len(att)), replace=False))
print(f'run {run}: checking {len(ids):,} of {len(att):,} attacks (seed {seed}) ({time.time() - t0:.0f} s)', flush=True)
bad_rows, bad_score, bad_feas, n_rows = [], [], [], 0
for k, aid in enumerate(ids):
    mod, donors, info = replay(tables, aid, edges)
    a, t = info['address'], int(info['step'])
    targets = [a] + json.loads(info['new_addresses'])
    W = build_address_features(mod, cutoff=t, addresses=targets).values
    mt = mod[mod['time_step'] == t]
    M = []
    for x in targets:
        txs = pd.unique(mt.loc[mt['address'] == x, 'txId'])
        key = sorted(txs, key=lambda tx: pair_order.get((x, tx), NEW_ORDER_BASE + tx))
        src = [donors.get(int(tx), int(tx)) for tx in key]
        fr = pd.DataFrame(tf['X'][pos[np.array(src, dtype=np.int64)].values])
        fr.insert(0, 'k', 0)
        M.append(fr.groupby('k').mean().values[0])
    M = csv_round_trip(np.vstack(M))
    R = np.hstack([W, M])
    saved = rows['X'][(rows['attack_id'] == aid) & (rows['role'] >= 0)]
    n_rows += len(R)
    ok55 = np.all(np.isclose(R[:, :55], saved[:, :55], rtol=1e-9, atol=1e-12))
    ok182 = np.array_equal(R[:, 55:], saved[:, 55:])
    if not (ok55 and ok182):
        bad_rows.append(aid)
    m = models[info['model']]
    succ = bool((m.score(R) < m.threshold).all())
    if succ != bool(info['success']):
        bad_score.append(aid)
    # feasibility from the saved edges
    s0 = extract_state(G, a, t)
    s = s0.copy()
    ae = tables['edges'][tables['edges']['attack_id'] == aid]
    for txId, g in ae.groupby('txId'):
        ins = {r.address: int(r.value_sat) for r in g.itertuples() if r.direction == 'in'}
        outs = {r.address: int(r.value_sat) for r in g.itertuples() if r.direction == 'out'}
        kind = 'new' if txId >= NEW_TX_BASE else 'orig'
        s.txs[int(txId)] = Tx(txId, g['block_number'].iloc[0], g['time_step'].iloc[0], ins, outs,
                              int(g['tx_out_other_sat'].iloc[0]), kind=kind, changed=(g['status'].iloc[0] == 'changed'))
    s.new_addresses = json.loads(info['new_addresses'])
    s.new_txs = sorted(x for x in s.txs if x >= NEW_TX_BASE)
    s.n_new_tx = len(s.new_txs)
    s.extra_fee = sum(tx.fee for tx in s.txs.values() if tx.step == t) - sum(tx.fee for tx in s0.txs.values() if tx.step == t)
    reserve = int(info['reserve_sat']) if 'reserve_sat' in info.index else None
    viol = check(s0, s, int(info['K']), int(info['B_sat']), reserve=reserve)
    if viol:
        bad_feas.append((aid, viol[:3]))
    if (k + 1) % 100 == 0:
        print(f'  {k + 1:,} checked ({time.time() - t0:.0f} s)', flush=True)
print(f'attacks checked {len(ids):,}, rows {n_rows:,}: rows differing from the saved ones {len(bad_rows)}; success '
      f'decision differing {len(bad_score)}; feasibility violations {len(bad_feas)} ({time.time() - t0:.0f} s)')
for x in (bad_rows[:5], bad_score[:5], bad_feas[:5]):
    if x:
        print('  examples:', x)

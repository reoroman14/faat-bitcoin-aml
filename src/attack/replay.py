# -*- coding: utf-8 -*-
# Replay of saved attacks (data\attacks\<run>\attacks.csv, edges.csv, donors.csv written by tools\task05\run_attacks.py).
#
#   tables = load_run(run_dir)                       # the three tables of one run
#   edges_mod, donors, info = replay(tables, attack_id, original_edges)
#
# replay() rebuilds the full modified edge table of one attack: every edge of the original Elliptic++ edge table
# (src\features\raw_edges.load_elliptic_edges() format, or data\attacks\cache\edges.pkl) except those of the
# transactions the attack created or changed, plus the final edges of these transactions; the per-transaction fields
# (tx_in_btc, tx_out_btc, tx_fee_btc, tx_n_in, tx_n_out) are recomputed with features.raw_edges.refresh_tx_fields().
# New transactions have txIds >= 10,000,000,000 and new addresses are named atk_<step>_<address>_n<k>.
# donors maps every new or changed transaction to the txId whose 182 Elliptic++ transaction features it takes
# (relabelled transactions, whose only change is an output address, keep their own features and are not in the map).
# info is the attack's row of attacks.csv (address, step, model, budget, success, operations, ...).
# The result can be given to features.address_features.build_address_features(edges_mod, cutoff=step) and to any
# graph builder (SGNN) that reads this edge format.
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from features.raw_edges import refresh_tx_fields, EDGE_COLUMNS  # noqa: E402

SAT = 100_000_000


def load_run(run_dir):
    return {'attacks': pd.read_csv(os.path.join(run_dir, 'attacks.csv')),
            'edges': pd.read_csv(os.path.join(run_dir, 'edges.csv')),
            'donors': pd.read_csv(os.path.join(run_dir, 'donors.csv'))}


def replay(tables, attack_id, original_edges):
    info = tables['attacks'].set_index('attack_id').loc[attack_id]
    ae = tables['edges']
    ae = ae[ae['attack_id'] == attack_id]
    touched = set(ae['txId'].tolist())
    keep = original_edges[~original_edges['txId'].isin(touched)]
    add = pd.DataFrame({'address': ae['address'].values, 'txId': ae['txId'].values.astype(np.int64),
                        'direction': ae['direction'].values, 'value_btc': ae['value_sat'].values / SAT,
                        'block_number': ae['block_number'].values.astype(np.int64),
                        'time_step': ae['time_step'].values.astype(np.int64),
                        'tx_out_other_btc': ae['tx_out_other_sat'].values / SAT})
    if 'value_sat' in keep.columns:
        add['value_sat'] = ae['value_sat'].values.astype(np.int64)
    mod = pd.concat([keep, add], ignore_index=True)
    # refresh the per-transaction fields of the touched transactions only (the others are unchanged)
    is_t = mod['txId'].isin(touched).values
    part = refresh_tx_fields(mod[is_t])
    mod = pd.concat([mod[~is_t], part], ignore_index=True)
    cols = EDGE_COLUMNS + ['tx_out_other_btc'] + (['value_sat'] if 'value_sat' in mod.columns else [])
    d = tables['donors']
    d = d[(d['attack_id'] == attack_id) & (d['donor_txId'] >= 0)]
    donors = dict(zip(d['txId'].astype(np.int64), d['donor_txId'].astype(np.int64)))
    return mod[cols], donors, info

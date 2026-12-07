# -*- coding: utf-8 -*-
# Task 4, step 7: usage example of the address feature builder for later tasks (evasion attacks).
# An address's transactions are modified (one new transaction that splits a payment to a fresh address is added, and
# the value of one existing output is lowered), the per-transaction fields are refreshed, and the address's causal
# features at its time step are recomputed. Output: logs\task04_step7_usage_example.log
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from features.address_features import FEATURE_NAMES, build_address_features
from features.raw_edges import load_elliptic_edges, refresh_tx_fields

pd.set_option('display.width', 200)
edges = load_elliptic_edges()

# an address that receives in step 40 and sends in a later step
a = '1144TwpoN2ZveaP72uTj5DEZHo9TmN6Xtg'
t = 40
before = build_address_features(edges, cutoff=t, addresses=[a])

# 1) the address splits its spend: a new transaction in step t where it sends 0.0003 BTC to a fresh address
#    (fee 0.00001 BTC, so the input is 0.00031 BTC); txId must be new, block/time step of the new tx are chosen
new_tx = edges['txId'].max() + 1
blk = int(edges.loc[edges['time_step'] == t, 'block_number'].max())
add = pd.DataFrame({'address': [a, 'FRESH_ADDRESS_1'], 'txId': [new_tx, new_tx], 'direction': ['in', 'out'],
                    'value_btc': [0.00031, 0.0003], 'block_number': [blk, blk], 'time_step': [t, t],
                    'tx_out_other_btc': [0.0, 0.0]})
# 2) lower the BTC the address receives in one of its existing transactions (the change goes to an output outside
#    Elliptic++, so the transaction stays balanced and its fee is unchanged)
mod = pd.concat([edges, add], ignore_index=True)
i = mod.index[(mod['address'] == a) & (mod['direction'] == 'out')][0]
delta = 0.0005
mod.loc[i, 'value_btc'] -= delta
mod.loc[mod['txId'] == mod.at[i, 'txId'], 'tx_out_other_btc'] += delta
# 3) recompute the per-transaction totals, fee and input/output counts from the modified edges
mod = refresh_tx_fields(mod)
after = build_address_features(mod, cutoff=t, addresses=[a])

cmp = pd.DataFrame({'before': before.loc[a], 'after': after.loc[a]})
print(f'address {a}, causal features at time step {t}; edges of the address after the change:')
print(mod[mod['address'] == a].to_string())
print(cmp[cmp['before'] != cmp['after']].to_string())
# the counterpart of the new transaction is updated too, and unrelated addresses keep their features
other = edges.loc[(edges['time_step'] == t) & (edges['address'] != a), 'address'].iloc[:200].tolist()
# (compared with a 1e-9 relative tolerance: refresh_tx_fields() re-sums the transaction totals, which changes them by
# float round-off only, at most about 1e-12 BTC)
x = build_address_features(mod, cutoff=t, addresses=other).values
y = build_address_features(edges, cutoff=t, addresses=other).values
print('features of 200 unrelated step-40 addresses unchanged:', bool(np.all(np.abs(x - y) <= 1e-9 * np.abs(y) + 1e-12)))
print(build_address_features(mod, cutoff=t, addresses=['FRESH_ADDRESS_1']).T.loc[['total_txs', 'num_txs_as receiver', 'btc_received_total', 'transacted_w_address_total']])

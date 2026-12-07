# -*- coding: utf-8 -*-
# Task 5, exploration: what the illicit P2 test rows (steps 35-49) do in their own step, to design the operations.
# Per row (address a, step t): number of step-t txs, sent/received txs (netted as in the builder), txs where a is input
# and output (change to itself), BTC received and sent in step t, whether a spends in a later step, and the running
# balance of a over all its edges up to the end of step t (sorted by block, receipts of a block before its spends).
# Also: transaction shapes (distinct input / output addresses) and outputs outside Elliptic++ (tx_out_other).
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from attack.data import load_edges, load_tree_data, p2_selectors, DUST_SAT

t0 = time.time()
e = load_edges()
d = load_tree_data()
sel = p2_selectors(d)
test = sel['test'] & (d['y'] == 1)
rows = pd.DataFrame({'address': d['address'][test], 't': d['step'][test].astype(int)})
print(f'illicit P2 test rows {len(rows):,}, distinct addresses {rows.address.nunique():,}')

tx = e.groupby('txId').agg(n_in=('tx_n_in', 'first'), n_out=('tx_n_out', 'first'), other=('tx_out_other_btc', 'first'),
                           fee=('tx_fee_btc', 'first'), tin=('tx_in_btc', 'first'), step=('time_step', 'first'))
print(f'txs {len(tx):,}; with outputs outside Elliptic++ (tx_out_other > 1e-12): {(tx.other.abs() > 1e-12).sum():,}; '
      f'negative fee: {(tx.fee < -1e-12).sum():,}; zero fee: {(tx.fee.abs() <= 1e-12).sum():,}')
print('shape (n_in, n_out) share of txs, top 12:')
print((tx.groupby(['n_in', 'n_out']).size().sort_values(ascending=False) / len(tx)).head(12).round(4).to_string())
print(f'max n_in {tx.n_in.max()}, max n_out {tx.n_out.max()}')
ins = e[e.direction == 'in'].groupby('txId')['value_sat'].sum()
print(f'tx_in from BigQuery vs sum of input edges: txs differing by > 0.5 sat: '
      f'{(np.abs(np.round(tx.tin * 1e8) - ins.reindex(tx.index).fillna(0)) > 0.5).sum():,}')
sub = e[e.address.isin(set(rows.address))]
out_small = e[(e.direction == 'out') & (e.value_sat < DUST_SAT)]
print(f'output edges below dust (546 sat) in the data: {len(out_small):,} of {(e.direction == "out").sum():,}')

gmap = {a: g.sort_values(['block_number', 'direction'], ascending=[True, False], kind='mergesort')  # receipts first
        for a, g in sub.groupby('address')}
out = []
for a, t in rows.itertuples(index=False):
    g = gmap[a]
    gt = g[g.time_step == t]
    per_tx = gt.assign(vin=np.where(gt.direction == 'in', gt.value_sat, 0), vout=np.where(gt.direction == 'out', gt.value_sat, 0)) \
        .groupby('txId').agg(vin=('vin', 'sum'), vout=('vout', 'sum'))
    net = per_tx.vout - per_tx.vin
    upto = g[g.time_step <= t]
    flow = np.where(upto.direction == 'out', upto.value_sat, -upto.value_sat)
    run = np.cumsum(flow)
    opening = max(0, -run.min())
    out.append({'address': a, 't': t, 'txs': len(per_tx), 'sent': int((net <= 0).sum()), 'recv': int((net > 0).sum()),
                'self_change': int(((per_tx.vin > 0) & (per_tx.vout > 0)).sum()),
                'recv_btc': per_tx.vout.sum() / 1e8, 'sent_btc': per_tx.vin.sum() / 1e8,
                'later_spend': bool(((g.time_step > t) & (g.direction == 'in')).any()),
                'opening_btc': opening / 1e8, 'end_balance_btc': (opening + run[-1]) / 1e8,
                'steps_before': int(upto.loc[upto.time_step < t, 'time_step'].nunique())})
o = pd.DataFrame(out)
print(o.describe(percentiles=[.1, .25, .5, .75, .9]).T.round(4).to_string())
print(f'rows with only receipts in step t: {(o.sent == 0).mean():.4f}; only sends: {(o.recv == 0).mean():.4f}; '
      f'with a self-change tx: {(o.self_change > 0).mean():.4f}; active before step t: {(o.steps_before > 0).mean():.4f}')
for thr in [0.0005, 0.002, 0.01]:
    print(f'rows with end-of-step balance >= {thr} BTC: {(o.end_balance_btc >= thr).mean():.4f}; '
          f'with opening balance > 0: {(o.opening_btc > 0).mean():.4f}')
print(f'done {time.time() - t0:.0f} s')

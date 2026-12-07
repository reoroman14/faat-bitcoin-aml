# -*- coding: utf-8 -*-
# Task 4, step 3 (investigation): print raw edges and wallet features of a few addresses where a candidate formula
# disagrees with wallets_features.csv. Usage: python inspect_mismatch.py <case>
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from features.raw_edges import load_elliptic_edges, DEFAULT_DATA_DIR

pd.set_option('display.width', 250)
pd.set_option('display.max_columns', 30)
case = sys.argv[1]
e = load_elliptic_edges()
wf = pd.read_csv(os.path.join(DEFAULT_DATA_DIR, 'wallets_features.csv')).drop_duplicates('address').set_index('address')
ein = e[e.direction == 'in']
eout = e[e.direction == 'out']


def show(addrs, cols):
    for a in addrs:
        print('\n#####', a)
        print(e[e.address == a].sort_values('block_number').to_string())
        print(wf.loc[a, cols].to_string())


if case == 'sender':
    s = ein.groupby('address').txId.nunique().reindex(wf.index).fillna(0)
    r = eout.groupby('address').txId.nunique().reindex(wf.index).fillna(0)
    bad = wf.index[s.values != wf.num_txs_as_sender.values]
    print('mismatch', len(bad))
    d = pd.DataFrame({'s': s[bad], 'r': r[bad], 'w_s': wf.loc[bad, 'num_txs_as_sender'], 'w_r': wf.loc[bad, 'num_txs_as receiver']})
    print(d.head(20).to_string())
    print('w_s == r and w_r == s (swapped):', ((d.w_s == d.r) & (d.w_r == d.s)).mean())
    print(pd.crosstab(d.s.clip(upper=3), d.w_s.clip(upper=3)))
    show(bad[:3], ['num_txs_as_sender', 'num_txs_as receiver', 'total_txs', 'first_sent_block', 'first_received_block',
                   'btc_sent_total', 'btc_received_total'])
elif case == 'sentmin':
    s = ein.groupby('address').value_btc.min().reindex(wf.index).fillna(0)
    ok = np.isclose(s.values, wf.btc_sent_min.values, rtol=1e-6, atol=1e-9)
    bad = wf.index[~ok]
    print('mismatch', len(bad))
    show(bad[:4], [c for c in wf.columns if c.startswith('btc_')] + ['num_txs_as_sender', 'num_txs_as receiver'])
elif case == 'share':
    show(wf.index[:3], [c for c in wf.columns if c.startswith('fees')] + ['btc_transacted_total'])
elif case == 'selfvalue':
    sv = e.groupby(['address', 'txId']).direction.nunique()
    selfa = sv[sv > 1].index.get_level_values(0).unique()
    print('addresses with a self-transfer', len(selfa))
    show(selfa[:3], [c for c in wf.columns if c.startswith('btc_')] + ['num_txs_as_sender', 'num_txs_as receiver', 'total_txs'])
elif case == 'counter':
    aa = pd.read_csv(os.path.join(DEFAULT_DATA_DIR, 'AddrAddr_edgelist_new.csv'))
    both = pd.concat([aa.rename(columns={'input_address': 'a', 'output_address': 'b'}),
                      aa.rename(columns={'output_address': 'a', 'input_address': 'b'})], ignore_index=True)
    d = both[both.a != both.b]
    cnt = d.groupby(['a', 'b']).size()
    tot = cnt.groupby(level=0).size().reindex(wf.index).fillna(0)
    bad = wf.index[tot.values != wf.transacted_w_address_total.values]
    print('mismatch', len(bad))
    x = pd.DataFrame({'mine': tot[bad], 'w': wf.loc[bad, 'transacted_w_address_total']})
    print(x.head(20).to_string())
    print('w - mine distribution:', (x.w - x.mine).describe().to_string())
    for a in bad[:3]:
        print('\n#####', a)
        print(e[e.address == a].to_string())
        print(aa[(aa.input_address == a) | (aa.output_address == a)].to_string())
        print(wf.loc[a, ['transacted_w_address_total', 'transacted_w_address_mean', 'num_addr_transacted_multiple', 'total_txs']].to_string())

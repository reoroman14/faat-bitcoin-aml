# -*- coding: utf-8 -*-
# Task 4, step 3 (investigation): compute several candidate definitions of the Elliptic++ wallet features from the
# raw edges and print the share of addresses within 1e-6 relative tolerance of wallets_features.csv for each.
# This is the exploration that fixed the formulas used in src\features\address_features.py.
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from features.raw_edges import load_elliptic_edges, DEFAULT_DATA_DIR

t0 = time.time()
e = load_elliptic_edges()
print(f'edges {len(e):,} ({time.time() - t0:.0f} s)', flush=True)
wf = pd.read_csv(os.path.join(DEFAULT_DATA_DIR, 'wallets_features.csv')).drop_duplicates('address').set_index('address')
print(f'wallets {len(wf):,} ({time.time() - t0:.0f} s)', flush=True)


def close(a, b, rtol=1e-6, atol=1e-9):
    # elementwise tolerance check used throughout task 4
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return np.isclose(a, b, rtol=rtol, atol=atol) | (np.isnan(a) & np.isnan(b))


def check(name, series, col):
    s = series.reindex(wf.index)
    ok = close(s.values, wf[col].values)
    print(f'{col:32s} {name:45s} within tol {ok.mean():.4f}  exact {(s.values == wf[col].values).mean():.4f}', flush=True)
    return ok


# per (address, tx) records: a self-transfer (address is input and output of the same tx) gives two rows
ein = e[e.direction == 'in']
eout = e[e.direction == 'out']
g = e.groupby('address')
check('distinct tx as input', ein.groupby('address').txId.nunique(), 'num_txs_as_sender')
check('distinct tx as output', eout.groupby('address').txId.nunique(), 'num_txs_as receiver')
check('distinct tx', g.txId.nunique(), 'total_txs')
check('n_in + n_out edges', g.txId.size(), 'total_txs')
check('min block', g.block_number.min(), 'first_block_appeared_in')
check('max block', g.block_number.max(), 'last_block_appeared_in')
check('max-min block', g.block_number.max() - g.block_number.min(), 'lifetime_in_blocks')
check('min block as input (0 if none)', ein.groupby('address').block_number.min(), 'first_sent_block')
check('min block as output', eout.groupby('address').block_number.min(), 'first_received_block')
check('distinct time steps', g.time_step.nunique(), 'num_timesteps_appeared_in')

# value statistics
for d, name in [(ein, 'sent'), (eout, 'received')]:
    gg = d.groupby('address').value_btc
    for stat in ['sum', 'min', 'max', 'mean', 'median']:
        col = f'btc_{name}_{"total" if stat == "sum" else stat}'
        check(f'{stat} of per-tx value', gg.agg(stat).reindex(wf.index).fillna(0), col)
gg = g.value_btc
for stat in ['sum', 'min', 'max', 'mean', 'median']:
    col = f'btc_transacted_{"total" if stat == "sum" else stat}'
    check(f'{stat} over all edges', gg.agg(stat), col)

# fees: fee of every distinct tx the address is part of
at = e.drop_duplicates(['address', 'txId'])
gf = at.groupby('address').tx_fee_btc
for stat in ['sum', 'min', 'max', 'mean', 'median']:
    check(f'{stat} of fee over distinct txs', gf.agg(stat), f'fees_{"total" if stat == "sum" else stat}')
gf2 = e.groupby('address').tx_fee_btc
check('sum of fee over edges', gf2.sum(), 'fees_total')
check('mean of fee over edges', gf2.mean(), 'fees_mean')
for denom in ['tx_in_btc', 'tx_out_btc']:
    share = at.tx_fee_btc / at[denom]
    check(f'sum fee/{denom} distinct txs', share.groupby(at.address).sum(), 'fees_as_share_total')
    check(f'mean fee/{denom} distinct txs', share.groupby(at.address).mean(), 'fees_as_share_mean')
share = e.tx_fee_btc / e.value_btc
check('sum fee/value edges', share.groupby(e.address).sum(), 'fees_as_share_total')

# block gaps between consecutive transactions
for nm, d, pref in [('all', at, 'blocks_btwn_txs'), ('in', ein, 'blocks_btwn_input_txs'), ('out', eout, 'blocks_btwn_output_txs')]:
    dd = d.sort_values(['address', 'block_number'])
    gap = dd.groupby('address').block_number.diff().dropna()
    gg = gap.groupby(dd.loc[gap.index, 'address'])
    for stat in ['sum', 'min', 'max', 'mean', 'median']:
        check(f'{nm}: {stat} of gaps (0 if none)', gg.agg(stat).reindex(wf.index).fillna(0), f'{pref}_{"total" if stat == "sum" else stat}')
    # variant: gaps between distinct blocks
    db = d.drop_duplicates(['address', 'block_number']).sort_values(['address', 'block_number'])
    gap2 = db.groupby('address').block_number.diff().dropna()
    gg2 = gap2.groupby(db.loc[gap2.index, 'address'])
    check(f'{nm}: mean of gaps distinct blocks', gg2.mean().reindex(wf.index).fillna(0), f'{pref}_mean')
    check(f'{nm}: min of gaps distinct blocks', gg2.min().reindex(wf.index).fillna(0), f'{pref}_min')

# counterparties: for an input address the outputs of its tx, for an output address the inputs of its tx
aa = pd.read_csv(os.path.join(DEFAULT_DATA_DIR, 'AddrAddr_edgelist_new.csv'))
print(f'AddrAddr_new {len(aa):,} rows', flush=True)
both = pd.concat([aa.rename(columns={'input_address': 'a', 'output_address': 'b'}),
                  aa.rename(columns={'output_address': 'a', 'input_address': 'b'})], ignore_index=True)
for nm, d in [('with self', both), ('no self', both[both.a != both.b])]:
    cnt = d.groupby(['a', 'b']).size()
    ga = cnt.groupby(level=0)
    check(f'{nm}: distinct counterparties', ga.size(), 'transacted_w_address_total')
    check(f'{nm}: mean count per counterparty', ga.mean(), 'transacted_w_address_mean')
    check(f'{nm}: max count', ga.max(), 'transacted_w_address_max')
    check(f'{nm}: counterparties >1', (cnt > 1).groupby(level=0).sum(), 'num_addr_transacted_multiple')
print(f'done {time.time() - t0:.0f} s')

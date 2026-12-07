# -*- coding: utf-8 -*-
# Task 4, step 3 (investigation, round 2): candidate formulas with self-transfers netted per (address, tx):
# net = received - sent of the address in the transaction; the tx counts as "sent" if net < 0 and "received" if
# net > 0. Prints the share of addresses within 1e-6 relative tolerance of wallets_features.csv.
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from features.raw_edges import load_elliptic_edges, DEFAULT_DATA_DIR

t0 = time.time()
e = load_elliptic_edges()
wf = pd.read_csv(os.path.join(DEFAULT_DATA_DIR, 'wallets_features.csv')).drop_duplicates('address').set_index('address')
print(f'loaded {time.time() - t0:.0f} s', flush=True)


def check(name, series, col, fill=None):
    s = series.reindex(wf.index)
    if fill is not None:
        s = s.fillna(fill)
    a, b = s.values.astype(float), wf[col].values.astype(float)
    ok = np.isclose(a, b, rtol=1e-6, atol=1e-9)
    print(f'{col:32s} {name:50s} within tol {ok.mean():.6f}  exact {(a == b).mean():.4f}', flush=True)
    return ok


e['v_in'] = np.where(e.direction == 'in', e.value_btc, 0.0)
e['v_out'] = np.where(e.direction == 'out', e.value_btc, 0.0)
at = e.groupby(['address', 'txId'], sort=False).agg(v_in=('v_in', 'sum'), v_out=('v_out', 'sum'),
                                                    n_dir=('direction', 'nunique'), block=('block_number', 'first'),
                                                    step=('time_step', 'first'), fee=('tx_fee_btc', 'first'),
                                                    tx_in=('tx_in_btc', 'first'), tx_out=('tx_out_btc', 'first')).reset_index()
at['net'] = at.v_out - at.v_in
print('self-transfer (address,tx) pairs', int((at.n_dir > 1).sum()), 'with net == 0:', int(((at.n_dir > 1) & (at.net == 0)).sum()),
      'net > 0:', int(((at.n_dir > 1) & (at.net > 0)).sum()), 'net < 0:', int(((at.n_dir > 1) & (at.net < 0)).sum()), flush=True)
for zero_as in ['received', 'sent', 'none']:
    sent = at.net < 0
    recv = at.net > 0
    if zero_as == 'received':
        recv = recv | (at.net == 0)
    elif zero_as == 'sent':
        sent = sent | (at.net == 0)
    print(f'--- net == 0 counted as {zero_as}')
    check('n sent', sent.groupby(at.address).sum(), 'num_txs_as_sender')
    check('n received', recv.groupby(at.address).sum(), 'num_txs_as receiver')
sent = at.net < 0
recv = at.net >= 0
check('first sent block', at[sent].groupby('address').block.min(), 'first_sent_block', 0)
check('first received block', at[recv].groupby('address').block.min(), 'first_received_block', 0)
at['absnet'] = at.net.abs()
for d, name in [(at[sent], 'sent'), (at[recv], 'received')]:
    gg = d.groupby('address').absnet
    for stat in ['sum', 'min', 'max', 'mean', 'median']:
        check(f'{stat} |net|', gg.agg(stat), f'btc_{name}_{"total" if stat == "sum" else stat}', 0)
gg = at.groupby('address').absnet
for stat in ['sum', 'min', 'max', 'mean', 'median']:
    check(f'{stat} |net| all txs', gg.agg(stat), f'btc_transacted_{"total" if stat == "sum" else stat}')
# fee share variants
for nm, num, den in [('fee*|net|/tx_in', at.fee * at.absnet, at.tx_in), ('fee*|net|/tx_out', at.fee * at.absnet, at.tx_out),
                     ('fee*(v_in+v_out)/tx_in', at.fee * (at.v_in + at.v_out), at.tx_in),
                     ('fee*|net|/(tx_in+tx_out)', at.fee * at.absnet, at.tx_in + at.tx_out),
                     ('fee*|net|/tx_in, received: /tx_out', at.fee * at.absnet, np.where(at.net >= 0, at.tx_out, at.tx_in))]:
    sh = (num / den).groupby(at.address)
    check(nm + ' sum', sh.sum(), 'fees_as_share_total')
    check(nm + ' max', sh.max(), 'fees_as_share_max')
    check(nm + ' median', sh.median(), 'fees_as_share_median')
# gaps by role
for nm, d, pref in [('all', at, 'blocks_btwn_txs'), ('sent', at[sent], 'blocks_btwn_input_txs'), ('recv', at[recv], 'blocks_btwn_output_txs')]:
    dd = d.sort_values(['address', 'block'])
    gap = dd.groupby('address').block.diff()
    ok = gap.notna()
    gg = gap[ok].groupby(dd.address[ok])
    for stat in ['sum', 'min', 'max', 'mean', 'median']:
        check(f'{nm}: {stat} gaps', gg.agg(stat), f'{pref}_{"total" if stat == "sum" else stat}', 0)
# counterparties from the edges: inputs x outputs of every tx, self pairs removed
ins = e.loc[e.direction == 'in', ['txId', 'address']]
outs = e.loc[e.direction == 'out', ['txId', 'address']]
pairs = ins.merge(outs, on='txId', suffixes=('_i', '_o'))
print('input x output pairs', len(pairs), flush=True)
pairs = pairs[pairs.address_i != pairs.address_o]
both = pd.concat([pd.DataFrame({'a': pairs.address_i.values, 'b': pairs.address_o.values}),
                  pd.DataFrame({'a': pairs.address_o.values, 'b': pairs.address_i.values})], ignore_index=True)
cnt = both.groupby(['a', 'b']).size()
ga = cnt.groupby(level=0)
check('sum of counts', ga.sum(), 'transacted_w_address_total', 0)
check('min count', ga.min(), 'transacted_w_address_min', 0)
check('max count', ga.max(), 'transacted_w_address_max', 0)
check('mean count', ga.mean(), 'transacted_w_address_mean', 0)
check('median count', ga.median(), 'transacted_w_address_median', 0)
check('counterparties with count > 1', (cnt > 1).groupby(level=0).sum(), 'num_addr_transacted_multiple', 0)
print(f'done {time.time() - t0:.0f} s')

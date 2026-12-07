# -*- coding: utf-8 -*-
# Raw address-transaction edges of Elliptic++ in the table format expected by address_features.build_address_features().
#
# One row per (address, transaction, direction):
#   address      address string
#   txId         Elliptic transaction id
#   direction    'in'  = the address is an input of the transaction (it sends / spends)
#                'out' = the address is an output of the transaction (it receives)
#   value_btc    BTC the address spends in the transaction (direction 'in', all its inputs summed)
#                or receives in the transaction (direction 'out', all its outputs summed)
#   block_number block height of the transaction
#   time_step    Elliptic time step (1..49) of the transaction
# and per-transaction fields repeated on every edge of the transaction:
#   tx_in_btc    total BTC of all inputs of the transaction
#   tx_out_btc   total BTC of all outputs of the transaction (all outputs, also those outside Elliptic++)
#   tx_fee_btc   fee of the transaction = tx_in_btc - tx_out_btc
#   tx_n_in      number of distinct input addresses of the transaction
#   tx_n_out     number of distinct output addresses of the transaction
#   tx_out_other_btc  BTC of the outputs of the transaction that are not Elliptic++ address edges (normally 0);
#                kept so that refresh_tx_fields() can recompute tx_out_btc and the fee after edges are modified
# The builder (address_features.build_address_features) needs only: address, txId, direction, value_btc,
# block_number, time_step, tx_fee_btc, tx_in_btc.
#
# Sources (all in baseline\SGNN_work\data, read only; values there are in satoshi and are divided by 1e8):
#   AddrTxValue_edgelist.csv   input edges (txId, input_address, txhash, input_value, block_timestamp, block_number)
#   TxAddrValue_edgelist.csv   output edges (txId, output_address, txhash, output_value, block_timestamp, block_number)
#   txs_features_new.csv       txId -> Time step (and txhash, block_number)
#   process\input_sent_value.csv / output_recevied_value.csv   every input and output of every transaction
#                              (from BigQuery), used for the transaction totals and the fee
import os

import numpy as np
import pandas as pd

SATOSHI_PER_BTC = 1e8
DEFAULT_DATA_DIR = r'D:\BitcoinAML_SGNN\baseline\SGNN_work\data'
EDGE_COLUMNS = ['address', 'txId', 'direction', 'value_btc', 'block_number', 'time_step',
                'tx_in_btc', 'tx_out_btc', 'tx_fee_btc', 'tx_n_in', 'tx_n_out']


def load_tx_table(data_dir=DEFAULT_DATA_DIR):
    # one row per transaction: txId, txhash, block_number, time_step, tx_in_btc, tx_out_btc, tx_fee_btc
    tx = pd.read_csv(os.path.join(data_dir, 'txs_features_new.csv'),
                     usecols=['txId', 'txhash', 'block_number', 'Time step'])
    tx = tx.rename(columns={'Time step': 'time_step'})
    inp = pd.read_csv(os.path.join(data_dir, 'process', 'input_sent_value.csv'))
    out = pd.read_csv(os.path.join(data_dir, 'process', 'output_recevied_value.csv'))
    # integer satoshi sums are exact; convert to BTC only at the end
    tin = inp.groupby('txhash')['input_value'].sum().rename('tx_in_sat')
    tout = out.groupby('txhash')['output_value'].sum().rename('tx_out_sat')
    tx = tx.merge(tin, left_on='txhash', right_index=True, how='left')
    tx = tx.merge(tout, left_on='txhash', right_index=True, how='left')
    assert tx['tx_in_sat'].notna().all() and tx['tx_out_sat'].notna().all()
    tx['tx_fee_btc'] = (tx['tx_in_sat'] - tx['tx_out_sat']) / SATOSHI_PER_BTC
    tx['tx_in_btc'] = tx['tx_in_sat'] / SATOSHI_PER_BTC
    tx['tx_out_btc'] = tx['tx_out_sat'] / SATOSHI_PER_BTC
    return tx.drop(columns=['tx_in_sat', 'tx_out_sat'])


def load_elliptic_edges(data_dir=DEFAULT_DATA_DIR):
    # returns the edge table described at the top of this file (1,314,241 rows for the full Elliptic++ data)
    tx = load_tx_table(data_dir)
    ein = pd.read_csv(os.path.join(data_dir, 'AddrTxValue_edgelist.csv'),
                      usecols=['txId', 'input_address', 'input_value'])
    ein = ein.rename(columns={'input_address': 'address', 'input_value': 'value_sat'})
    ein['direction'] = 'in'
    eout = pd.read_csv(os.path.join(data_dir, 'TxAddrValue_edgelist.csv'),
                       usecols=['txId', 'output_address', 'output_value'])
    eout = eout.rename(columns={'output_address': 'address', 'output_value': 'value_sat'})
    eout['direction'] = 'out'
    # 5 output addresses are truncated in Elliptic++ (e.g. '1DdNT2n'), so SGNN's value join found no value for them.
    # Recover the value from the BigQuery outputs of the same transaction whose address starts with the truncated
    # string (exactly one match is required); the truncated string stays the address id, as in Elliptic++.
    miss = eout.index[eout['value_sat'].isna()]
    if len(miss) > 0:
        out = pd.read_csv(os.path.join(data_dir, 'process', 'output_recevied_value_new.csv'))
        h = tx.set_index('txId')['txhash']
        for i in miss:
            cand = out[(out['txhash'] == h[eout.at[i, 'txId']]) & out['output_address'].str.startswith(eout.at[i, 'address'])]
            if len(cand) == 1:
                eout.at[i, 'value_sat'] = cand['output_value'].iloc[0]
    e = pd.concat([ein, eout], ignore_index=True)
    e['value_btc'] = e['value_sat'] / SATOSHI_PER_BTC
    e = e.drop(columns=['value_sat'])
    e = e.merge(tx[['txId', 'block_number', 'time_step', 'tx_in_btc', 'tx_out_btc', 'tx_fee_btc']], on='txId',
                how='left')
    assert e['block_number'].notna().all(), 'edge with a txId that is not in txs_features_new.csv'
    n = e.groupby(['txId', 'direction'])['address'].nunique().unstack(fill_value=0)
    e['tx_n_in'] = e['txId'].map(n['in']).astype(np.int64)
    e['tx_n_out'] = e['txId'].map(n['out']).astype(np.int64)
    e['block_number'] = e['block_number'].astype(np.int64)
    e['time_step'] = e['time_step'].astype(np.int64)
    # BTC of outputs that are not Elliptic++ address edges (kept so that refresh_tx_fields() can recompute the fee)
    out_edges = e[e['direction'] == 'out'].groupby('txId')['value_btc'].sum()
    e['tx_out_other_btc'] = e['tx_out_btc'] - e['txId'].map(out_edges).fillna(0.0)
    return e[EDGE_COLUMNS + ['tx_out_other_btc']]


def refresh_tx_fields(edges):
    # recompute the per-transaction fields from the edges after edges were added, removed or changed:
    #   tx_in_btc  = sum of value_btc of the 'in' edges of the transaction
    #   tx_out_btc = sum of value_btc of the 'out' edges + tx_out_other_btc (outputs outside Elliptic++, 0 if absent)
    #   tx_fee_btc = tx_in_btc - tx_out_btc
    #   tx_n_in / tx_n_out = number of distinct input / output addresses
    # block_number and time_step are kept as given on each edge. Returns a new DataFrame.
    e = edges.copy()
    if 'tx_out_other_btc' not in e.columns:
        e['tx_out_other_btc'] = 0.0
    e['tx_out_other_btc'] = e['tx_out_other_btc'].fillna(0.0)
    vin = e[e['direction'] == 'in'].groupby('txId')['value_btc'].sum()
    vout = e[e['direction'] == 'out'].groupby('txId')['value_btc'].sum()
    other = e.groupby('txId')['tx_out_other_btc'].first()
    e['tx_in_btc'] = e['txId'].map(vin).fillna(0.0)
    e['tx_out_btc'] = e['txId'].map(vout).fillna(0.0) + e['txId'].map(other)
    e['tx_fee_btc'] = e['tx_in_btc'] - e['tx_out_btc']
    n = e.groupby(['txId', 'direction'])['address'].nunique().unstack(fill_value=0)
    for d, col in [('in', 'tx_n_in'), ('out', 'tx_n_out')]:
        e[col] = e['txId'].map(n[d]).fillna(0).astype(np.int64) if d in n.columns else 0
    return e

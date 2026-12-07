# -*- coding: utf-8 -*-
# Task 4, step 1: inspect the raw per-edge data in SGNN_work\data (read only) and print which raw fields exist
# for each address-transaction edge. Output goes to stdout (redirected to logs\task04_step1_explore_raw.log).
import os
import time

import numpy as np
import pandas as pd

D = r'D:\BitcoinAML_SGNN\baseline\SGNN_work\data'
t0 = time.time()


def show(name, df):
    print(f'\n== {name}: {len(df):,} rows, columns {list(df.columns)}')
    print(df.dtypes.to_string())
    print(df.head(3).to_string())
    print('null counts:', df.isna().sum().to_dict())


ati = pd.read_csv(os.path.join(D, 'AddrTxValue_edgelist.csv'))
show('AddrTxValue_edgelist.csv (input edges: address -> tx)', ati)
tao = pd.read_csv(os.path.join(D, 'TxAddrValue_edgelist.csv'))
show('TxAddrValue_edgelist.csv (output edges: tx -> address)', tao)
tt = pd.read_csv(os.path.join(D, 'txs_time_new.csv'))
show('txs_time_new.csv', tt)
ts = pd.read_csv(os.path.join(D, 'txs_features_new.csv'), usecols=['txId', 'txhash', 'block_number', 'Time step'])
show('txs_features_new.csv (first id/time columns only)', ts)
for fn in ['input_sent_value.csv', 'output_recevied_value.csv', 'input_sent_value_new.csv', 'output_recevied_value_new.csv']:
    show('process/' + fn, pd.read_csv(os.path.join(D, 'process', fn)))
aio = pd.read_csv(os.path.join(D, 'process', 'address_inOrOut_tx_time_class.csv'))
show('process/address_inOrOut_tx_time_class.csv', aio)

# relation between time step and block number
m = ts.groupby('Time step')['block_number'].agg(['min', 'max', 'count'])
print('\nblock number range per time step:\n', m.to_string())
overlap = (m['min'].values[1:] <= m['max'].values[:-1]).sum()
print('time steps whose first block is <= the previous step last block:', overlap)

# input value units: compare with the raw json-derived csv; are inputs complete per tx?
inp_raw = pd.read_csv(os.path.join(D, 'process', 'input_sent_value.csv'))
out_raw = pd.read_csv(os.path.join(D, 'process', 'output_recevied_value.csv'))
print('\nraw input rows', len(inp_raw), 'unique txhash', inp_raw.txhash.nunique(),
      'rows with empty address', inp_raw.input_address.isna().sum())
print('raw output rows', len(out_raw), 'unique txhash', out_raw.txhash.nunique(),
      'rows with empty address', out_raw.output_address.isna().sum())
print('max input value', inp_raw.input_value.max(), 'max output value', out_raw.output_value.max())
sin = inp_raw.groupby('txhash').input_value.sum()
sout = out_raw.groupby('txhash').output_value.sum()
fee = (sin - sout).dropna()
print('fee = sum(in) - sum(out) over raw rows: n', len(fee), 'negative', (fee < 0).sum(), 'zero', (fee == 0).sum(),
      'quantiles (satoshi)', fee.quantile([0, .01, .5, .99, 1]).to_dict())
print('txhash with inputs but no outputs', len(set(sin.index) - set(sout.index)),
      'with outputs but no inputs', len(set(sout.index) - set(sin.index)))

# edge coverage against Elliptic++ AddrTx/TxAddr
addrtx = pd.read_csv(os.path.join(D, 'AddrTx_edgelist.csv'))
txaddr = pd.read_csv(os.path.join(D, 'TxAddr_edgelist.csv'))
print('\nAddrTx rows', len(addrtx), 'AddrTxValue rows', len(ati), 'TxAddr rows', len(txaddr), 'TxAddrValue rows', len(tao))
print('AddrTxValue null value', ati.input_value.isna().sum(), 'TxAddrValue null value', tao.output_value.isna().sum())
print('duplicate (txId,address) input', ati.duplicated(['txId', 'input_address']).sum(),
      'output', tao.duplicated(['txId', 'output_address']).sum())

# wallet features: one row per (address, step); are features identical across steps?
wf = pd.read_csv(os.path.join(D, 'wallets_features.csv'))
print('\nwallets_features rows', len(wf), 'addresses', wf.address.nunique())
feat_cols = list(wf.columns[2:])
nun = wf.groupby('address')[feat_cols].nunique().max()
print('max number of distinct values of a feature within one address:', int(nun.max()))
wa = wf.drop_duplicates('address')
addrs_edges = set(ati.input_address) | set(tao.output_address)
print('wallet addresses present in the edge lists:', wa.address.isin(addrs_edges).sum(), 'of', len(wa))
steps_per_addr = wf.groupby('address')['Time step'].nunique()
print('wallet rows per address vs num_timesteps_appeared_in: equal for',
      (steps_per_addr.reindex(wa.address).values == wa.num_timesteps_appeared_in.values).mean())
print(wa[feat_cols].describe().T.to_string())
print(f'\ndone {time.time() - t0:.1f} s')

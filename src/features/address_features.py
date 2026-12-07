# -*- coding: utf-8 -*-
# Reusable builder of the 55 Elliptic++ address (wallet) features from raw address-transaction edges.
#
# Main entry point: build_address_features(edges, cutoff=None, cutoff_on='time_step', addresses=None)
# The edge table format is documented in features\raw_edges.py (load_elliptic_edges() builds it for Elliptic++;
# refresh_tx_fields() recomputes the per-transaction columns after edges were modified).
#
# Definitions. For an address a, let T(a) be the set of transactions (after the cutoff filter) in which a is an input
# and/or an output. For every tx in T(a):
#   in(a,tx)  = BTC that a spends in tx (sum of its 'in' edges),  out(a,tx) = BTC that a receives in tx
#   net(a,tx) = out(a,tx) - in(a,tx)            (a self-transfer, i.e. a is input and output, is netted)
#   amt(a,tx) = |net(a,tx)|
#   tx is a "sent" tx of a if net(a,tx) <= 0, otherwise a "received" tx of a
#   S(a) = sent txs, R(a) = received txs, blk(tx) = block number, fee(tx) = tx_fee_btc, tin(tx) = tx_in_btc
# Statistics "_total/_min/_max/_mean/_median" are the sum/min/max/mean/median of the listed values; an empty list
# gives 0 for all five.
# Features (same names and order as wallets_features.csv, columns 3..57):
#   num_txs_as_sender            = |S(a)|
#   num_txs_as receiver          = |R(a)|
#   first_block_appeared_in      = min blk(tx) over T(a)
#   last_block_appeared_in       = max blk(tx) over T(a)
#   lifetime_in_blocks           = last_block_appeared_in - first_block_appeared_in
#   total_txs                    = |T(a)|
#   first_sent_block             = min blk(tx) over S(a), 0 if S(a) is empty
#   first_received_block         = min blk(tx) over R(a), 0 if R(a) is empty
#   num_timesteps_appeared_in    = number of distinct time steps of T(a)
#   btc_transacted_*             = statistics of amt(a,tx) over T(a)
#   btc_sent_*                   = statistics over T(a) of amt(a,tx) for tx in S(a) and 0 for tx in R(a)
#   btc_received_*               = statistics over T(a) of amt(a,tx) for tx in R(a) and 0 for tx in S(a)
#   fees_*                       = statistics of fee(tx) over T(a)  (the whole transaction fee)
#   fees_as_share_*              = statistics of fee(tx) * gross(a,tx) / tin(tx) over T(a), where
#                                  gross(a,tx) = in(a,tx) for tx in S(a) and out(a,tx) for tx in R(a)
#                                  (the part of the fee proportional to a's gross amount, not netted; 0 if tin = 0)
#   blocks_btwn_txs_*            = statistics of the gaps blk(tx_k+1) - blk(tx_k) between consecutive txs of T(a)
#                                  sorted by block (|T(a)| - 1 gaps)
#   blocks_btwn_input_txs_*      = the same over S(a)
#   blocks_btwn_output_txs_*     = the same over R(a)
#   For the last six: every tx gives the (input address, output address) pairs of all its inputs x outputs; pairs
#   of an address with itself are dropped. c(a,b) = number of such pairs, over T(a), between a and b in either
#   direction. B(a) = the set of b with c(a,b) > 0.
#   num_addr_transacted_multiple = number of b in B(a) with c(a,b) > 1
#   transacted_w_address_total   = sum of c(a,b) over B(a)
#   transacted_w_address_min/max/mean/median = min/max/mean/median of c(a,b) over B(a)
import numpy as np
import pandas as pd

FEATURE_NAMES = [
    'num_txs_as_sender', 'num_txs_as receiver', 'first_block_appeared_in', 'last_block_appeared_in',
    'lifetime_in_blocks', 'total_txs', 'first_sent_block', 'first_received_block', 'num_timesteps_appeared_in',
    'btc_transacted_total', 'btc_transacted_min', 'btc_transacted_max', 'btc_transacted_mean', 'btc_transacted_median',
    'btc_sent_total', 'btc_sent_min', 'btc_sent_max', 'btc_sent_mean', 'btc_sent_median',
    'btc_received_total', 'btc_received_min', 'btc_received_max', 'btc_received_mean', 'btc_received_median',
    'fees_total', 'fees_min', 'fees_max', 'fees_mean', 'fees_median',
    'fees_as_share_total', 'fees_as_share_min', 'fees_as_share_max', 'fees_as_share_mean', 'fees_as_share_median',
    'blocks_btwn_txs_total', 'blocks_btwn_txs_min', 'blocks_btwn_txs_max', 'blocks_btwn_txs_mean',
    'blocks_btwn_txs_median',
    'blocks_btwn_input_txs_total', 'blocks_btwn_input_txs_min', 'blocks_btwn_input_txs_max',
    'blocks_btwn_input_txs_mean', 'blocks_btwn_input_txs_median',
    'blocks_btwn_output_txs_total', 'blocks_btwn_output_txs_min', 'blocks_btwn_output_txs_max',
    'blocks_btwn_output_txs_mean', 'blocks_btwn_output_txs_median',
    'num_addr_transacted_multiple', 'transacted_w_address_total', 'transacted_w_address_min',
    'transacted_w_address_max', 'transacted_w_address_mean', 'transacted_w_address_median']
assert len(FEATURE_NAMES) == 55
REQUIRED_COLUMNS = ['address', 'txId', 'direction', 'value_btc', 'block_number', 'time_step', 'tx_fee_btc', 'tx_in_btc']
STATS = [('total', 'sum'), ('min', 'min'), ('max', 'max'), ('mean', 'mean'), ('median', 'median')]


def _stats(values, keys, index, prefix):
    # five statistics of `values` grouped by `keys`, reindexed to `index`; groups without values give 0
    g = pd.Series(np.asarray(values, dtype=np.float64)).groupby(np.asarray(keys))
    out = {}
    for suffix, fn in STATS:
        out[f'{prefix}_{suffix}'] = g.agg(fn).reindex(index).fillna(0.0)
    return out


def _gap_stats(at, mask, index, prefix):
    # statistics of the block gaps between consecutive transactions (sorted by block) of each address
    d = at.loc[mask, ['address', 'block_number']].sort_values(['address', 'block_number'], kind='mergesort')
    gap = d.groupby('address', sort=False)['block_number'].diff()
    ok = gap.notna().values
    return _stats(gap.values[ok], d['address'].values[ok], index, prefix)


def select_edges(edges, cutoff=None, cutoff_on='time_step'):
    # edges at or before the cutoff (cutoff_on = 'time_step' or 'block_number'); cutoff None keeps every edge
    if cutoff is None:
        return edges
    if cutoff_on not in ('time_step', 'block_number'):
        raise ValueError("cutoff_on must be 'time_step' or 'block_number'")
    return edges[edges[cutoff_on] <= cutoff]


def build_address_features(edges, cutoff=None, cutoff_on='time_step', addresses=None):
    # Returns a DataFrame indexed by address with the 55 FEATURE_NAMES columns (float64), computed from the edges at
    # or before `cutoff`. `addresses` (optional) limits the output to these addresses, in this order; an address
    # without any edge up to the cutoff gets a row of NaN. Without `addresses`, every address of the selected edges
    # is returned, sorted. Edges of other addresses are still used for the per-transaction counterpart features.
    missing = [c for c in REQUIRED_COLUMNS if c not in edges.columns]
    if missing:
        raise ValueError(f'edges lack columns {missing}')
    if not set(edges['direction'].unique()) <= {'in', 'out'}:
        raise ValueError("direction must be 'in' or 'out'")
    e = select_edges(edges, cutoff, cutoff_on)
    if addresses is not None:
        target = pd.Index(pd.unique(np.asarray(addresses, dtype=object)))
        e_target = e[e['address'].isin(target)]
        # all edges of the transactions of the target addresses (needed for the counterpart features)
        e = e[e['txId'].isin(pd.unique(e_target['txId']))]
    else:
        e_target = e
    # one row per (address, tx) of the target addresses
    t = e_target[['address', 'txId', 'direction', 'value_btc', 'block_number', 'time_step', 'tx_fee_btc', 'tx_in_btc']]
    t = t.assign(v_in=np.where(t['direction'].values == 'in', t['value_btc'].values, 0.0),
                 v_out=np.where(t['direction'].values == 'out', t['value_btc'].values, 0.0))
    at = t.groupby(['address', 'txId'], sort=True).agg(
        v_in=('v_in', 'sum'), v_out=('v_out', 'sum'), block_number=('block_number', 'first'),
        time_step=('time_step', 'first'), fee=('tx_fee_btc', 'first'), tx_in=('tx_in_btc', 'first')).reset_index()
    index = pd.Index(pd.unique(at['address'].values), name='address')
    net = at['v_out'].values - at['v_in'].values
    amt = np.abs(net)
    sent = net <= 0
    recv = ~sent
    keys = at['address'].values
    g = at.groupby('address', sort=False)
    f = {}
    f['num_txs_as_sender'] = pd.Series(sent.astype(np.float64)).groupby(keys).sum().reindex(index)
    f['num_txs_as receiver'] = pd.Series(recv.astype(np.float64)).groupby(keys).sum().reindex(index)
    f['first_block_appeared_in'] = g['block_number'].min().reindex(index).astype(np.float64)
    f['last_block_appeared_in'] = g['block_number'].max().reindex(index).astype(np.float64)
    f['lifetime_in_blocks'] = f['last_block_appeared_in'] - f['first_block_appeared_in']
    f['total_txs'] = g.size().reindex(index).astype(np.float64)
    f['first_sent_block'] = at.loc[sent].groupby('address')['block_number'].min().reindex(index).fillna(0).astype(np.float64)
    f['first_received_block'] = at.loc[recv].groupby('address')['block_number'].min().reindex(index).fillna(0).astype(np.float64)
    f['num_timesteps_appeared_in'] = g['time_step'].nunique().reindex(index).astype(np.float64)
    f.update(_stats(amt, keys, index, 'btc_transacted'))
    f.update(_stats(np.where(sent, amt, 0.0), keys, index, 'btc_sent'))
    f.update(_stats(np.where(recv, amt, 0.0), keys, index, 'btc_received'))
    f.update(_stats(at['fee'].values, keys, index, 'fees'))
    tin = at['tx_in'].values
    gross = np.where(sent, at['v_in'].values, at['v_out'].values)
    share = np.divide(at['fee'].values * gross, tin, out=np.zeros(len(at)), where=tin != 0)
    f.update(_stats(share, keys, index, 'fees_as_share'))
    f.update(_gap_stats(at, np.ones(len(at), dtype=bool), index, 'blocks_btwn_txs'))
    f.update(_gap_stats(at, sent, index, 'blocks_btwn_input_txs'))
    f.update(_gap_stats(at, recv, index, 'blocks_btwn_output_txs'))
    # counterpart pairs: inputs x outputs of every transaction, without self pairs, kept if one side is a target
    ins = e.loc[e['direction'] == 'in', ['txId', 'address']].drop_duplicates()
    outs = e.loc[e['direction'] == 'out', ['txId', 'address']].drop_duplicates()
    p = ins.merge(outs, on='txId', suffixes=('_i', '_o'))
    p = p[p['address_i'].values != p['address_o'].values]
    a = np.concatenate([p['address_i'].values, p['address_o'].values])
    b = np.concatenate([p['address_o'].values, p['address_i'].values])
    keep = pd.Index(index).get_indexer(a) >= 0
    cnt = pd.DataFrame({'a': a[keep], 'b': b[keep]}).groupby(['a', 'b'], sort=False).size()
    ca = cnt.groupby(level=0, sort=False)
    f['num_addr_transacted_multiple'] = (cnt > 1).groupby(level=0, sort=False).sum().reindex(index).fillna(0).astype(np.float64)
    for suffix, fn in STATS:
        f[f'transacted_w_address_{suffix}'] = ca.agg(fn).reindex(index).fillna(0).astype(np.float64)
    out = pd.DataFrame({name: np.asarray(f[name], dtype=np.float64) for name in FEATURE_NAMES}, index=index)
    if addresses is not None:
        out = out.reindex(target)
    else:
        out = out.sort_index()
    out.index.name = 'address'
    return out

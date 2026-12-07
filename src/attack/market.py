# -*- coding: utf-8 -*-
# Market data for the attack: the fee table and the donor index for transaction-feature imputation.
#
# Transaction shape = (n_in, n_out) = number of distinct input / output addresses of the transaction in the Elliptic++
# edge table (tx_n_in, tx_n_out). For 21 of 202,804 transactions part of the output value goes to outputs outside
# Elliptic++ (tx_out_other); their shape counts only the Elliptic++ outputs.
#
# Fee table (FeeTable): for every time step and every shape observed in that step, the number of transactions and the
# 10th, 50th (median) and 90th percentile of their fee in satoshi (numpy percentile, linear interpolation, rounded up
# to whole satoshi). lookup(step, n_in, n_out) uses the shape itself if the step has at least MIN_TXS = 20
# transactions of that shape; otherwise the nearest shape of the same step with at least 20 transactions, nearest by
# |n_in - n_in'| + |n_out - n_out'|, ties broken by the smaller |n_in - n_in'|, then the smaller n_in' + n_out', then
# the smaller n_in'.
#
# Donor index (DonorIndex): for a new or changed transaction of step t with shape (n_in, n_out) and total input value
# v (satoshi), the donor is the real transaction of step t with the same shape and the closest total input value
# (ties: smaller txId), chosen only among transactions that are not labelled illicit (class 1 in txs_classes.csv).
# If the step has no such transaction of that shape, the nearest shape is used with the same distance rule as the fee
# table (any number of transactions). The donor's 182 transaction features replace those of the new/changed one.
import numpy as np
import pandas as pd

MIN_TXS = 20


def tx_table(edges):
    # one row per transaction: txId, time_step, block_number, n_in, n_out, fee_sat, in_sat
    g = edges.groupby('txId', sort=True)
    t = pd.DataFrame({'time_step': g['time_step'].first(), 'block_number': g['block_number'].first(),
                      'n_in': g['tx_n_in'].first(), 'n_out': g['tx_n_out'].first(),
                      'fee_sat': np.round(g['tx_fee_btc'].first() * 1e8).astype(np.int64),
                      'in_sat': np.round(g['tx_in_btc'].first() * 1e8).astype(np.int64)})
    return t.reset_index()


def _nearest(shapes, n_in, n_out):
    # index into `shapes` (array of (n_in, n_out)) of the nearest shape by the rule in the header
    di = np.abs(shapes[:, 0] - n_in)
    do = np.abs(shapes[:, 1] - n_out)
    key = np.lexsort((shapes[:, 0], shapes[:, 0] + shapes[:, 1], di, di + do))
    return int(key[0])


def build_fee_table(edges):
    # DataFrame time_step, n_in, n_out, n_txs, p10_sat, median_sat, p90_sat (every observed shape of every step)
    t = tx_table(edges)
    rows = []
    for (s, i, o), g in t.groupby(['time_step', 'n_in', 'n_out']):
        f = g['fee_sat'].values.astype(np.float64)
        p = np.ceil(np.percentile(f, [10, 50, 90])).astype(np.int64)
        rows.append((s, i, o, len(f), p[0], p[1], p[2]))
    return pd.DataFrame(rows, columns=['time_step', 'n_in', 'n_out', 'n_txs', 'p10_sat', 'median_sat', 'p90_sat'])


class FeeTable:
    def __init__(self, table):
        self.table = table
        self.by_step = {}
        for s, g in table.groupby('time_step'):
            ok = g[g['n_txs'] >= MIN_TXS]
            self.by_step[int(s)] = (ok[['n_in', 'n_out']].values.astype(np.int64),
                                    ok[['p10_sat', 'median_sat', 'p90_sat']].values.astype(np.int64),
                                    {(int(a), int(b)): k for k, (a, b) in enumerate(ok[['n_in', 'n_out']].values)})
        self.cache = {}

    def lookup(self, step, n_in, n_out):
        # returns (p10, median, p90) in satoshi, the shape used and whether it is the exact shape
        key = (step, n_in, n_out)
        if key not in self.cache:
            shapes, vals, idx = self.by_step[step]
            k = idx.get((n_in, n_out))
            exact = k is not None
            if not exact:
                k = _nearest(shapes, n_in, n_out)
            p10, med, p90 = (int(v) for v in vals[k])
            self.cache[key] = (p10, med, p90, (int(shapes[k, 0]), int(shapes[k, 1])), exact)
        return self.cache[key]

    def median(self, step, n_in, n_out):
        return self.lookup(step, n_in, n_out)[1]


class DonorIndex:
    def __init__(self, edges, tx_class):
        # tx_class: Series txId -> class (1 illicit, 2 licit, 3 unknown)
        t = tx_table(edges)
        t['cls'] = t['txId'].map(tx_class).values
        assert t['cls'].notna().all()
        t = t[t['cls'] != 1]
        self.by_step = {}
        for s, g in t.groupby('time_step'):
            shp = {}
            for (i, o), h in g.groupby(['n_in', 'n_out']):
                h = h.sort_values(['in_sat', 'txId'], kind='mergesort')
                shp[(int(i), int(o))] = (h['in_sat'].values, h['txId'].values)
            self.by_step[int(s)] = (np.array(list(shp.keys()), dtype=np.int64), shp)
        self.cache = {}

    def donor(self, step, n_in, n_out, in_sat):
        # returns (donor txId, exact shape found)
        key = (step, n_in, n_out, in_sat)
        if key in self.cache:
            return self.cache[key]
        shapes, shp = self.by_step[step]
        exact = (n_in, n_out) in shp
        sh = (n_in, n_out) if exact else tuple(int(v) for v in shapes[_nearest(shapes, n_in, n_out)])
        vals, ids = shp[sh]
        j = int(np.searchsorted(vals, in_sat))
        cand = [k for k in (j - 1, j) if 0 <= k < len(vals)]
        # closest value; ties -> smaller txId
        best = min(cand, key=lambda k: (abs(int(vals[k]) - in_sat), int(ids[k])))
        # values equal to the best distance may occur several times: take the smallest txId among them
        dist = abs(int(vals[best]) - in_sat)
        lo = int(np.searchsorted(vals, in_sat - dist, side='left'))
        hi = int(np.searchsorted(vals, in_sat + dist, side='right'))
        tie = [k for k in range(lo, hi) if abs(int(vals[k]) - in_sat) == dist]
        res = (int(min(ids[k] for k in tie)), exact)
        self.cache[key] = res
        return res

# -*- coding: utf-8 -*-
# Task 6, step 1: donor rules for the 182 Elliptic transaction features of a new or changed transaction.
#
# A new or changed transaction has no Elliptic transaction features (they are anonymous). Task 5 gave it the features
# of a real donor transaction of the same time step, the same shape (n_in, n_out) and the closest total input value,
# chosen only among transactions NOT labelled illicit (class != 1). That choice uses the labels, which a real attacker
# does not have. This module adds two label-blind rules and keeps the task-5 rule for comparison:
#   D0  nearest, non-illicit only (the task-5 rule; class 1 excluded from the donor pool)
#   D1  nearest, label-blind      (the transaction of the step with the same shape and closest total input value,
#                                  chosen among ALL transactions of the step; nearest shape if the step has none)
#   D2  mean of 5, label-blind    (the mean of the 182-feature vectors of the 5 transactions chosen as in D1 -
#                                  the 5 of the chosen shape with the closest total input value; fewer if the shape
#                                  has fewer than 5)
# The shape fall-back (nearest shape by the fee-table rule) is the same in all three rules. A VecDonor returns, for a
# transaction, the list of source txIds (1 for D0/D1, up to 5 for D2) and the mean of their 182-feature vectors.
import numpy as np

from attack.market import tx_table, _nearest


class VecDonor:
    def __init__(self, edges, tx_class, tx_X, tx_pos, mode):
        # tx_class: Series txId -> class (1 illicit, 2/0 licit, 3 unknown); tx_X: (n_tx, 182); tx_pos: Series txId->row
        assert mode in ('D0', 'D1', 'D2'), mode
        self.mode = mode
        self.tx_X = tx_X
        self.tx_pos = tx_pos
        self.k = 5 if mode == 'D2' else 1
        t = tx_table(edges)
        t['cls'] = t['txId'].map(tx_class).values
        assert t['cls'].notna().all()
        if mode == 'D0':
            t = t[t['cls'] != 1]            # D0: exclude illicit from the donor pool (task-5 rule)
        self.by_step = {}
        self.cls = {int(x): int(c) for x, c in zip(t['txId'].values, t['cls'].values)}
        for s, g in t.groupby('time_step'):
            shp = {}
            for (i, o), h in g.groupby(['n_in', 'n_out']):
                h = h.sort_values(['in_sat', 'txId'], kind='mergesort')
                shp[(int(i), int(o))] = (h['in_sat'].values.astype(np.int64), h['txId'].values.astype(np.int64))
            self.by_step[int(s)] = (np.array(list(shp.keys()), dtype=np.int64), shp)
        self._ids_cache = {}
        self._vec_cache = {}

    def donor_ids(self, step, n_in, n_out, in_sat):
        # returns (tuple of source txIds, exact shape found). The first id is the single nearest (ties: smaller txId).
        key = (step, n_in, n_out, int(in_sat))
        hit = self._ids_cache.get(key)
        if hit is not None:
            return hit
        shapes, shp = self.by_step[step]
        exact = (n_in, n_out) in shp
        sh = (n_in, n_out) if exact else tuple(int(v) for v in shapes[_nearest(shapes, n_in, n_out)])
        vals, ids = shp[sh]
        order = np.argsort((np.abs(vals.astype(np.int64) - int(in_sat)), ids), kind='stable') \
            if False else None
        # rank by (|value - in_sat|, txId); vals and ids are already sorted by (value, txId)
        dist = np.abs(vals.astype(np.int64) - int(in_sat))
        rank = np.lexsort((ids, dist))      # primary key dist (last), secondary txId
        chosen = tuple(int(ids[j]) for j in rank[:self.k])
        res = (chosen, exact)
        self._ids_cache[key] = res
        return res

    def vector(self, ids):
        # mean of the 182-feature vectors of the source txIds (one row for D0/D1)
        hit = self._vec_cache.get(ids)
        if hit is None:
            rows = self.tx_X[self.tx_pos[np.asarray(ids, dtype=np.int64)].values]
            hit = rows.mean(axis=0) if len(ids) > 1 else rows[0]
            self._vec_cache[ids] = hit
        return hit

    def label_of(self, txId):
        # 1 illicit, 2/0 licit, 3 unknown; for the D1 donor-label statistics (uses the full, unfiltered map)
        return self.cls.get(int(txId), 3)

# -*- coding: utf-8 -*-
# Task 19, part 2: held-out label-blind donor rules for the 182 anonymised features of a new or changed transaction.
# Built from src\attack2\donors2.py (copied, not modified) and src\attack2\rebuild2.py (rebuild_rows copied for D5). Changes are listed in
# reports\task_19_changes.md.
#   D1  (paper)  the transaction of the same step and shape with the closest total input value (ties: smaller txId)
#   D3  random-of-10: the 10 transactions of the same step and shape with the closest total input value (fewer if the shape has fewer;
#       ranked as in D1), one of them drawn at random. Seed: RandomState(crc32('1|step|n_in|n_out|in_sat')), so the donor is fixed per
#       transaction (the same transaction always gets the same donor, also in a replay).
#   D4  earlier step: the D1 rule applied to step t-1; if step t-1 has no transaction of that shape, the nearest earlier step that has
#       one; if no earlier step has it (or t = 1), the D1 donor of step t (a fall-back, counted afterwards from the donor's step).
#   D5  worst case for the defender: among the same 10 candidates as D3, the donor that gives the lowest model score for the attacked
#       address. With several new or changed transactions of the attacked address, the choice is made by coordinate descent: start from
#       the D1 donors, then for each transaction in turn try its 10 candidates with the others fixed and keep the lowest score; repeat
#       the pass once if anything changed (at most 2 passes). Transactions that do not touch the attacked address keep their D1 donor.
#       D5 needs the model's scores, so it is an upper bound on what any donor choice could do, not a rule a launderer could apply.
# The shape fall-back (nearest shape if the step has none of the exact shape) is the D1 rule in every case.
import zlib

import numpy as np
import pandas as pd

from attack.market import _nearest
from attack2.donors2 import VecDonor

N_CAND = 10
MAX_PASSES = 2


class VecDonor19(VecDonor):
    # copy of the D1 VecDonor (by_step, tx_X, tx_pos of an existing D1 donor) with the rule `mode`
    def __init__(self, base, mode):
        assert mode in ('D1', 'D3', 'D4', 'D5'), mode
        assert base.mode == 'D1'
        self.mode, self.k = mode, 1
        self.tx_X, self.tx_pos, self.by_step, self.cls = base.tx_X, base.tx_pos, base.by_step, base.cls
        self._ids_cache, self._vec_cache, self._cand_cache = {}, {}, {}

    def cands(self, step, n_in, n_out, in_sat, n=N_CAND):
        # (up to n ids ranked by (|value - in_sat|, txId), exact shape found); the first id is the D1 donor
        key = (step, n_in, n_out, int(in_sat), n)
        hit = self._cand_cache.get(key)
        if hit is not None:
            return hit
        shapes, shp = self.by_step[step]
        exact = (n_in, n_out) in shp
        sh = (n_in, n_out) if exact else tuple(int(v) for v in shapes[_nearest(shapes, n_in, n_out)])
        vals, ids = shp[sh]
        dist = np.abs(vals.astype(np.int64) - int(in_sat))
        rank = np.lexsort((ids, dist))
        res = (tuple(int(ids[j]) for j in rank[:n]), exact)
        self._cand_cache[key] = res
        return res

    def donor_ids(self, step, n_in, n_out, in_sat):
        key = (step, n_in, n_out, int(in_sat))
        hit = self._ids_cache.get(key)
        if hit is not None:
            return hit
        if self.mode in ('D1', 'D5'):
            ids, exact = self.cands(step, n_in, n_out, in_sat, 1)
            res = (ids[:1], exact)
        elif self.mode == 'D3':
            ids, exact = self.cands(step, n_in, n_out, in_sat)
            j = np.random.RandomState(zlib.crc32(f'1|{step}|{n_in}|{n_out}|{int(in_sat)}'.encode('ascii'))).randint(len(ids))
            res = ((ids[j],), exact)
        else:
            res = None
            for s in range(int(step) - 1, 0, -1):
                if s in self.by_step and (n_in, n_out) in self.by_step[s][1]:
                    ids, exact = self.cands(s, n_in, n_out, in_sat, 1)
                    res = (ids[:1], exact)
                    break
            if res is None:
                ids, exact = self.cands(step, n_in, n_out, in_sat, 1)
                res = (ids[:1], exact)
        self._ids_cache[key] = res
        return res


def _uses_donor(G, tx):
    return not (tx.kind == 'orig' and (not tx.changed or getattr(G, 'keep_changed_features', False)))


def rebuild_rows_d5(G, items, round_trip=True):
    # copy of src\attack2\rebuild2.rebuild_rows; NEW: the D5 donor choice (d5_choose) before the 182 means are formed
    from attack.local_rebuild import csv_round_trip, NEW_ORDER_BASE, STATE_TX_OFFSET
    from attack.state import frame_for, FRAME_COLUMNS
    from attack2.rebuild2 import tx_vector
    from features.address_features import build_address_features
    recs, targets, rowinfo = [], [], []
    for k, (state, addrs) in enumerate(items):
        sfx, off = f'#{k}', k * STATE_TX_OFFSET
        recs.extend((r[0] + sfx, r[1] + off) + r[2:] for r in frame_for(state, addrs))
        t = state.t
        step_txs = [tx for tx in state.txs.values() if tx.step == t]
        for addr in addrs:
            targets.append(f'{addr}#{k}')
            own = [tx for tx in step_txs if addr in tx.ins or addr in tx.outs]
            if addr == state.a:
                key = [state.pair_order.get(tx.txId, NEW_ORDER_BASE + tx.txId) if tx.kind == 'orig' and tx.txId in state.pair_order
                       else NEW_ORDER_BASE + tx.txId for tx in own]
            else:
                key = [NEW_ORDER_BASE + tx.txId for tx in own]
            rowinfo.append((k, addr, [tx for _, tx in sorted(zip(key, own), key=lambda z: z[0])]))
    edges = pd.DataFrame(recs, columns=FRAME_COLUMNS)
    t_all = {s.t for s, _ in items}
    if len(t_all) == 1:
        W = build_address_features(edges, cutoff=t_all.pop(), addresses=targets).values
    else:
        W = np.vstack([build_address_features(edges[edges['address'].str.endswith(f'#{k}')], cutoff=s.t,
                                              addresses=[x for x in targets if x.endswith(f'#{k}')]).values
                       for k, (s, _) in enumerate(items)])
    choice = d5_choose(G, items, rowinfo, W, round_trip)                       # NEW
    vecs, vec_keys = [], []
    for r, (k, addr, txs) in enumerate(rowinfo):
        for tx in txs:
            c = choice[k].get(tx.txId)                                         # NEW
            vecs.append(G.tx_X[G.tx_pos[c]] if c is not None else tx_vector(G, items[k][0], tx)[0])
            vec_keys.append(r)
    fr = pd.DataFrame(np.asarray(vecs, dtype=np.float64))
    fr.insert(0, 'k', np.asarray(vec_keys, dtype=np.int64))
    M = fr.groupby('k', sort=True).mean().reindex(np.arange(len(rowinfo))).values
    if round_trip:
        M = csv_round_trip(M)
    G._d5_last = (items, choice)
    return np.hstack([W, M])


def d5_choose(G, items, rowinfo, W, round_trip):
    # per item: {txId: chosen donor txId} for the new or changed transactions of the attacked address
    from attack.local_rebuild import csv_round_trip
    choice = [dict() for _ in items]
    probs = []      # per item: (row of W, list of base vectors, positions of donor transactions, candidate ids, current index)
    for r, (k, addr, txs) in enumerate(rowinfo):
        st = items[k][0]
        if addr != st.a:
            continue
        V, pos, cand = [], [], []
        for j, tx in enumerate(txs):
            if _uses_donor(G, tx):
                nin, nout = tx.shape
                ids, _ = G.vecdonor.cands(tx.step, nin, nout, tx.in_sat)
                V.append(G.tx_X[G.tx_pos[ids[0]]].astype(np.float64))
                pos.append(j)
                cand.append(ids)
            else:
                V.append(G.tx_X[G.tx_pos[tx.txId]].astype(np.float64))
        if pos:
            probs.append([k, W[r], np.array(V), pos, cand, [0] * len(pos), [tx.txId for tx in txs]])
    if probs:
        for _ in range(MAX_PASSES):
            changed = False
            for j in range(max(len(p[3]) for p in probs)):
                rows, owner = [], []
                for pi, p in enumerate(probs):
                    if j >= len(p[3]):
                        continue
                    _, w, V, pos, cand, cur, _ = p
                    base = V.sum(axis=0) - V[pos[j]]
                    for c in cand[j]:
                        rows.append((w, (base + G.tx_X[G.tx_pos[c]]) / len(V)))
                        owner.append(pi)
                M = np.array([m for _, m in rows])
                if round_trip:
                    M = csv_round_trip(M)
                s = G.d5_model.score(np.hstack([np.array([w for w, _ in rows]), M]))
                owner = np.array(owner)
                for pi in np.unique(owner):
                    p = probs[pi]
                    best = int(np.argmin(s[owner == pi]))
                    if best != p[5][j]:
                        changed = True
                        p[5][j] = best
                        p[2][p[3][j]] = G.tx_X[G.tx_pos[p[4][j][best]]]
            if not changed:
                break
        for k, w, V, pos, cand, cur, txids in probs:
            for j, pj in enumerate(pos):
                choice[k][txids[pj]] = cand[j][cur[j]]
    return choice


def tx_vector_d5(G, state, tx):
    # replacement of src\attack2\rebuild2.tx_vector as used by src\attack2\search2.touched_edges (donor record of the final state)
    from attack2.rebuild2 import tx_vector
    if not _uses_donor(G, tx):
        return tx_vector(G, state, tx)
    last = getattr(G, '_d5_te', None)
    if last is None or last[0] is not state:
        rebuild_rows_d5(G, [(state, list(state.attackers))])
        G._d5_te = (state, G._d5_last[1][0])
        last = G._d5_te
    c = last[1].get(tx.txId)
    nin, nout = tx.shape
    ids, exact = G.vecdonor.cands(tx.step, nin, nout, tx.in_sat)
    if c is None:
        c = ids[0]
    return G.tx_X[G.tx_pos[c]], (int(c),), True, exact


def install(G, mode, model=None):
    # sets the donor rule of this process (G = tools\task15\store.load()); D5 also replaces rebuild_rows and touched_edges' tx_vector
    import attack2.rebuild2 as R2
    import attack2.search2 as S2
    G.vecdonor = VecDonor19(G.vecdonor, mode)
    G.donor_mode = mode
    if mode == 'D5':
        assert model is not None
        G.d5_model = model
        R2.rebuild_rows = rebuild_rows_d5
        S2.tx_vector = tx_vector_d5
    return G

# -*- coding: utf-8 -*-
# Task 6, step 1: greedy query attack, identical to src\attack\search.py except that the 182-feature vector of a new
# or changed transaction comes from the vector-returning donor (src\attack2\rebuild2.tx_vector / src\attack2\donors2),
# so the label-blind rules D1/D2 can be used. candidates(), the feasibility check and the greedy logic are unchanged
# (candidates and feasibility are imported from src\attack unchanged). touched_edges records the donor id list (one id
# for D0/D1, up to five for D2) so each attack can be replayed with the same donor rule. Change recorded in
# reports\task_06_changes.md.
import json
import time

import numpy as np

from attack.feasibility import check, opening_need, paid_fee
from attack.search import candidates
from attack.state import clear_frame_cache
from attack2.rebuild2 import rebuild_rows, tx_vector

MAX_ITER = 30


def touched_edges(orig, s, G):
    # final versions of every new or changed transaction: edge rows and the donor ids used for its 182 features
    rows, donors = [], []
    for txId, tx in s.txs.items():
        o = orig.txs.get(txId)
        if o is not None and (tx is o or tx.same_as(o)):
            continue
        status = 'new' if tx.kind == 'new' else ('changed' if tx.changed else 'relabelled')
        for d, side in (('in', tx.ins), ('out', tx.outs)):
            for k, v in side.items():
                rows.append((txId, k, d, int(v), tx.block, tx.step, tx.other, status))
        _, ids, used, exact = tx_vector(G, s, tx)
        donors.append((txId, status, int(ids[0]) if used else -1, bool(exact) if used else True,
                       json.dumps([int(x) for x in ids]) if used else json.dumps([])))
    return rows, donors


def attack_row(G, model, a, t, K, B_sat, reserve=None):
    from attack.local_rebuild import extract_state
    clear_frame_cache()
    t0 = time.time()
    s0 = extract_state(G, a, t)
    open_a = opening_need(s0)
    x0 = rebuild_rows(G, [(s0, [a])])
    score0 = float(model.score(x0)[0])
    thr = model.threshold
    res = {'address': a, 'step': int(t), 'model': model.name, 'K': K, 'B_sat': B_sat, 'threshold': thr,
           'score_initial': score0, 'flagged_initial': score0 >= thr}
    cur, obj, n_q = s0, score0, 1
    history = [{'iter': 0, 'op': None, 'max_score': score0, 'score_a': score0}]
    stop = 'not flagged' if score0 < thr else None
    rows_cur = x0
    paid = 0
    while stop is None:
        if len(history) > MAX_ITER:
            stop = 'max iterations'
            break
        cands = []
        for name, params, st in candidates(cur, G.fees):
            if st.n_new_tx > K or st.extra_fee > B_sat:
                continue
            if check(s0, st, K, B_sat, opening_a=open_a, reserve=reserve):
                continue
            cands.append((name, params, st, paid_fee(s0, st)))
        if not cands:
            stop = 'no feasible candidate'
            break
        items = [(st, st.attackers) for _, _, st, _ in cands]
        X = rebuild_rows(G, items)
        sc = model.score(X)
        n_q += len(X)
        best, best_key, k = None, None, 0
        for j, (name, params, st, pf) in enumerate(cands):
            n = len(st.attackers)
            m = float(sc[k:k + n].max())
            key = (m, pf, st.n_new_tx, j)
            if best_key is None or key < best_key:
                best_key, best = key, (j, k, n)
            k += n
        j, k, n = best
        if best_key[0] >= obj:
            stop = 'no improvement'
            break
        name, params, st, paid = cands[j]
        cur, obj = st, best_key[0]
        rows_cur = X[k:k + n]
        history.append({'iter': len(history), 'op': name, 'params': params, 'max_score': obj,
                        'score_a': float(sc[k]), 'n_candidates': len(cands), 'extra_fee_sat': paid,
                        'n_new_tx': st.n_new_tx})
        if obj < thr:
            stop = 'success'
    res.update({'success': stop == 'success', 'stop': stop, 'iterations': len(history) - 1,
                'score_final_max': obj, 'score_final_a': float(model.score(rows_cur[:1])[0]),
                'n_new_tx': cur.n_new_tx, 'extra_fee_sat': paid_fee(s0, cur), 'net_fee_change_sat': cur.extra_fee,
                'new_addresses': list(cur.new_addresses), 'reserve_sat': B_sat if reserve is None else reserve,
                'ops': [dict(op) for op in cur.ops], 'history': history, 'queries': n_q,
                'seconds': time.time() - t0, 'opening_a_sat': open_a})
    edges, donors = touched_edges(s0, cur, G)
    res['edges'], res['donors'] = edges, donors
    res['row_initial'] = x0[0]
    res['rows_final'] = rows_cur
    return res

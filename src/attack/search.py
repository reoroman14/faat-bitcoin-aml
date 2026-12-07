# -*- coding: utf-8 -*-
# Greedy query attack (white-box query access to the model's score).
#
# attack_row(G, model, a, t, K, B_sat) starts from the original local edges of (a, t). At every iteration it builds
# every candidate change (every operation A1-A6 with the small parameter sets below) on the current edges, keeps only
# candidates that pass src\attack\feasibility.check (budget included), recomputes the step-t rows of a and of every
# new attacker address of each candidate (src\attack\local_rebuild.rebuild_rows, one batch per iteration), scores them
# and applies the candidate with the lowest maximum score over these rows (ties: lower extra fee paid, then fewer new
# transactions, then candidate order). reserve: a's fee reserve for the funding check (None = the budget B; 0 = the
# strict variant without reserve). It stops at success (every row strictly below the model's threshold), when no
# feasible candidate lowers the maximum score, when no feasible candidate is left (budget used), or after MAX_ITER
# iterations. Deterministic: no random choice is made.
#
# Candidate parameters (a's step-t transactions are ranked by a's amount in them, largest first; ties by txId):
#   A1 receive: the 3 largest transactions in which a receives from other parties
#   A1 spend:   the 3 largest original transactions in which a spends
#   A2:         the 3 transactions with a as input that have the largest attacker output; that output; m = 2, 3, 4
#   A3:         the 3 largest (transaction, counterpart) payments of a to other parties in original transactions
#   A4:         amount 0.0001, 0.001, 0.01 BTC; m = 1 at the first and at the last block of a's step-t
#               transactions, m = 2 at the first block
#   A5:         the 3 transactions with a as input and an attacker output, fee at p10, p50, p90
#   A6:         every new transaction (the 10 most recent), to the first, middle and last block of step t
import time

import numpy as np

from attack import operations as O
from attack.feasibility import check, opening_need, paid_fee
from attack.local_rebuild import rebuild_rows, tx_vector_source
from attack.state import clear_frame_cache

MAX_ITER = 30
A4_AMOUNTS = (10_000, 100_000, 1_000_000)


def candidates(s, fees):
    a, t = s.a, s.t
    att = set(s.attackers)
    lo, hi = s.block_range
    step = [tx for tx in s.txs.values() if tx.step == t]
    out = []

    def add(name, params, res):
        if res is not None:
            out.append((name, params, res[0]))

    recv = sorted([tx for tx in step if tx.kind == 'orig' and a in tx.outs and a not in tx.ins],
                  key=lambda tx: (-tx.outs[a], tx.txId))[:3]
    for tx in recv:
        add('A1', {'variant': 'receive', 'tx': tx.txId}, O.a1_receive_hop(s, fees, tx.txId))
    spend = sorted([tx for tx in step if tx.kind == 'orig' and a in tx.ins], key=lambda tx: (-tx.ins[a], tx.txId))
    for tx in spend[:3]:
        add('A1', {'variant': 'spend', 'tx': tx.txId}, O.a1_spend_hop(s, fees, tx.txId))
    with_own = []
    for tx in step:
        if a in tx.ins:
            own = [k for k in tx.outs if k in att]
            if own:
                o = max(own, key=lambda k: (tx.outs[k], k))
                with_own.append((tx, o))
    with_own.sort(key=lambda p: (-p[0].outs[p[1]], p[0].txId))
    for tx, o in with_own[:3]:
        for m in (2, 3, 4):
            add('A2', {'tx': tx.txId, 'output': o, 'm': m}, O.a2_split(s, fees, tx.txId, o, m))
    pays = sorted([(tx, c) for tx in spend for c in tx.outs if c not in att],
                  key=lambda p: (-p[0].outs[p[1]], p[0].txId, p[1]))[:3]
    for tx, c in pays:
        add('A3', {'tx': tx.txId, 'counterpart': c}, O.a3_hop(s, fees, tx.txId, c))
    a_blocks = [tx.block for tx in step if tx.kind == 'orig' and (a in tx.ins or a in tx.outs)]
    if not a_blocks:
        a_blocks = [lo]
    b_first, b_last = min(a_blocks), max(a_blocks)
    for v in A4_AMOUNTS:
        add('A4', {'amount_sat': v, 'm': 1, 'block': b_first}, O.a4_decoy(s, fees, v, 1, b_first))
        if b_last != b_first:
            add('A4', {'amount_sat': v, 'm': 1, 'block': b_last}, O.a4_decoy(s, fees, v, 1, b_last))
        add('A4', {'amount_sat': v, 'm': 2, 'block': b_first}, O.a4_decoy(s, fees, v, 2, b_first))
    for tx, o in with_own[:3]:
        for p in ('p10', 'p50', 'p90'):
            add('A5', {'tx': tx.txId, 'percentile': p}, O.a5_fee(s, fees, tx.txId, p))
    mid = (lo + hi) // 2
    for txId in s.new_txs[::-1][:10]:
        for b in (lo, mid, hi):
            add('A6', {'tx': txId, 'block': b}, O.a6_move(s, fees, txId, b))
    return out


def touched_edges(orig, s, G):
    # final versions of every new or changed transaction: edge rows and the donor used for its 182 features
    rows, donors = [], []
    for txId, tx in s.txs.items():
        o = orig.txs.get(txId)
        if o is not None and (tx is o or tx.same_as(o)):
            continue
        status = 'new' if tx.kind == 'new' else ('changed' if tx.changed else 'relabelled')
        for d, side in (('in', tx.ins), ('out', tx.outs)):
            for k, v in side.items():
                rows.append((txId, k, d, int(v), tx.block, tx.step, tx.other, status))
        src, used, exact = tx_vector_source(G, s, tx)
        donors.append((txId, status, int(src) if used else -1, bool(exact) if used else True))
    return rows, donors


def attack_row(G, model, a, t, K, B_sat, reserve=None):
    clear_frame_cache()
    t0 = time.time()
    s0 = G_extract(G, a, t)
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
        for j, (name, params, st, paid) in enumerate(cands):
            n = len(st.attackers)
            m = float(sc[k:k + n].max())
            key = (m, paid, st.n_new_tx, j)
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


def G_extract(G, a, t):
    from attack.local_rebuild import extract_state
    return extract_state(G, a, t)

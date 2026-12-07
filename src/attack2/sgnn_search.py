# -*- coding: utf-8 -*-
# Task 6, step 6: the task-5 greedy query attack (same candidate operations A1-A6, the same feasibility checker and
# the same budgets) with SGNN's score as the objective, D1 donors.
#
# Scoring a candidate: the candidate's step-t graph is built from the base step-t graph (src\attack2\sgnn_rescore)
# with the candidate's touched/new transactions and new addresses; the 237 features of the attacked address a and of
# every new attacker address are recomputed (src\attack2\rebuild2, D1 donor), and a new/changed transaction node takes
# its D1 donor's raw Elliptic features. Counterpart address features are held at base values (same choice as the
# transfer; it is stated and bounded in the report). SGNN scores the full step graph and the scores of a and the new
# addresses are read back. Deterministic. Stops at success (every target < 0.5), no improvement, no feasible
# candidate, or MAX_ITER iterations.
import json
import time

import numpy as np

from attack.feasibility import check, opening_need, paid_fee
from attack.local_rebuild import extract_state
from attack.search import candidates
from attack.state import clear_frame_cache, NEW_TX_BASE
from attack2.rebuild2 import rebuild_rows, tx_vector
from attack2.sgnn_rescore import apply_and_score

MAX_ITER = 30
THR = 0.5


def _delta_for_state(G, base, s0, state, attacker_rows):
    # attacker_rows: (len(attackers), 237) in attacker order [a] + new_addresses
    attackers = state.attackers
    addr_feat = {attackers[k]: attacker_rows[k] for k in range(len(attackers))}
    orig, new = [], []
    for txId, tx in state.txs.items():
        o = s0.txs.get(txId)
        if o is not None and (tx is o or tx.same_as(o)):
            continue
        _, ids, used, _ = tx_vector(G, state, tx)
        # transaction NODE feature = donor's RAW Elliptic features (base.Xtx), or own for relabelled/unchanged
        if used:
            nodes = G_base_tx_nodes(base, ids)
            vec = base.Xtx[nodes].mean(axis=0) if len(nodes) > 1 else base.Xtx[nodes[0]]
        else:
            vec = base.Xtx[base.tx_pos[int(txId)]]
        ins = {k: int(v) for k, v in tx.ins.items()}
        outs = {k: int(v) for k, v in tx.outs.items()}
        if tx.kind == 'new':
            new.append((vec, ins, outs))
        else:
            orig.append((int(txId), vec, ins, outs))
    return {'orig': orig, 'new': new, 'new_addrs': list(state.new_addresses), 'addr_feat': addr_feat,
            'targets': list(attackers)}


def G_base_tx_nodes(base, ids):
    return [base.tx_pos[int(i)] for i in ids]


def attack_row_sgnn(G, base, model, device, a, t, K, B_sat, reserve=None):
    clear_frame_cache()
    t0 = time.time()
    s0 = extract_state(G, a, t)
    open_a = opening_need(s0)
    sc0 = _score_one(G, base, model, device, s0, s0)
    score0 = sc0[a]
    res = {'address': a, 'step': int(t), 'model': 'SGNN', 'K': K, 'B_sat': B_sat, 'threshold': THR,
           'score_initial': score0, 'flagged_initial': score0 >= THR}
    cur, obj, n_q = s0, score0, 1
    history = [{'iter': 0, 'op': None, 'max_score': score0, 'score_a': score0}]
    stop = 'not flagged' if score0 < THR else None
    rows_cur_scores = sc0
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
        states = [st for _, _, st, _ in cands]
        sclist = _score_all(G, base, model, device, s0, states)
        n_q += len(states)
        best, best_key = None, None
        for j, (name, params, st, pf) in enumerate(cands):
            mx = max(sclist[j].values())
            key = (mx, pf, st.n_new_tx, j)
            if best_key is None or key < best_key:
                best_key, best = key, j
        if best_key[0] >= obj:
            stop = 'no improvement'
            break
        j = best
        name, params, st, paid = cands[j]
        cur, obj = st, best_key[0]
        rows_cur_scores = sclist[j]
        history.append({'iter': len(history), 'op': name, 'params': params, 'max_score': obj,
                        'score_a': float(sclist[j][a]), 'n_candidates': len(cands), 'extra_fee_sat': paid,
                        'n_new_tx': st.n_new_tx})
        if obj < THR:
            stop = 'success'
    res.update({'success': stop == 'success', 'stop': stop, 'iterations': len(history) - 1,
                'score_final_max': obj, 'score_final_a': float(rows_cur_scores[a]),
                'n_new_tx': cur.n_new_tx, 'extra_fee_sat': paid_fee(s0, cur), 'net_fee_change_sat': cur.extra_fee,
                'new_addresses': list(cur.new_addresses), 'reserve_sat': B_sat if reserve is None else reserve,
                'ops': [dict(op) for op in cur.ops], 'history': history, 'queries': n_q,
                'seconds': time.time() - t0, 'opening_a_sat': open_a})
    edges, donors = _touched(G, s0, cur)
    res['edges'], res['donors'] = edges, donors
    # final attacker 237-rows (for saving and the replay check): a then the new addresses
    res['row_initial'] = rebuild_rows(G, [(s0, [a])])[0]
    res['rows_final'] = rebuild_rows(G, [(cur, cur.attackers)])
    return res


def _score_one(G, base, model, device, s0, state):
    X = rebuild_rows(G, [(state, state.attackers)])
    delta = _delta_for_state(G, base, s0, state, X)
    return apply_and_score(model, device, base, [delta])[0]


def _score_all(G, base, model, device, s0, states):
    items = [(st, st.attackers) for st in states]
    X = rebuild_rows(G, items)
    off = 0
    scores = []
    for st in states:
        n = len(st.attackers)
        rows = X[off:off + n]
        off += n
        delta = _delta_for_state(G, base, s0, st, rows)
        scores.append(apply_and_score(model, device, base, [delta])[0])
    return scores


def _touched(G, s0, s):
    rows, donors = [], []
    for txId, tx in s.txs.items():
        o = s0.txs.get(txId)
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

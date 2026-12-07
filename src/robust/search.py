# -*- coding: utf-8 -*-
# Task 8: score-minimising attack strategies on top of the task-5 attacker (D1 donors, operations A1-A6 with the
# task-5 candidate parameters, feasibility checker C1-C11, fee reserve = B, budgets K and B).
#
# Candidate generation (src\attack\search.candidates), the feasibility checker (src\attack\feasibility.check), the
# paid-fee rule and the scorers (src\rse\rse_model: margin = score - threshold of every attacker address) are imported
# unchanged. The objective of every strategy is the MAXIMUM score over the attacked address and every new attacker
# address ("max score"); candidates are ranked by (max margin, extra fee paid, new transactions, candidate order), the
# task-5/7 ranking. None of the strategies stops at the model's threshold: each records the lowest max score it
# reaches, so success at any threshold t is "lowest max score < t" and one run serves every operating point.
#
#   S1 greedy_min: the task-5/7 greedy (apply the best single feasible change while it lowers the max score), but it
#      does not stop at success: it stops when no feasible change lowers the max score, when no feasible change is
#      left (budget used), or after MAX_ITER = 30 applied changes (task-5 cap). Its path is the task-7 greedy path up
#      to the point where that run stopped, so at the model's own threshold it succeeds whenever task 7 did.
#   S2 beam: keep the W best partial plans (sequences of feasible changes) at every depth; expand each with every
#      feasible change; rank the expansions by the max score after the plan (the plans need not lower the score);
#      continue until no feasible expansion is left (budget used), until the best max score seen has not improved
#      for PATIENCE consecutive depths, or until MAX_DEPTH. The result is the plan with the lowest max score seen at
#      any depth. Duplicate states (the same transactions up to the names of new attacker addresses / new transaction
#      ids, e.g. the same changes applied in another order) are expanded once (state_key).
#   S3 restarts: N_RESTARTS times: apply 1 or 2 (equal probability) uniformly random feasible changes, then run S1
#      from there; keep the restart with the lowest max score. The random generator of an attack is
#      numpy RandomState([seed, step, crc32(address)]) with seed = 1, so results do not depend on worker order.
#   floor (optional, S2 and S3 only): stop as soon as the max score is below `floor` = the lowest threshold studied for
#      the model (its own and its three equal-FPR thresholds). Lowering the score further cannot change success at any
#      studied threshold, so every success / recall result is the same as without the floor; only the lowest-score
#      value below the floor and the cost of the extra lowering are not recorded. S3 also skips the remaining
#      restarts once one restart is below the floor (it is already the best at every studied threshold).
import time
import zlib

import numpy as np

from attack.feasibility import check, opening_need, paid_fee
from attack.local_rebuild import extract_state
from attack.search import candidates
from attack.state import clear_frame_cache
from attack2.search2 import touched_edges

MAX_ITER = 30


class Ev:
    # evaluation of one state: max margin (ranking key), max score, per-target details of the scorer
    __slots__ = ('margin', 'score', 'det', 'margin_a')

    def __init__(self, m, det, a):
        self.margin = float(max(m.values()))
        self.score = float(np.max(det['score']))
        self.margin_a = float(m[a])
        self.det = det


def evaluate(G, scorer, s0, states):
    if not states:
        return []
    return [Ev(m, det, s0.a) for m, det in scorer.score(G, s0, states)]


def feasible(s0, cur, K, B_sat, open_a, fees):
    # every feasible single change of `cur` within the budget: (name, params, state, extra fee paid)
    out = []
    for name, params, st in candidates(cur, fees):
        if st.n_new_tx > K or st.extra_fee > B_sat:
            continue
        if check(s0, st, K, B_sat, opening_a=open_a, reserve=None):
            continue
        out.append((name, params, st, paid_fee(s0, st)))
    return out


def state_key(s0, st):
    # canonical description of a state: changed original transactions (by txId) and new transactions (as a sorted
    # multiset), with every new attacker address replaced by the sorted list of (direction, value) of its edges
    new = set(st.new_addresses)
    prof = {k: [] for k in new}
    step_txs = [tx for tx in st.txs.values() if tx.step == st.t]
    for tx in step_txs:
        for k, v in tx.ins.items():
            if k in new:
                prof[k].append(('i', v))
        for k, v in tx.outs.items():
            if k in new:
                prof[k].append(('o', v))
    ab = {k: ('N',) + tuple(sorted(p)) for k, p in prof.items()}

    def side(d):
        return tuple(sorted((ab.get(k, (k,)), v) for k, v in d.items()))

    orig, newtx = [], []
    for txId, tx in st.txs.items():
        if tx.kind == 'new':
            newtx.append((tx.block, side(tx.ins), side(tx.outs)))
        else:
            o = s0.txs.get(txId)
            if o is not None and tx is not o and not tx.same_as(o):
                orig.append((txId, tx.block, side(tx.ins), side(tx.outs)))
    return tuple(sorted(orig)), tuple(sorted(newtx))


def greedy_min(G, scorer, s0, open_a, K, B_sat, cur, ev, fees, max_iter=MAX_ITER, floor=None):
    # S1 from state `cur` (evaluated as ev); returns (state, ev, history, queries, stop)
    hist, n_q = [], 0
    while True:
        if floor is not None and ev.score < floor:
            return cur, ev, hist, n_q, 'below floor'
        if len(hist) >= max_iter:
            return cur, ev, hist, n_q, 'max iterations'
        cands = feasible(s0, cur, K, B_sat, open_a, fees)
        if not cands:
            return cur, ev, hist, n_q, 'no feasible candidate'
        evs = evaluate(G, scorer, s0, [st for _, _, st, _ in cands])
        n_q += len(cands)
        j = min(range(len(cands)), key=lambda i: (evs[i].margin, cands[i][3], cands[i][2].n_new_tx, i))
        if evs[j].margin >= ev.margin:
            return cur, ev, hist, n_q, 'no improvement'
        name, params, st, paid = cands[j]
        cur, ev = st, evs[j]
        hist.append({'op': name, 'params': params, 'max_score': ev.score, 'max_margin': ev.margin,
                     'margin_a': ev.margin_a, 'n_candidates': len(cands), 'extra_fee_sat': paid,
                     'n_new_tx': st.n_new_tx})


def beam(G, scorer, s0, open_a, K, B_sat, ev0, fees, width, patience, max_depth, floor=None):
    # S2; returns (state, ev, history, queries, stop)
    plans = [(s0, ev0)]
    best_st, best_ev = s0, ev0
    seen = {state_key(s0, s0)}
    hist, n_q, since, stop = [], 0, 0, 'max depth'
    for depth in range(1, max_depth + 1):
        exp = []
        for st_p, _ in plans:
            for name, params, st, pf in feasible(s0, st_p, K, B_sat, open_a, fees):
                k = state_key(s0, st)
                if k in seen:
                    continue
                seen.add(k)
                exp.append((st, pf))
        if not exp:
            stop = 'no feasible expansion'
            break
        evs = evaluate(G, scorer, s0, [st for st, _ in exp])
        n_q += len(exp)
        order = sorted(range(len(exp)), key=lambda i: (evs[i].margin, exp[i][1], exp[i][0].n_new_tx, i))[:width]
        plans = [(exp[i][0], evs[i]) for i in order]
        top_st, top_ev = plans[0]
        improved = top_ev.margin < best_ev.margin
        if improved:
            best_st, best_ev, since = top_st, top_ev, 0
        else:
            since += 1
        hist.append({'depth': depth, 'expansions': len(exp), 'beam_max_scores': [e.score for _, e in plans],
                     'best_ops': [op['op'] for op in top_st.ops], 'improved': improved,
                     'best_so_far': best_ev.score})
        if floor is not None and best_ev.score < floor:
            stop = 'below floor'
            break
        if since >= patience:
            stop = 'patience'
            break
    return best_st, best_ev, hist, n_q, stop


def restarts(G, scorer, s0, open_a, K, B_sat, ev0, fees, rng, n_restarts, floor=None):
    # S3; returns (state, ev, history, queries, stop)
    best = None
    hist, n_q = [], 0
    for r in range(n_restarts):
        n_pre = int(rng.randint(1, 3))
        cur, pre = s0, []
        for _ in range(n_pre):
            cands = feasible(s0, cur, K, B_sat, open_a, fees)
            if not cands:
                break
            j = int(rng.randint(len(cands)))
            pre.append({'op': cands[j][0], 'params': cands[j][1], 'n_candidates': len(cands)})
            cur = cands[j][2]
        if cur is s0:
            ev = ev0
        else:
            ev = evaluate(G, scorer, s0, [cur])[0]
            n_q += 1
        pre_score = ev.score
        st, ev, h, q, stop = greedy_min(G, scorer, s0, open_a, K, B_sat, cur, ev, fees, floor=floor)
        n_q += q
        hist.append({'restart': r, 'prefix': pre, 'prefix_max_score': pre_score, 'greedy': h, 'stop': stop,
                     'final_max_score': ev.score})
        if best is None or (ev.margin, paid_fee(s0, st), st.n_new_tx) < (best[1].margin, paid_fee(s0, best[0]),
                                                                          best[0].n_new_tx):
            best = (st, ev, stop, r)
        if floor is not None and best[1].score < floor:
            break
    return best[0], best[1], hist, n_q, f'restart {best[3]}: {best[2]}'


def attack_row(G, scorer, a, t, K, B_sat, strategy, width=8, patience=4, max_depth=30, n_restarts=5, seed=1,
               floor=None):
    clear_frame_cache()
    t0 = time.time()
    s0 = extract_state(G, a, t)
    open_a = opening_need(s0)
    ev0 = evaluate(G, scorer, s0, [s0])[0]
    thr = scorer.threshold
    fees = G.fees
    if strategy == 'S1':
        st, ev, hist, n_q, stop = greedy_min(G, scorer, s0, open_a, K, B_sat, s0, ev0, fees)
        params = {}
    elif strategy == 'S2':
        st, ev, hist, n_q, stop = beam(G, scorer, s0, open_a, K, B_sat, ev0, fees, width, patience, max_depth, floor)
        params = {'width': width, 'patience': patience, 'max_depth': max_depth, 'floor': floor}
    elif strategy == 'S3':
        rng = np.random.RandomState([seed, int(t), zlib.crc32(a.encode('utf-8'))])
        st, ev, hist, n_q, stop = restarts(G, scorer, s0, open_a, K, B_sat, ev0, fees, rng, n_restarts, floor)
        params = {'restarts': n_restarts, 'seed': seed, 'floor': floor}
    else:
        raise ValueError(strategy)
    n_q += 1
    res = {'address': a, 'step': int(t), 'model': scorer.name, 'strategy': strategy, 'K': K, 'B_sat': B_sat,
           'threshold': thr, 'score_initial': ev0.score, 'margin_initial': ev0.margin,
           'flagged_initial': ev0.margin >= 0,
           # the lowest max score reached = max score of the returned state; success at the own threshold
           'score_min': ev.score, 'margin_min': ev.margin, 'success': ev.margin < 0, 'stop': stop,
           'iterations': len(st.ops), 'score_final_max': ev.score, 'margin_final_max': ev.margin,
           'score_final_a': float(ev.det['score'][0]), 'n_new_tx': st.n_new_tx, 'extra_fee_sat': paid_fee(s0, st),
           'net_fee_change_sat': st.extra_fee, 'new_addresses': list(st.new_addresses), 'reserve_sat': B_sat,
           'ops': [dict(op) for op in st.ops], 'history': hist, 'queries': n_q, 'seconds': time.time() - t0,
           'opening_a_sat': open_a, 'search_params': params}
    edges, donors = touched_edges(s0, st, G)
    res['edges'], res['donors'] = edges, donors
    res['row_initial'] = ev0.det['rows'][0]
    res['rows_final'] = ev.det['rows']
    res['comp_final'] = {k: ev.det.get(k) for k in ('sgnn_prob', 'emb', 'v3')}
    res['comp_initial'] = {k: ev0.det.get(k) for k in ('sgnn_prob', 'emb', 'v3')}
    res['scores_final'] = np.asarray(ev.det['score'], dtype=np.float64)
    return res

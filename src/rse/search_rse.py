# -*- coding: utf-8 -*-
# Task 7: the task-5 greedy query attack with a pluggable objective (src\rse\rse_model scorers), D1 donors.
#
# Copy of the loop of src\attack2\search2.attack_row / src\attack2\sgnn_search.attack_row_sgnn (task 6), with ONE
# change: candidates are ranked by the scorer's MARGIN (score - threshold) instead of the raw score, and success is
# "every margin < 0". For a single model this is the same ordering and the same stopping rule as task 5 (the margin
# is the score shifted by a constant). Candidate generation (src\attack\search.candidates), the feasibility checker
# (src\attack\feasibility.check), the budgets, the fee reserve (= B), the 30-iteration cap and the tie-breaking
# (lower maximum margin, then lower fee paid, then fewer new transactions, then candidate order) are unchanged and
# imported, not copied. Deterministic. Recorded in reports\task_07_changes.md.
# At the end the per-target components of the final state (237-feature rows, SGNN probability and embedding, V3
# max/mean, model score) are returned so the final attacked rows can be added to the augmentation data; for a scorer
# that does not compute SGNN/V3 itself (TreeScorer) they are computed by final_components().
import time

import numpy as np

from attack.feasibility import check, opening_need, paid_fee
from attack.local_rebuild import extract_state
from attack.search import candidates
from attack.state import clear_frame_cache
from attack2.search2 import touched_edges

MAX_ITER = 30


def final_components(G, sgnn, v3, s0, state, rows):
    # SGNN probability/embedding and V3 max/mean of the attacker addresses of `state` (rows = their 237 rows)
    from rse.rse_model import _sgnn_for_states
    from rse.views import v3_rows_for_state
    out = {'v3': v3_rows_for_state(G, v3, state, state.attackers)}
    if sgnn is not None:
        sg = _sgnn_for_states(G, sgnn, s0, [state], [rows])[0]
        out['sgnn_prob'] = np.array([sg[a][0] for a in state.attackers])
        out['emb'] = np.vstack([sg[a][1] for a in state.attackers])
    return out


def attack_row(G, scorer, a, t, K, B_sat, reserve=None, sgnn=None, v3=None):
    clear_frame_cache()
    t0 = time.time()
    s0 = extract_state(G, a, t)
    open_a = opening_need(s0)
    m0, det0 = scorer.score(G, s0, [s0])[0]
    marg0 = m0[a]
    thr = scorer.threshold
    res = {'address': a, 'step': int(t), 'model': scorer.name, 'K': K, 'B_sat': B_sat, 'threshold': thr,
           'score_initial': float(det0['score'][0]), 'margin_initial': marg0, 'flagged_initial': marg0 >= 0}
    cur, obj, det_cur, n_q = s0, marg0, det0, 1
    history = [{'iter': 0, 'op': None, 'max_margin': marg0}]
    stop = 'not flagged' if marg0 < 0 else None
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
        res_c = scorer.score(G, s0, [st for _, _, st, _ in cands])
        n_q += len(cands)
        best, best_key = None, None
        for j, (name, params, st, pf) in enumerate(cands):
            key = (max(res_c[j][0].values()), pf, st.n_new_tx, j)
            if best_key is None or key < best_key:
                best_key, best = key, j
        if best_key[0] >= obj:
            stop = 'no improvement'
            break
        name, params, st, paid = cands[best]
        cur, obj, det_cur = st, best_key[0], res_c[best][1]
        history.append({'iter': len(history), 'op': name, 'params': params, 'max_margin': obj,
                        'margin_a': float(res_c[best][0][a]), 'n_candidates': len(cands), 'extra_fee_sat': paid,
                        'n_new_tx': st.n_new_tx})
        if obj < 0:
            stop = 'success'
    res.update({'success': stop == 'success', 'stop': stop, 'iterations': len(history) - 1,
                'margin_final_max': obj, 'score_final_max': float(np.max(det_cur['score'])),
                'score_final_a': float(det_cur['score'][0]),
                'n_new_tx': cur.n_new_tx, 'extra_fee_sat': paid_fee(s0, cur), 'net_fee_change_sat': cur.extra_fee,
                'new_addresses': list(cur.new_addresses), 'reserve_sat': B_sat if reserve is None else reserve,
                'ops': [dict(op) for op in cur.ops], 'history': history, 'queries': n_q,
                'seconds': time.time() - t0, 'opening_a_sat': open_a})
    edges, donors = touched_edges(s0, cur, G)
    res['edges'], res['donors'] = edges, donors
    res['row_initial'] = det0['rows'][0]
    res['rows_final'] = det_cur['rows']
    # per-target components of the final state (and of the initial row of a)
    comp = {k: det_cur.get(k) for k in ('sgnn_prob', 'emb', 'v3')}
    comp0 = {k: det0.get(k) for k in ('sgnn_prob', 'emb', 'v3')}
    if comp['v3'] is None and v3 is not None:
        comp = final_components(G, sgnn, v3, s0, cur, det_cur['rows'])
        comp0 = final_components(G, sgnn, v3, s0, s0, det0['rows'])
    res['comp_final'] = comp
    res['comp_initial'] = comp0
    res['scores_final'] = np.asarray(det_cur['score'], dtype=np.float64)
    return res

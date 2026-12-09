# -*- coding: utf-8 -*-
# Task 14: the three searches.
#   part 1: src\robust\search.attack_row, strategy S2, imported and unchanged (width 128, patience 16, at most 60 depths, floor stop)
#   part 2: beam_attr, a copy of src\robust\search.beam (width 32, patience 8, at most 40 depths, floor stop) with the extended
#           candidate generator (ops14.candidates_ext). At every depth the expansions are put in the order of their attribution =
#           the sum of the positive XGBoost contributions (clean row of the attacked address) of the features that the change alters
#           in the row of the attacked address; the model is asked in this order, 64 changes at a time, and the search stops as soon
#           as a score is below the floor. Ranking: (max margin, attribution order, fee, new transactions); the attribution decides
#           ties, which are common because the score of a tree model is piecewise constant.
#   part 3: beam_surr, a copy of beam with the extended generator that keeps, at every depth, the 32 best expansions by the true
#           score (task-8 ranking) and the 32 best of the others by the surrogate (patience 16, at most 60 depths, floor stop).
#           Surrogate rank: the first-order predicted surrogate logit of every attacker address that the parent plan already has,
#           g(x_p) + grad g(x_p) . (x_c - x_p), and the surrogate logit g(x_n) itself for an address the change creates (there is no
#           parent row); the largest of them, minus the surrogate logit of the clean row = the predicted change. Subtracting the
#           clean row makes plans with different parents comparable.
# In all three: the objective is the maximum true score over the attacked address and all new attacker addresses, success is decided by
# it alone, and the change has to pass src\attack\feasibility.check with K = 10 and B = 0.01 BTC.
import hashlib
import time

import numpy as np

import robust.search as RS
from attack.feasibility import check, opening_need, paid_fee
from attack.state import clear_frame_cache
from attack2.rebuild2 import rebuild_rows
from attack2.search2 import touched_edges
from ops14 import candidates_ext

PARAMS = {1: dict(width=128, patience=16, max_depth=60), 2: dict(width=32, patience=8, max_depth=40),
          3: dict(width=64, patience=16, max_depth=60)}
CHUNK = 256
ASK = 64


class ChunkScorer:
    # src\rse\rse_model.TreeScorer asked CHUNK states at a time (less memory; the same rows and scores), caches cleared in between
    def __init__(self, scorer):
        self.inner, self.model = scorer, scorer.model
        self.name, self.threshold = scorer.name, scorer.threshold

    def score(self, G, s0, states):
        out = []
        for i in range(0, len(states), CHUNK):
            out += self.inner.score(G, s0, states[i:i + CHUNK])
            if len(states) > CHUNK:
                clear_frame_cache()
        return out

    def rows(self, G, states):
        out = []
        for i in range(0, len(states), CHUNK):
            part = states[i:i + CHUNK]
            X = rebuild_rows(G, [(st, st.attackers) for st in part])
            k = 0
            for st in part:
                n = len(st.attackers)
                out.append(X[k:k + n])
                k += n
            if len(states) > CHUNK:
                clear_frame_cache()
        return out


def ev_of(scorer, rows, a):
    # src\robust\search.Ev of every state from its rows
    s = scorer.model.score(np.vstack(rows))
    out, k = [], 0
    for r in rows:
        x = s[k:k + len(r)]
        k += len(r)
        m = x - scorer.threshold
        out.append(RS.Ev({a: float(m[0]), **{i: float(v) for i, v in enumerate(m)}}, {'rows': r, 'score': x}, a))
    return out


def digest(key):
    # 16-byte hash of a state key (the keys themselves take up to 1 GB per attack)
    return hashlib.blake2b(repr(key).encode('utf-8'), digest_size=16).digest()


def expand(s0, plans, seen, K, B_sat, open_a, fees):
    # every new feasible expansion of the plans: (state, fee paid, parent index)
    exp = []
    for j, (st_p, _) in enumerate(plans):
        for _, _, st in candidates_ext(st_p, fees):
            if st.n_new_tx > K or st.extra_fee > B_sat:
                continue
            if check(s0, st, K, B_sat, opening_a=open_a, reserve=None):
                continue
            k = digest(RS.state_key(s0, st))
            if k in seen:
                continue
            seen.add(k)
            exp.append((st, paid_fee(s0, st), j))
    return exp


def beam_attr(G, scorer, s0, open_a, K, B_sat, ev0, fees, contrib, width, patience, max_depth, floor):
    plans = [(s0, ev0)]
    best_st, best_ev = s0, ev0
    seen = {digest(RS.state_key(s0, s0))}
    pos = np.maximum(contrib, 0)
    hist, n_q, since, stop = [], 0, 0, 'max depth'
    for depth in range(1, max_depth + 1):
        exp = expand(s0, plans, seen, K, B_sat, open_a, fees)
        if not exp:
            stop = 'no feasible expansion'
            break
        rows = scorer.rows(G, [e[0] for e in exp])
        attr = np.array([pos[~np.isclose(r[0], plans[e[2]][1].det['rows'][0], rtol=1e-12, atol=0, equal_nan=True)].sum()
                         for r, e in zip(rows, exp)])
        order = np.argsort(-attr, kind='stable')
        evs, below = [], False
        for i in range(0, len(order), ASK):
            evs += ev_of(scorer, [rows[j] for j in order[i:i + ASK]], s0.a)
            if floor is not None and min(e.score for e in evs[i:]) < floor:
                below = True
                break
        n_q += len(evs)
        asked = order[:len(evs)]
        rank = sorted(range(len(evs)), key=lambda i: (evs[i].margin, i, exp[asked[i]][1], exp[asked[i]][0].n_new_tx))[:width]
        plans = [(exp[asked[i]][0], evs[i]) for i in rank]
        top_st, top_ev = plans[0]
        improved = top_ev.margin < best_ev.margin
        if improved:
            best_st, best_ev, since = top_st, top_ev, 0
        else:
            since += 1
        hist.append({'depth': depth, 'expansions': len(exp), 'asked': len(evs), 'best': top_ev.score,
                     'best_position': int(rank[0]), 'best_so_far': best_ev.score, 'improved': improved})
        if below:
            stop = 'below floor'
            break
        if since >= patience:
            stop = 'patience'
            break
    return best_st, best_ev, hist, n_q, stop


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def predicted_logit(sur, st_p, rows_p, g_p, grad_p, z_p, st, rows):
    # first-order predicted surrogate logit of every attacker address of st (parent st_p); largest of them
    at_p = {x: i for i, x in enumerate(st_p.attackers)}
    z = sur.z(rows)
    out = []
    for i, x in enumerate(st.attackers):
        k = at_p.get(x)
        if k is None:
            out.append(float(sur.g(z[i:i + 1])[0]))
        else:
            out.append(float(g_p[k] + grad_p[k] @ (z[i] - z_p[k])))
    return max(out)


def beam_surr(G, scorer, s0, open_a, K, B_sat, ev0, fees, sur, width, patience, max_depth, floor):
    plans = [(s0, ev0)]
    best_st, best_ev = s0, ev0
    seen = {digest(RS.state_key(s0, s0))}
    g0 = float(sur.g(sur.z(ev0.det['rows'][:1]))[0])
    hist, n_q, since, stop = [], 0, 0, 'max depth'
    half = width // 2
    for depth in range(1, max_depth + 1):
        exp = expand(s0, plans, seen, K, B_sat, open_a, fees)
        if not exp:
            stop = 'no feasible expansion'
            break
        rows = scorer.rows(G, [e[0] for e in exp])
        evs = []
        for i in range(0, len(rows), CHUNK):
            evs += ev_of(scorer, rows[i:i + CHUNK], s0.a)
        n_q += len(evs)
        par = []
        for st_p, ev_p in plans:
            z_p = sur.z(ev_p.det['rows'])
            par.append((st_p, ev_p.det['rows']) + sur.g_grad(z_p) + (z_p,))
        pred = np.array([predicted_logit(sur, *par[e[2]], e[0], r) - g0 for e, r in zip(exp, rows)])
        idx = sorted(range(len(exp)), key=lambda i: (evs[i].margin, exp[i][1], exp[i][0].n_new_tx, i))
        keep = idx[:half]
        kept = set(keep)
        by_sur = sorted((i for i in range(len(exp)) if i not in kept), key=lambda i: (pred[i], exp[i][1], exp[i][0].n_new_tx, i))
        true_l = logit([e.score for e in evs])
        corr = float(np.corrcoef(pred, true_l)[0, 1]) if len(exp) > 2 and pred.std() > 0 and true_l.std() > 0 else None
        plans = [(exp[i][0], evs[i]) for i in keep + by_sur[:half]]
        for _, e in plans:      # own copies, so that the arrays of all candidates can be freed
            e.det = {'rows': e.det['rows'].copy(), 'score': e.det['score'].copy()}
        top_st, top_ev = plans[0]
        improved = top_ev.margin < best_ev.margin
        if improved:
            best_st, best_ev, since = top_st, top_ev, 0
        else:
            since += 1
        hist.append({'depth': depth, 'expansions': len(exp), 'asked': len(exp), 'best': top_ev.score, 'best_so_far': best_ev.score,
                     'improved': improved, 'corr_pred_true': corr,
                     'best_surrogate_rank': int((pred < pred[keep[0]]).sum())})
        if floor is not None and best_ev.score < floor:
            stop = 'below floor'
            break
        if since >= patience:
            stop = 'patience'
            break
    return best_st, best_ev, hist, n_q, stop


def attack_row(G, scorer, a, t, K, B_sat, part, floor, contrib=None, sur=None, **over):
    p = {**PARAMS[part], **over}
    if part == 1:
        RS.extract_state = lambda G_, a_, t_: G_.s0[(a_, int(t_))]      # starting states of slim.pkl
        return RS.attack_row(G, scorer, a, t, K, B_sat, 'S2', floor=floor, **p)
    # ---- copy of src\robust\search.attack_row
    clear_frame_cache()
    t0 = time.time()
    s0 = G.s0[(a, int(t))]
    open_a = opening_need(s0)
    ev0 = RS.evaluate(G, scorer, s0, [s0])[0]
    if part == 2:
        st, ev, hist, n_q, stop = beam_attr(G, scorer, s0, open_a, K, B_sat, ev0, G.fees, contrib, floor=floor, **p)
    else:
        st, ev, hist, n_q, stop = beam_surr(G, scorer, s0, open_a, K, B_sat, ev0, G.fees, sur, floor=floor, **p)
    n_q += 1
    res = {'address': a, 'step': int(t), 'model': scorer.name, 'strategy': {2: 'defence-aware', 3: 'surrogate-guided'}[part], 'K': K,
           'B_sat': B_sat, 'threshold': scorer.threshold, 'score_initial': ev0.score, 'margin_initial': ev0.margin,
           'flagged_initial': ev0.margin >= 0, 'score_min': ev.score, 'margin_min': ev.margin, 'success': ev.margin < 0, 'stop': stop,
           'iterations': len(st.ops), 'score_final_max': ev.score, 'margin_final_max': ev.margin,
           'score_final_a': float(ev.det['score'][0]), 'n_new_tx': st.n_new_tx, 'extra_fee_sat': paid_fee(s0, st),
           'net_fee_change_sat': st.extra_fee, 'new_addresses': list(st.new_addresses), 'reserve_sat': B_sat,
           'ops': [dict(op) for op in st.ops], 'history': hist, 'queries': n_q, 'seconds': time.time() - t0,
           'opening_a_sat': open_a, 'search_params': {**p, 'floor': floor}}
    res['edges'], res['donors'] = touched_edges(s0, st, G)
    res['row_initial'], res['rows_final'] = ev0.det['rows'][0], ev.det['rows']
    res['scores_final'] = np.asarray(ev.det['score'], dtype=np.float64)
    return res

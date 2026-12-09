# -*- coding: utf-8 -*-
# Task 10, step 5: the decision-only (hard-label) attacker S4.
#
# The attacker sees only "flagged" / "not flagged" for a submitted change (not flagged = the attacked address and every new
# attacker address are below the fixed threshold), never a score. With no score to follow, it draws random feasible
# operation sequences:
#   restart from the original transactions; add up to MAX_OPS = 10 operations one after the other; for each operation draw
#   the operation type uniformly among the types (A1-A6) that still have an untried candidate, then one candidate of that
#   type uniformly (the task-5 candidates, src\attack\search.candidates); a candidate outside the budget or rejected by the
#   task-5 checker (src\attack\feasibility.check, fee reserve = B) is dropped and another is drawn; if none is left the
#   sequence ends. After EVERY added operation the decision is asked once (the prefix is itself a sequence of at most 10
#   operations), unless the same change (src\robust\search.state_key) was already asked, which costs nothing. The search
#   stops at the first change that is not flagged, or after Q decisions.
# The sequence of changes of an address comes from numpy RandomState([1, step, crc32(address), 4]) and does not depend on
# the model or the threshold: the answers so far are all "flagged" whenever the attacker goes on. So ONE stream of up to
# Q_MAX = 1,000 changes serves every model and every threshold, and the result for Q = 200 is read from the same stream.
import zlib

import numpy as np

from attack.feasibility import check, opening_need
from attack.local_rebuild import extract_state
from attack.search import candidates
from attack.state import clear_frame_cache
from robust.search import state_key

MAX_OPS = 10
Q_MAX = 1000
# stop the stream after this many restarts in a row without a change that was not asked before
MAX_STALE = 100


def stream(s0, open_a, K, B_sat, fees, rng):
    # yields distinct feasible states in the order in which the attacker asks them
    seen = {state_key(s0, s0)}
    stale = 0
    while stale < MAX_STALE:
        cur, new = s0, False
        for _ in range(MAX_OPS):
            pool = {}
            for name, _, st in candidates(cur, fees):
                if st.n_new_tx <= K and st.extra_fee <= B_sat:
                    pool.setdefault(name, []).append(st)
            nxt = None
            while pool:
                name = sorted(pool)[int(rng.randint(len(pool)))]
                st = pool[name].pop(int(rng.randint(len(pool[name]))))
                if not pool[name]:
                    del pool[name]
                if not check(s0, st, K, B_sat, opening_a=open_a, reserve=None):
                    nxt = st
                    break
            if nxt is None:
                break
            cur = nxt
            k = state_key(s0, cur)
            if k not in seen:
                seen.add(k)
                new = True
                yield cur
        stale = 0 if new else stale + 1


class JointScorer:
    # max score of every state for several models at once; the parts shared by the models (237-feature rows, SGNN on the
    # rebuilt step graph, V3) are computed once per state with the functions of the task-7 scorers (src\rse\rse_model),
    # so each model's score is the one its own scorer gives (checked in the pilot)
    def __init__(self, G, v3, specs):
        # specs: {label: spec}
        from review.models import make_scorer
        self.G, self.v3, self.specs = G, v3, specs
        self.sc = {}
        sgnn = None
        for lab, spec in specs.items():
            if spec == 'sgnn' or spec.startswith('rse'):
                from rse import rse_model as RM
                from robust.models import load_rse_spec
                if sgnn is None:
                    from rse.sgnn_fast import FastSGNN
                    sgnn = FastSGNN(max_steps=6)
                self.sc[lab] = RM.SGNNScorer(sgnn) if spec == 'sgnn' else RM.RSEScorer(load_rse_spec(spec), sgnn, v3)
            else:
                self.sc[lab] = make_scorer(spec, G, v3)
        self.sgnn = sgnn

    def score(self, s0, states, active):
        # {label: array of max scores} for the active labels
        from attack2.rebuild2 import rebuild_rows
        from rse.rse_model import _sgnn_for_states, _split_rows
        from rse.views import v3_rows_for_state
        X = rebuild_rows(self.G, [(st, st.attackers) for st in states])
        Xs = _split_rows(X, states)
        idx = np.repeat(np.arange(len(states)), [len(x) for x in Xs])

        def mx(s):
            o = np.full(len(states), -np.inf)
            np.maximum.at(o, idx, np.asarray(s, dtype=np.float64))
            return o

        out, sg, v3 = {}, None, None
        for lab in active:
            spec, sc = self.specs[lab], self.sc[lab]
            if spec == 'sgnn' or spec.startswith('rse'):
                if sg is None:
                    r = _sgnn_for_states(self.G, self.sgnn, s0, states, Xs)
                    sg = (np.array([r[j][a][0] for j, st in enumerate(states) for a in st.attackers]),
                          np.vstack([r[j][a][1] for j, st in enumerate(states) for a in st.attackers]))
                if spec == 'sgnn':
                    out[lab] = mx(sg[0])
                    continue
                if v3 is None:
                    v3 = np.vstack([v3_rows_for_state(self.G, self.v3, st, st.attackers) for st in states])
                rse = sc.rse
                out[lab] = mx(rse.predict(rse.frame(sg[0], sg[1], rse.v2_score(X), v3[:, 0], v3[:, 1])))
            elif hasattr(sc, 'model'):
                out[lab] = mx(sc.model.score(X))
            else:
                # GraphSAGE: the scorer's delta function on the rows computed above (the loop of SageScorer.score)
                g = sc.step(s0.t)
                o = []
                for st, rows in zip(states, Xs):
                    touched = []
                    for txId, tx in st.txs.items():
                        q = s0.txs.get(txId)
                        if q is not None and (tx is q or tx.same_as(q)):
                            continue
                        touched.append((None if tx.kind == 'new' else int(txId), list(tx.ins), list(tx.outs)))
                    o.append(sc.score_delta(g, touched, st.attackers, rows).max())
                out[lab] = np.array(o)
        return out


def attack_row(J, a, t, K, B_sat, thr, clean, batch=16, q_max=Q_MAX):
    # thr: {label: {level: threshold}}; clean: {label: clean score of the row}
    # returns {(label, level): (queries, state or None)}, the score matrix and the number of states in the stream
    clear_frame_cache()
    s0 = extract_state(J.G, a, t)
    open_a = opening_need(s0)
    rng = np.random.RandomState([1, int(t), zlib.crc32(a.encode('utf-8')), 4])
    todo = {(m, lv) for m in thr for lv, x in thr[m].items() if clean[m] >= x}
    asked = set(todo)
    found = {}
    S = {m: [] for m in thr}
    n = 0
    it = stream(s0, open_a, K, B_sat, J.G.fees, rng)
    end = False
    while todo and n < q_max and not end:
        states = []
        while len(states) < min(batch, q_max - n):
            st = next(it, None)
            if st is None:
                end = True
                break
            states.append(st)
        if not states:
            break
        act = [m for m in thr if any(k[0] == m for k in todo)]
        sc = J.score(s0, states, act)
        for m in thr:
            S[m].append(sc[m] if m in sc else np.full(len(states), np.nan))
        for m, lv in sorted(todo):
            hit = np.where(sc[m] < thr[m][lv])[0]
            if len(hit):
                found[(m, lv)] = (n + int(hit[0]) + 1, states[int(hit[0])], float(sc[m][hit[0]]))
                todo.discard((m, lv))
        n += len(states)
    mat = np.vstack([np.concatenate(S[m]) if S[m] else np.zeros(0) for m in thr]).T
    return s0, open_a, asked, found, mat, n, end

# -*- coding: utf-8 -*-
# Task 19: replay check. Saved changes are rebuilt from their saved operations and checked from scratch:
#   1. starting state (the task-15 store for illicit rows; src\attack\local_rebuild.extract_state for the licit addresses of part 3);
#   2. every saved operation is found again among the task-5 candidates of the current state (src\attack\search.candidates; the candidate
#      whose recorded operation equals the saved one, exactly one) and applied;
#   3. the task-5 checker (src\attack\feasibility.check, K = 10, B = 0.01 BTC, fee reserve B) is rerun on the final state: no violation;
#      new transactions and fee equal to the saved values;
#   4. attacks: the edge rows and donors of every new or changed transaction (src\attack2\search2.touched_edges) equal the saved edges.csv /
#      donors.csv rows; the 237-feature rows of the attacked address and every new address are recomputed with the run's donor rule
#      (tools\task19\donors19) and compared with rows.npz; the max score is recomputed with the model and the decisions (max score below the
#      threshold) are compared at the three validation-FPR levels;
#      part 3: the row of the changed licit address is recomputed (D1) and compared with rows.npz; scores and decisions of the four models
#      are compared at the three levels.
# Sample (RandomState(1)): successful attacks only (flagged before, below the threshold after, at one of the three levels at least):
#   part 1: 3 per P3 model (S1 and S2 runs pooled); part 2: 6 per new donor rule D3, D4, D5 (spread over the four models) and 2 of D1;
#   part 3: 30 changed licit addresses (feasible draws).
# Output: data\v19\replay_check.csv. Refuses to overwrite.
import json
import os
import sys
import time

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task19')
from t19 import ATTACKS19, B_SAT, K, LV, REG, V19, load_model, refuse_if_exists, thresholds  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def op_key(o):
    return json.dumps(o, sort_keys=True, default=float)


def apply_ops(s0, ops, fees):
    from attack.search import candidates
    cur = s0
    for o in ops:
        hit = [st for _, _, st in candidates(cur, fees) if op_key(dict(st.ops[-1])) == op_key(o)]
        if len(hit) != 1:
            return None, f'operation found {len(hit)} times'
        cur = hit[0]
    return cur, ''


def set_rule(G, base_donor, rule, model):
    import attack2.rebuild2 as R2
    import attack2.search2 as S2
    from donors19 import VecDonor19, rebuild_rows_d5, tx_vector_d5
    if not hasattr(set_rule, 'orig'):
        set_rule.orig = (R2.rebuild_rows, S2.tx_vector)
    G.vecdonor = VecDonor19(base_donor, rule)
    G.d5_model = model
    G._d5_te = None
    if rule == 'D5':
        R2.rebuild_rows, S2.tx_vector = rebuild_rows_d5, tx_vector_d5
    else:
        R2.rebuild_rows, S2.tx_vector = set_rule.orig


def pick_attacks():
    rng = np.random.RandomState(1)
    out = []

    def take(runs, key, n, part, rule):
        th = thresholds(key)
        hi = max(th[lv] for lv in LV)
        pool = []
        for r in runs:
            a = pd.read_csv(os.path.join(ATTACKS19, r, 'attacks.csv'))
            ok = a[(a.score_min < hi) & (a.score_initial >= a.score_min) & (a.iterations >= 1)]
            ok = ok[[any(si >= th[lv] > sm for lv in LV) for si, sm in zip(ok.score_initial, ok.score_min)]]
            pool += [(r, int(x)) for x in ok.attack_id]
        for j in np.sort(rng.choice(len(pool), size=min(n, len(pool)), replace=False)):
            out.append({'part': part, 'run': pool[j][0], 'attack_id': pool[j][1], 'model_key': key, 'rule': rule})

    for k in ('v2r2_p3', 'csxgb_p3', 'xgb_p3', 'rf_p3'):
        take([f'p3_{k}_S1', f'p3_{k}_S2'], k, 3, '1', 'D1')
    for rule, n in (('D3', 6), ('D4', 6), ('D5', 6), ('D1', 2)):
        keys = ('v2r2', 'csxgb', 'xgb', 'rf')
        per = [n // 4 + (1 if i < n % 4 else 0) for i in range(4)]
        if rule == 'D1':
            keys, per = ('xgb', 'rf'), [1, 1]
        for k, m in zip(keys, per):
            take([f'p2_{k}_{rule}_S1', f'p2_{k}_{rule}_S2'], k, m, '2', rule)
    return pd.DataFrame(out)


def main():
    out = os.path.join(V19, 'replay_check.csv')
    refuse_if_exists(out)
    import store
    from attack.feasibility import check, opening_need, paid_fee
    from attack.local_rebuild import extract_state
    from attack.state import clear_frame_cache
    import attack2.search2 as S2
    t0 = time.time()
    G = store.load()
    base_donor = G.vecdonor
    sel = pick_attacks()
    print(sel.groupby(['part', 'rule']).size().to_string(), flush=True)
    recs = []
    for r in sel.itertuples():
        d = os.path.join(ATTACKS19, r.run)
        a = pd.read_csv(os.path.join(d, 'attacks.csv')).set_index('attack_id').loc[r.attack_id]
        ed = pd.read_csv(os.path.join(d, 'edges.csv'))
        ed = ed[ed.attack_id == r.attack_id]
        dn = pd.read_csv(os.path.join(d, 'donors.csv'))
        dn = dn[dn.attack_id == r.attack_id]
        z = np.load(os.path.join(d, 'rows.npz'))
        saved = z['X'][(z['attack_id'] == r.attack_id) & (z['role'] >= 0)]
        th = thresholds(r.model_key)
        model = load_model(r.model_key, 1, th['own'])
        set_rule(G, base_donor, r.rule, model)
        clear_frame_cache()
        s0 = store.state(int(a.tree_index), G)
        cur, msg = apply_ops(s0, json.loads(a.ops), G.fees)
        rec = {'part': r.part, 'run': r.run, 'attack_id': r.attack_id, 'model': REG[r.model_key][0], 'rule': r.rule, 'step': int(a.step),
               'address': a.address, 'operations': int(a.iterations)}
        if cur is None:
            rec.update(result='FAIL', note=msg)
            recs.append(rec)
            continue
        viol = check(s0, cur, K, B_SAT, opening_a=opening_need(s0), reserve=None)
        e2, d2 = S2.touched_edges(s0, cur, G)
        e_saved = sorted(tuple(x) for x in ed.drop(columns='attack_id').itertuples(index=False))
        e_new = sorted(tuple(x) for x in pd.DataFrame(e2, columns=ed.columns[1:]).itertuples(index=False))
        d_saved = sorted(zip(dn.txId, dn.donor_txId.fillna(-1).astype('int64')))
        d_new = sorted((int(x[0]), int(x[2]) if x[2] is not None and x[2] == x[2] else -1) for x in d2)
        import attack2.rebuild2 as R2
        X = R2.rebuild_rows(G, [(cur, list(cur.attackers))])
        s = float(model.score(X).max())
        dec_s = [float(a.score_min) < th[lv] for lv in LV]
        dec_r = [s < th[lv] for lv in LV]
        rows_equal = X.shape == saved.shape and np.allclose(X[:, :55], saved[:, :55], rtol=1e-9, atol=1e-12) and \
            np.allclose(X[:, 55:], saved[:, 55:], rtol=0, atol=1e-9)
        rec.update(checker_violations=len(viol), new_tx_equal=cur.n_new_tx == int(a.n_new_tx), fee_equal=paid_fee(s0, cur) == int(a.extra_fee_sat),
                   edges_equal=e_saved == e_new, donors_equal=d_saved == d_new, n_rows=len(X), rows_equal=bool(rows_equal),
                   max_abs_row_diff=float(np.abs(X - saved).max()) if X.shape == saved.shape else np.nan,
                   score_saved=float(a.score_min), score_replay=s, score_abs_diff=abs(float(a.score_min) - s),
                   evades_saved=' '.join(map(str, dec_s)), evades_replay=' '.join(map(str, dec_r)), decisions_equal=dec_s == dec_r)
        ok = (not viol) and rec['new_tx_equal'] and rec['fee_equal'] and rec['edges_equal'] and rec['donors_equal'] and rows_equal and \
            rec['decisions_equal'] and rec['score_abs_diff'] < 1e-9
        rec['result'] = 'PASS' if ok else 'FAIL'
        recs.append(rec)
        print({k: rec[k] for k in ('part', 'run', 'attack_id', 'result', 'score_abs_diff', 'checker_violations')}, flush=True)
    # part 3
    set_rule(G, base_donor, 'D1', None)
    from attack.local_rebuild import GlobalData
    from attack.market import FeeTable
    from attack2.donors2 import VecDonor
    from attack2.rebuild2 import rebuild_rows
    from review.common import FEE_TABLE
    GD = GlobalData()
    GD.fees = FeeTable(pd.read_csv(FEE_TABLE))
    GD.vecdonor = VecDonor(GD.edges, GD.tx_class, GD.tx_X, GD.tx_pos, 'D1')
    GD.keep_changed_features = False
    dr = pd.read_csv(os.path.join(V19, 'p3_draws', 'draws.csv'))
    z = np.load(os.path.join(V19, 'p3_draws', 'rows.npz'))
    f = dr[dr.feasible]
    ids = np.sort(np.random.RandomState(1).choice(f.draw_id.values, 30, replace=False))
    models = {k: (load_model(k, 1), thresholds(k)) for k in ('v2r2', 'csxgb', 'xgb', 'rf')}
    for i in ids:
        q = dr.set_index('draw_id').loc[i]
        clear_frame_cache()
        s0 = extract_state(GD, q.address, int(q.step))
        cur, msg = apply_ops(s0, json.loads(q.ops), GD.fees)
        rec = {'part': '3', 'run': 'p3_draws', 'attack_id': int(i), 'model': 'all four', 'rule': 'D1', 'step': int(q.step), 'address': q.address,
               'operations': int(q.n_ops)}
        if cur is None:
            rec.update(result='FAIL', note=msg)
            recs.append(rec)
            continue
        viol = check(s0, cur, K, B_SAT, opening_a=opening_need(s0), reserve=None)
        x = rebuild_rows(GD, [(cur, [q.address])])[0]
        xs = z['X'][int(np.where(z['draw_id'] == i)[0][0])]
        diffs, dec_eq = [], True
        for k, (m, th) in models.items():
            sc = float(m.score(x[None, :])[0])
            diffs.append(abs(sc - float(q['score_' + k])))
            dec_eq &= all((sc >= th[lv]) == (float(q['score_' + k]) >= th[lv]) for lv in LV)
        rows_equal = np.allclose(x[:55], xs[:55], rtol=1e-9, atol=1e-12) and np.allclose(x[55:], xs[55:], rtol=0, atol=1e-9)
        rec.update(checker_violations=len(viol), new_tx_equal=cur.n_new_tx == int(q.n_new_tx), fee_equal=paid_fee(s0, cur) == int(q.extra_fee_sat),
                   n_rows=1, rows_equal=bool(rows_equal), max_abs_row_diff=float(np.abs(x - xs).max()), score_abs_diff=max(diffs),
                   decisions_equal=bool(dec_eq))
        ok = (not viol) and rec['new_tx_equal'] and rec['fee_equal'] and rows_equal and dec_eq and max(diffs) < 1e-9
        rec['result'] = 'PASS' if ok else 'FAIL'
        recs.append(rec)
    d = pd.DataFrame(recs)
    d.to_csv(out, index=False)
    n = d.groupby('part').size().to_dict()
    nr = d[d.part == '2'].groupby('rule').size().to_dict()
    enough = n.get('1', 0) >= 10 and n.get('2', 0) >= 10 and n.get('1', 0) + n.get('2', 0) >= 30 and n.get('3', 0) >= 30 and \
        all(nr.get(x, 0) >= 3 for x in ('D3', 'D4', 'D5'))
    print(d.groupby(['part', 'rule', 'result']).size().to_string())
    print(f'REPLAY CHECK: {len(d)} changes ({n}; part 2 by rule {nr}); {int(d.n_rows.fillna(0).sum())} rows; max |score diff| '
          f'{d.score_abs_diff.max():.2e}; {"PASS" if (d.result == "PASS").all() and enough else "FAIL"} ({time.time() - t0:.0f} s)')


if __name__ == '__main__':
    main()

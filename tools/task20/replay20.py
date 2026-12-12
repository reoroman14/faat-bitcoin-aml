# -*- coding: utf-8 -*-
# Task 20: replay check. Saved changes are rebuilt from their saved operation lists and checked from scratch.
#   attacks on V2-FAAT-bal (seed 1, P2): 15 successful attacks with D1 and 15 with D4 (S1 and S2 runs pooled; successful = flagged before
#     and below the threshold after at one validation-FPR level at least), RandomState(1). Starting state from the task-15 store; every
#     saved operation found again among the task-5 candidates (tools\task19\replay19.apply_ops, imported) and applied; the task-5 checker
#     rerun (K = 10, B = 0.01 BTC, fee reserve B); edges and donors of every new or changed transaction compared with edges.csv / donors.csv;
#     the rows of the attacked address and every new address recomputed with the run's donor rule (tools\task19\replay19.set_rule) and
#     compared with rows.npz; the max score recomputed with the model and the decisions compared at the three levels.
#   licit augmented training rows: 30 draws (RandomState(1)) over the balanced-FAAT augmentation folders of every seed, round and split;
#     starting state src\attack\local_rebuild.extract_state; operations applied with tools\task14\ops14.apply_op; checker rerun; the rows
#     of the changed address and of its new addresses (as many as were used) recomputed and compared with rows.npz; the score of every row
#     under the final V2-FAAT-bal of that seed and split, and its decision at the three levels, compared.
#   held-out licit changes: 30 feasible draws of data\v20\p2_heldout (RandomState(1)): as above (changed address only), scores and decisions
#     of V2-FAAT-bal (seed 1), V2-FAAT and CS-XGBoost compared.
# Output: data\v20\replay_check.csv. Refuses to overwrite.
import json
import os
import sys
import time

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task20')
from t20 import AUG20, ATTACKS20, B_SAT, K, LV, REG, ROOT, V20, key_of, load_model, refuse_if_exists, thresholds  # noqa: E402

sys.path.insert(1, os.path.join(ROOT, 'tools', 'task14'))
sys.path.insert(1, os.path.join(ROOT, 'tools', 'task19'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BAL = key_of('bal', 2, 1)


def rows_close(X, S):
    return X.shape == S.shape and np.allclose(X[:, :55], S[:, :55], rtol=1e-9, atol=1e-12) and np.allclose(X[:, 55:], S[:, 55:], rtol=0, atol=1e-9)


def pick_attacks(rng):
    th = thresholds(BAL)
    out = []
    for D in ('D1', 'D4'):
        pool = []
        for S in ('S1', 'S2'):
            run = f'p2_{BAL}_{D}_{S}'
            a = pd.read_csv(os.path.join(ATTACKS20, run, 'attacks.csv'))
            ok = a[a.iterations >= 1]
            ok = ok[[any(si >= th[lv] > sm for lv in LV) for si, sm in zip(ok.score_initial, ok.score_min)]]
            pool += [(run, int(x)) for x in ok.attack_id]
        for j in np.sort(rng.choice(len(pool), size=min(15, len(pool)), replace=False)):
            out.append({'part': 'attack', 'run': pool[j][0], 'attack_id': pool[j][1], 'rule': D, 'pool': len(pool)})
    return out


def replay_attack(G, base_donor, r, model, th):
    import attack2.rebuild2 as R2
    import attack2.search2 as S2
    import store
    from attack.feasibility import check, opening_need, paid_fee
    from attack.state import clear_frame_cache
    from replay19 import apply_ops, set_rule
    d = os.path.join(ATTACKS20, r['run'])
    a = pd.read_csv(os.path.join(d, 'attacks.csv')).set_index('attack_id').loc[r['attack_id']]
    ed = pd.read_csv(os.path.join(d, 'edges.csv'))
    ed = ed[ed.attack_id == r['attack_id']]
    dn = pd.read_csv(os.path.join(d, 'donors.csv'))
    dn = dn[dn.attack_id == r['attack_id']]
    z = np.load(os.path.join(d, 'rows.npz'))
    saved = z['X'][(z['attack_id'] == r['attack_id']) & (z['role'] >= 0)]
    set_rule(G, base_donor, r['rule'], model)
    clear_frame_cache()
    s0 = store.state(int(a.tree_index), G)
    cur, msg = apply_ops(s0, json.loads(a.ops), G.fees)
    rec = {**r, 'model': 'V2-FAAT-bal', 'step': int(a.step), 'address': a.address, 'operations': int(a.iterations)}
    if cur is None:
        rec.update(result='FAIL', note=msg)
        return rec
    viol = check(s0, cur, K, B_SAT, opening_a=opening_need(s0), reserve=None)
    e2, d2 = S2.touched_edges(s0, cur, G)
    e_saved = sorted(tuple(x) for x in ed.drop(columns='attack_id').itertuples(index=False))
    e_new = sorted(tuple(x) for x in pd.DataFrame(e2, columns=ed.columns[1:]).itertuples(index=False))
    d_saved = sorted(zip(dn.txId, dn.donor_txId.fillna(-1).astype('int64')))
    d_new = sorted((int(x[0]), int(x[2]) if x[2] is not None and x[2] == x[2] else -1) for x in d2)
    X = R2.rebuild_rows(G, [(cur, list(cur.attackers))])
    s = float(model.score(X).max())
    dec_s = [float(a.score_min) < th[lv] for lv in LV]
    dec_r = [s < th[lv] for lv in LV]
    ok = (not viol and e_saved == e_new and d_saved == d_new and rows_close(X, saved) and dec_s == dec_r and abs(float(a.score_min) - s) < 1e-9
          and cur.n_new_tx == int(a.n_new_tx) and paid_fee(s0, cur) == int(a.extra_fee_sat))
    rec.update(checker_violations=len(viol), edges_equal=e_saved == e_new, donors_equal=d_saved == d_new, n_rows=len(X),
               rows_equal=bool(rows_close(X, saved)), max_abs_row_diff=float(np.abs(X - saved).max()) if X.shape == saved.shape else np.nan,
               score_saved=float(a.score_min), score_replay=s, score_abs_diff=abs(float(a.score_min) - s), decisions_equal=dec_s == dec_r,
               result='PASS' if ok else 'FAIL')
    return rec


def replay_licit(G, d, row, saved, models, all_rows):
    from attack.feasibility import check, opening_need, paid_fee
    from attack.local_rebuild import extract_state
    from attack.state import clear_frame_cache
    from attack2.rebuild2 import rebuild_rows
    from ops14 import apply_op
    clear_frame_cache()
    s0 = extract_state(G, row.address, int(row.step))
    cur = s0
    rec = {'address': row.address, 'step': int(row.step), 'draw_id': int(row.draw_id), 'operations': row.op_types}
    try:
        for o in json.loads(row.ops):
            cur = apply_op(cur, G.fees, o)
    except Exception as e:  # noqa: BLE001
        rec.update(result='FAIL', note=f'{type(e).__name__}: {e}')
        return rec
    viol = check(s0, cur, K, B_SAT, opening_a=opening_need(s0), reserve=None)
    addrs = list(cur.attackers)[:len(saved)] if all_rows else [row.address]
    X = rebuild_rows(G, [(cur, addrs)])
    eq = rows_close(X, saved)
    sc, dec = [], True
    for k, m in models.items():
        th = thresholds(k)
        a, b = m.score(X), m.score(saved)
        sc.append(float(np.abs(a - b).max()))
        dec &= all(((a >= th[lv]) == (b >= th[lv])).all() for lv in LV)
    ok = not viol and eq and dec and max(sc) < 1e-9 and cur.n_new_tx == int(row.n_new_tx) and paid_fee(s0, cur) == int(row.extra_fee_sat)
    rec.update(checker_violations=len(viol), n_rows=len(X), rows_equal=bool(eq), max_abs_row_diff=float(np.abs(X - saved).max()),
               score_abs_diff=max(sc), decisions_equal=bool(dec), result='PASS' if ok else 'FAIL')
    return rec


def main():
    out = os.path.join(V20, 'replay_check.csv')
    refuse_if_exists(out)
    import store
    from attack.local_rebuild import GlobalData
    from attack.market import FeeTable
    from attack2.donors2 import VecDonor
    from review.common import FEE_TABLE
    t0 = time.time()
    rng = np.random.RandomState(1)
    recs = []
    # attacks
    G = store.load()
    base_donor = G.vecdonor
    th = thresholds(BAL)
    model = load_model(BAL, 1, th['own'])
    for r in pick_attacks(rng):
        recs.append(replay_attack(G, base_donor, r, model, th))
        print(recs[-1]['part'], recs[-1]['rule'], recs[-1]['run'], recs[-1]['attack_id'], recs[-1]['result'], flush=True)
    del G
    from replay19 import set_rule  # noqa: F401  (restores nothing: the licit part uses its own GlobalData with D1 donors)
    import attack2.rebuild2 as R2
    import attack2.search2 as S2
    if hasattr(set_rule, 'orig'):
        R2.rebuild_rows, S2.tx_vector = set_rule.orig
    G = GlobalData()
    G.fees = FeeTable(pd.read_csv(FEE_TABLE))
    G.vecdonor = VecDonor(G.edges, G.tx_class, G.tx_X, G.tx_pos, 'D1')
    G.keep_changed_features = False
    # licit augmented training rows
    pool = []
    for f in sorted(os.listdir(AUG20)):
        d = pd.read_csv(os.path.join(AUG20, f, 'draws.csv'))
        pool += [(f, int(i)) for i in d.draw_id[d.rows_used > 0]]
    for j in np.sort(rng.choice(len(pool), size=30, replace=False)):
        f, i = pool[j]
        d = pd.read_csv(os.path.join(AUG20, f, 'draws.csv')).set_index('draw_id', drop=False)
        z = np.load(os.path.join(AUG20, f, 'rows.npz'))
        saved = z['X'][z['draw_id'] == i]
        split, r_, s_ = f.split('_')
        key = key_of('bal', 2, int(s_[1:]), split.upper())
        rec = replay_licit(G, d, d.loc[i], saved, {key: load_model(key, 1)}, True)
        recs.append({'part': 'licit augmentation', 'run': f, 'rule': 'D1', **rec})
        print(recs[-1]['part'], f, i, recs[-1]['result'], flush=True)
    # held-out licit changes
    d = pd.read_csv(os.path.join(V20, 'p2_heldout', 'draws.csv'))
    z = np.load(os.path.join(V20, 'p2_heldout', 'rows.npz'))
    ok = d.draw_id[d.feasible].values
    models = {k: load_model(k, 1) for k in (BAL, 'v2r2', 'csxgb')}
    for i in np.sort(rng.choice(ok, size=30, replace=False)):
        row = d.set_index('draw_id', drop=False).loc[i]
        rec = replay_licit(G, d, row, z['X'][z['draw_id'] == i], models, False)
        recs.append({'part': 'held-out licit change', 'run': 'p2_heldout', 'rule': 'D1', **rec})
        print(recs[-1]['part'], i, recs[-1]['result'], flush=True)
    r = pd.DataFrame(recs)
    r.to_csv(out, index=False)
    print(r.groupby(['part', 'rule', 'result']).size().to_string())
    res = 'PASS' if (r.result == 'PASS').all() else 'FAIL'
    print(f'REPLAY CHECK: {len(r)} changes ({r.part.value_counts().to_dict()}); attacks by rule {r[r.part == "attack"].rule.value_counts().to_dict()}; '
          f'max |score diff| {r.score_abs_diff.max():.2e}; {res} ({time.time() - t0:.0f} s)')


if __name__ == '__main__':
    main()

# -*- coding: utf-8 -*-
# Task 15, step 8: replay check. Copy of tools\task14\verify14.py; changes: runs of task 15, apply_op of all generations, part 5 also checks
# that the plan has at most 10 new addresses. For every chosen successful attack: the starting state is extracted from the full edge table,
# the saved operation list is applied one operation at a time, src\attack\feasibility.check is rerun, the changed edges are compared with
# edges.csv, the feature rows are recomputed from the full modified edge table (src\attack\replay, feature builder, D1 donors) and compared
# with rows.npz, and the score and the decisions at the three levels are compared with the saved ones.
# Sample: RandomState(1); per attack of part 3 up to 4 successes, per run of part 4 up to 6, per run of part 5 up to 4, step 6 (S1, S2) up to 6.
# Output: data\v16\replay_check.csv. Refuses to overwrite.
import json
import os
import sys
import time

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task15')
from t15 import ATTACKS16, B_SAT, K, LV, LVTXT, MODELS, V16, booster, refuse_if_exists, thresholds  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SH = {lab: sh for sh, (lab, _) in MODELS.items()}


def main():
    out = os.path.join(V16, 'replay_check.csv')
    refuse_if_exists(out)
    from attack.feasibility import check, opening_need, paid_fee
    from attack.local_rebuild import NEW_ORDER_BASE, csv_round_trip, extract_state
    from attack.replay import load_run, replay
    from attack2.rebuild2 import tx_vector
    from attack2.search2 import touched_edges
    from features.address_features import build_address_features
    from ops15 import apply_op
    from review.models import global_data
    t0 = time.time()
    G, _ = global_data('D1')
    R = pd.read_csv(os.path.join(V16, 'subset_attacks_rows.csv'))
    R = R[R.operation_list.notna()][['model', 'part', 'run', 'attack_id']]
    R['part'] = R.part.str[:6]
    th4 = thresholds('v2x4')
    for S in ('S1', 'S2'):
        a = pd.read_csv(os.path.join(ATTACKS16, f'full_v2x4_{S}', 'attacks.csv'))
        ok = np.any([(a.score_initial >= th4[lv]) & (a.score_min < th4[lv]) for lv in LV], axis=0)
        R = pd.concat([R, pd.DataFrame({'model': 'V2_x4', 'part': 'step 6', 'run': f'full_v2x4_{S}', 'attack_id': a.attack_id[ok]})])
    N = {'part 3': 4, 'part 4': 6, 'part 5': 4, 'step 6': 6}
    recs, B = [], {}
    for (lab, part, run), g in R.groupby(['model', 'part', 'run'], sort=True):
        ids = np.sort(g.attack_id.unique())
        ids = np.sort(np.random.RandomState(1).choice(ids, min(N[part], len(ids)), replace=False))
        tables = load_run(os.path.join(ATTACKS16, run))
        a = pd.read_csv(os.path.join(ATTACKS16, run, 'attacks.csv')).set_index('attack_id')
        z = np.load(os.path.join(ATTACKS16, run, 'rows.npz'))
        sh = SH[lab]
        th = thresholds(sh)
        b = B.setdefault(sh, booster(sh, 4))
        for i in ids:
            r = a.loc[i]
            ops = json.loads(r.ops)
            s0 = st = extract_state(G, r.address, int(r.step))
            err = ''
            try:
                for o in ops:
                    st = apply_op(st, G.fees, o)
            except (ValueError, AssertionError) as e:
                err = str(e)[:200]
            viol = check(s0, st, K, B_SAT, opening_a=opening_need(s0), reserve=None)
            e1 = pd.DataFrame(touched_edges(s0, st, G)[0]).astype(str)
            e2 = tables['edges'][tables['edges'].attack_id == i].iloc[:, 1:].astype(str)
            edges_ok = sorted(map(tuple, e1.values)) == sorted(map(tuple, e2.values))
            mod, _, _ = replay(tables, i, G.edges)
            W = build_address_features(mod, cutoff=int(r.step), addresses=st.attackers).values
            M = []
            for x in st.attackers:
                own = [tx for tx in st.txs.values() if tx.step == r.step and (x in tx.ins or x in tx.outs)]
                key = [s0.pair_order[tx.txId] if x == r.address and tx.txId in s0.pair_order else NEW_ORDER_BASE + tx.txId for tx in own]
                M.append(np.vstack([tx_vector(G, st, tx)[0] for _, tx in sorted(zip(key, own), key=lambda q: q[0])]).mean(axis=0))
            X = np.hstack([W, csv_round_trip(np.vstack(M))])
            saved = z['X'][(z['attack_id'] == i) & (z['role'] >= 0)]
            same = X.shape == saved.shape and np.allclose(X[:, :55], saved[:, :55], rtol=1e-9, atol=1e-12) and np.allclose(
                X[:, 55:], saved[:, 55:], rtol=0, atol=1e-9)
            sc = float(b.inplace_predict(X).astype(np.float64).max())
            ds, dr = [bool(r.score_min < th[lv]) for lv in LV], [sc < th[lv] for lv in LV]
            fee, na = paid_fee(s0, st), len(st.new_addresses)
            ok = (not err and not viol and edges_ok and same and ds == dr and fee == r.extra_fee_sat and st.n_new_tx == r.n_new_tx
                  and (part != 'part 5' or na <= 10))
            recs.append({'model': lab, 'part': part, 'run': run, 'attack_id': i, 'step': r.step, 'address': r.address, 'operations': len(ops),
                         'second_generation_operations': sum(o.get('gen') == 2 for o in ops), 'all_operations_apply': not err, 'error': err,
                         'feasible': not viol, 'violations': '; '.join(viol), 'fee_sat': fee, 'new_transactions': st.n_new_tx,
                         'new_addresses': na, 'edges_equal': edges_ok, 'rows': len(X), 'feature_rows_equal': bool(same),
                         'score_saved': r.score_min, 'score_replay': sc, 'score_abs_diff': abs(sc - r.score_min),
                         'evades_saved': ' '.join(map(str, ds)), 'evades_replay': ' '.join(map(str, dr)), 'decisions_equal': ds == dr,
                         'result': 'PASS' if ok else 'FAIL'})
        print(f'{part} {lab} {run}: {len(ids)} attacks ({time.time() - t0:.0f} s)', flush=True)
    d = pd.DataFrame(recs)
    d.to_csv(out, index=False)
    print(d.groupby(['part', 'model']).agg(attacks=('rows', 'size'), rows=('rows', 'sum'), feasible=('feasible', 'sum'), edges=('edges_equal', 'sum'),
                                           rows_equal=('feature_rows_equal', 'sum'), decisions=('decisions_equal', 'sum'),
                                           max_diff=('score_abs_diff', 'max'), PASS=('result', lambda v: (v == 'PASS').sum())).to_string())
    n = d.groupby('part').size()
    print(f'REPLAY CHECK: {len(d)} attacks: {"PASS" if (d.result == "PASS").all() and len(d) >= 40 else "FAIL"}; per part {n.to_dict()}')


if __name__ == '__main__':
    main()

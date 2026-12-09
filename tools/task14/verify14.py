# -*- coding: utf-8 -*-
# Task 14, step 5: replay check. For every chosen successful attack:
#   1. the starting state is extracted from the full edge table (not from slim.pkl) and the saved operation list (column operation_list
#      of adaptive_attacks_rows.csv) is applied to it one operation at a time (ops14.apply_op);
#   2. src\attack\feasibility.check is rerun on the result (K = 10, B = 0.01 BTC), and its changed transactions are compared with the
#      saved edges.csv;
#   3. the full modified edge table is built (src\attack\replay), the 55 address features of the attacked address and every new attacker
#      address are recomputed with the feature builder, the 182 means from the transactions and the D1 donors; compared with rows.npz;
#   4. the largest score of the model and the decisions at the three levels are compared with the saved ones.
# Sample: RandomState(1), 15 successes of each of parts 1-3 on V2_r2 alone (all if fewer) and 5 of part 3 on CS-XGB.
# Output: data\v15\replay_check.csv. Refuses to overwrite.
import json
import os
import sys
import time

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task14')
from t14 import ATTACKS, B_SAT, K, LV, MODELS, RSE, TARGET, V15, all_thresholds, refuse_if_exists, thresholds  # noqa: E402,F401

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def main():
    out = os.path.join(V15, 'replay_check.csv')
    refuse_if_exists(out)
    from attack.feasibility import check, opening_need, paid_fee
    from attack.local_rebuild import NEW_ORDER_BASE, csv_round_trip, extract_state
    from attack.replay import load_run, replay
    from attack2.rebuild2 import tx_vector
    from attack2.search2 import touched_edges
    from features.address_features import build_address_features
    from ops14 import apply_op
    from review.models import global_data
    from rse.views import load_booster
    t0 = time.time()
    G, _ = global_data('D1')
    R = pd.read_csv(os.path.join(V15, 'adaptive_attacks_rows.csv'))
    R = R[R.operation_list.notna()]
    recs = []
    for (lab, n, run), g in R.groupby(['model', 'attack', 'run']):
        k = 15 if lab == TARGET else 5
        g = g.iloc[np.sort(np.random.RandomState(1).choice(len(g), min(k, len(g)), replace=False))]
        tables = load_run(os.path.join(ATTACKS, run))
        z = np.load(os.path.join(ATTACKS, run, 'rows.npz'))
        th = thresholds(lab)
        b = load_booster(os.path.join(RSE, 'models', MODELS[lab][1].split(':')[1]), 4)
        for r in g.itertuples():
            ops = json.loads(r.operation_list)
            s0 = extract_state(G, r.address, r.step)
            st = s0
            err = ''
            try:
                for o in ops:
                    st = apply_op(st, G.fees, o)
            except (ValueError, AssertionError) as e:
                err = str(e)
            viol = check(s0, st, K, B_SAT, opening_a=opening_need(s0), reserve=None)
            e1 = pd.DataFrame(touched_edges(s0, st, G)[0]).astype(str)
            e2 = tables['edges'][tables['edges'].attack_id == r.attack_id].iloc[:, 1:].astype(str)
            edges_ok = sorted(map(tuple, e1.values)) == sorted(map(tuple, e2.values))
            mod, _, info = replay(tables, r.attack_id, G.edges)
            targets = st.attackers
            W = build_address_features(mod, cutoff=r.step, addresses=targets).values
            M = []
            for x in targets:
                own = [tx for tx in st.txs.values() if tx.step == r.step and (x in tx.ins or x in tx.outs)]
                key = [s0.pair_order[tx.txId] if x == r.address and tx.txId in s0.pair_order else NEW_ORDER_BASE + tx.txId for tx in own]
                M.append(np.vstack([tx_vector(G, st, tx)[0] for _, tx in sorted(zip(key, own), key=lambda q: q[0])]).mean(axis=0))
            X = np.hstack([W, csv_round_trip(np.vstack(M))])
            saved = z['X'][(z['attack_id'] == r.attack_id) & (z['role'] >= 0)]
            same = X.shape == saved.shape and np.allclose(X[:, :55], saved[:, :55], rtol=1e-9, atol=1e-12) and np.allclose(
                X[:, 55:], saved[:, 55:], rtol=0, atol=1e-9)
            sc = float(b.inplace_predict(X).astype(np.float64).max())
            ds, dr = [bool(r.score_min < th[lv]) for lv in LV], [sc < th[lv] for lv in LV]
            fee = paid_fee(s0, st)
            ok = not err and not viol and edges_ok and same and ds == dr and fee == r.fee_sat and st.n_new_tx == r.new_transactions
            recs.append({'model': lab, 'attack': n, 'run': run, 'attack_id': r.attack_id, 'step': r.step, 'address': r.address,
                         'operations': len(ops), 'operations_outside_training_grid': r.operations_outside_training_grid,
                         'all_operations_apply': not err, 'feasible': not viol, 'violations': '; '.join(viol), 'fee_sat': fee,
                         'new_transactions': st.n_new_tx, 'edges_equal': edges_ok, 'rows': len(X), 'feature_rows_equal': bool(same),
                         'score_saved': r.score_min, 'score_replay': sc, 'score_abs_diff': abs(sc - r.score_min),
                         'evades_saved': ' '.join(map(str, ds)), 'evades_replay': ' '.join(map(str, dr)), 'decisions_equal': ds == dr,
                         'result': 'PASS' if ok else 'FAIL'})
        q = pd.DataFrame([x for x in recs if x['run'] == run])
        print(f'{run}: {len(q)} attacks, {q.rows.sum()} rows, not feasible {int((~q.feasible).sum())}, edges differ '
              f'{int((~q.edges_equal).sum())}, rows differ {int((~q.feature_rows_equal).sum())}, decisions differ '
              f'{int((~q.decisions_equal).sum())}, largest score difference {q.score_abs_diff.max():.1e} ({time.time() - t0:.0f} s)', flush=True)
    d = pd.DataFrame(recs)
    d.to_csv(out, index=False)
    v = d[d.model == TARGET]
    print(f'REPLAY CHECK: {len(d)} attacks ({v.groupby("attack").size().to_dict()} on V2_r2 alone): '
          f'{"PASS" if (d.result == "PASS").all() and len(v) >= 30 else "FAIL"}')


if __name__ == '__main__':
    main()

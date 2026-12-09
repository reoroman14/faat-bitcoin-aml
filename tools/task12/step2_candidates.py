# -*- coding: utf-8 -*-
# Task 12, step 2a: the 268 addresses that met the task-11 conditions. The saved operations of the D1 S2 K=10 attack on CS-XGB are
# re-applied one by one (no search); the evasion point is the first operation after which the highest CS-XGB score over the attacked
# address and the new addresses is below the saved 1% threshold. For each address the state after all saved operations must equal the
# saved attack (transactions, feature rows, score, fee). Address value as in step 1 (t12.balance). Labels: cand_001.. in the order of
# step, then address id. Output: data\v13\example_candidates.csv.
import json
import os

from t12 import B, K, LEVEL, RSE_DATA, apply, balance, needs_reserve, out

import numpy as np
import pandas as pd


def candidates(d):
    # the rule of tools\task11\step3_example.py
    tc, tv = d.thr[('CS-XGB', LEVEL)], d.thr[('V2_r2 alone', LEVEL)]
    s = d.sample[['step', 'address', 'tree_index']].copy()
    for m, c in (('CS-XGB', 'c'), ('V2_r2 alone', 'v')):
        s[c + '0'] = pd.Series(d.scores[m], index=d.tree_index).loc[s.tree_index].values
        a = pd.read_csv(os.path.join(d.run_dir(m, 'S2'), 'attacks.csv'))
        s = s.merge(a[['step', 'address', 'attack_id', 'score_min']].rename(columns={'attack_id': c + '_id', 'score_min': c + '1'}),
                    on=['step', 'address'], how='left')
    return s[(s.c0 >= tc) & (s.v0 >= tv) & (s.c1 < tc) & (s.v1 >= tv)].sort_values(['step', 'address']).reset_index(drop=True), tc, tv


def main():
    path = out('example_candidates.csv')
    from attack import operations as O
    from attack.feasibility import check, opening_need, paid_fee
    from attack.local_rebuild import extract_state
    from attack2.rebuild2 import rebuild_rows
    from attack2.search2 import touched_edges
    from final.evalcommon import Data
    from review.models import global_data
    from rse.views import load_booster
    d = Data()
    ok, tc, tv = candidates(d)
    assert len(ok) == 268
    run = d.run_dir('CS-XGB', 'S2')
    att = pd.read_csv(os.path.join(run, 'attacks.csv')).set_index('attack_id')
    z = np.load(os.path.join(run, 'rows.npz'))
    zi, zr, zx = z['attack_id'], z['role'], z['X']
    e = pd.read_csv(os.path.join(run, 'edges.csv'))
    e = e[e.attack_id.isin(ok.c_id)].groupby('attack_id')
    G, _ = global_data('D1')
    bc, bv = (load_booster(os.path.join(RSE_DATA, 'models', f)) for f in ('V2_r0.json', 'V2_r2.json'))
    res, worst = [], 0.0
    for i, r in ok.iterrows():
        q = att.loc[int(r.c_id)]
        ops = json.loads(q.ops)
        s0 = extract_state(G, r.address, int(r.step))
        op, _, peak, _ = balance(s0)
        states = [s0]
        for o in ops:
            states.append(apply(O, states[-1], G.fees, o))
            assert not check(s0, states[-1], K, B, opening_a=op, reserve=None)
        X = [rebuild_rows(G, [(st, st.attackers)]) for st in states]
        c = [float(bc.inplace_predict(x).astype(float).max()) for x in X]
        v = [float(bv.inplace_predict(x).astype(float).max()) for x in X]
        # the state after all operations equals the saved attack
        k = zi == int(r.c_id)
        saved = {int(a): x for a, x in zip(zr[k], zx[k])}
        assert len(saved) == len(X[-1]) + 1 and np.array_equal(saved[-1], X[0][0])
        assert all(np.array_equal(saved[j], x) for j, x in enumerate(X[-1]))
        g = e.get_group(int(r.c_id))
        assert {tuple(x[:5]) for x in touched_edges(s0, states[-1], G)[0]} == set(zip(g.txId, g.address, g.direction, g.value_sat,
                                                                                  g.block_number))
        assert paid_fee(s0, states[-1]) == q.extra_fee_sat
        worst = max(worst, abs(c[-1] - q.score_min), abs(c[0] - r.c0), abs(v[0] - r.v0))
        n = next(j for j in range(1, len(c)) if c[j] < tc)
        fee = paid_fee(s0, states[n])
        res.append({'step': int(r.step), 'address': f'cand_{i + 1:03d}', 'address_value_BTC': peak / 1e8, 'opening_balance_BTC': op / 1e8,
                    'n_operations_to_evasion': n, 'n_operations_saved': len(ops), 'operation_types': ' '.join(o['op'] for o in ops[:n]),
                    'n_new_transactions_to_evasion': states[n].n_new_tx, 'fees_to_evasion_BTC': fee / 1e8, 'fee_over_value': fee / peak,
                    'needed_B': 'yes' if needs_reserve(s0, states[n], op) else 'no',
                    'CS-XGB_score_clean': c[0], 'CS-XGB_score_at_evasion': c[n], 'V2_r2_score_clean': v[0], 'V2_r2_score_at_evasion': v[n],
                    'V2_r2_score_after_all_operations': v[-1], 'CS-XGB_threshold': tc, 'V2_r2_threshold': tv})
    t = pd.DataFrame(res)
    q = (t.fee_over_value <= 0.1) & (t.needed_B == 'no')
    t['qualifies'] = np.where(q, 'yes', 'no')
    t['chosen'] = 'no'
    t.loc[t.index[q][0] if q.any() else t.fee_over_value.idxmin(), 'chosen'] = 'yes'
    t.to_csv(path, index=False)
    print(f'268 saved attacks re-applied; transactions, rows and fees equal; largest score difference {worst:.1e}')
    print((t.n_operations_to_evasion < t.n_operations_saved).sum(), 'evade before their last operation')
    print('fee <= 10%:', (t.fee_over_value <= .1).sum(), ' no B:', (t.needed_B == 'no').sum(), ' both:', q.sum())
    print('V2_r2 below its threshold at CS-XGB evasion:', (t.V2_r2_score_at_evasion < tv).sum(), '; after all:',
          (t.V2_r2_score_after_all_operations < tv).sum())
    print(t[['n_operations_to_evasion', 'fees_to_evasion_BTC', 'fee_over_value', 'address_value_BTC']].describe().to_string())
    print(t[q].head(12).T.to_string())


if __name__ == '__main__':
    main()

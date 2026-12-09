# -*- coding: utf-8 -*-
# Task 11, step 3: one worked attack example. The first row (step, then address id) of the 500-row sample that CS-XGB and V2_r2
# alone both flag at the 1% level, that the saved D1 S2 K=10 attack on CS-XGB evades, and that the one on V2_r2 does not.
# The saved operations are re-applied one by one with src\attack\operations (no search); after each one the rows are rebuilt and
# scored with the two saved models. Checks: the last state equals the saved edges, rows and score of the attack; every state passes
# the checker. Real addresses and transaction ids are replaced by labels. Output: data\v13\attack_example.json.
import json
import os

from common import RSE_DATA, out

import numpy as np
import pandas as pd
from final.evalcommon import Data

LEVEL, K, B = 'fpr0.01', 10, 1_000_000


def apply(O, st, fees, op):
    k = op['op']
    if k == 'A1':
        r = (O.a1_receive_hop if op['variant'] == 'receive' else O.a1_spend_hop)(st, fees, op['tx'])
    elif k == 'A2':
        r = O.a2_split(st, fees, op['tx'], op['output'], op['m'])
    elif k == 'A3':
        r = O.a3_hop(st, fees, op['tx'], op['counterpart'])
    elif k == 'A4':
        r = O.a4_decoy(st, fees, op['amount_sat'], op['m'], op['block'])
    elif k == 'A5':
        r = O.a5_fee(st, fees, op['tx'], op['percentile'])
    else:
        r = O.a6_move(st, fees, op['tx'], op['to_block'])
    assert r is not None and json.loads(json.dumps(r[0].ops[-1])) == op, op
    return r[0]


def main():
    path = out('attack_example.json')
    d = Data()
    tc, tv = d.thr[('CS-XGB', LEVEL)], d.thr[('V2_r2 alone', LEVEL)]
    s = d.sample[['step', 'address', 'tree_index']].copy()
    for m, c in (('CS-XGB', 'c'), ('V2_r2 alone', 'v')):
        s[c + '0'] = pd.Series(d.scores[m], index=d.tree_index).loc[s.tree_index].values
        a = pd.read_csv(os.path.join(d.run_dir(m, 'S2'), 'attacks.csv'))
        s = s.merge(a[['step', 'address', 'attack_id', 'score_min']].rename(columns={'attack_id': c + '_id', 'score_min': c + '1'}),
                    on=['step', 'address'], how='left')
    ok = s[(s.c0 >= tc) & (s.v0 >= tv) & (s.c1 < tc) & (s.v1 >= tv)].sort_values(['step', 'address'])
    r = ok.iloc[0]
    print(f'{len(ok)} rows meet the conditions; the first is in step {r.step}')
    run = d.run_dir('CS-XGB', 'S2')
    att = pd.read_csv(os.path.join(run, 'attacks.csv')).set_index('attack_id').loc[int(r.c_id)]
    ops = json.loads(att.ops)

    from attack import operations as O
    from attack.feasibility import check, opening_need, paid_fee
    from attack.local_rebuild import extract_state
    from attack2.rebuild2 import rebuild_rows
    from attack2.search2 import touched_edges
    from features.address_features import FEATURE_NAMES
    from review.models import global_data
    from rse.views import load_booster
    G, _ = global_data('D1')
    bc, bv = (load_booster(os.path.join(RSE_DATA, 'models', f)) for f in ('V2_r0.json', 'V2_r2.json'))
    s0 = extract_state(G, r.address, int(r.step))
    open_a = opening_need(s0)
    states = [s0]
    for op in ops:
        states.append(apply(O, states[-1], G.fees, op))
        assert not check(s0, states[-1], K, B, opening_a=open_a, reserve=None)
    X = [rebuild_rows(G, [(st, st.attackers)]) for st in states]
    sc = [(bc.inplace_predict(x).astype(float), bv.inplace_predict(x).astype(float)) for x in X]
    # checks against the saved attack
    z = np.load(os.path.join(run, 'rows.npz'))
    k = z['attack_id'] == int(r.c_id)
    saved = {int(a): x for a, x in zip(z['role'][k], z['X'][k])}
    assert np.array_equal(saved[-1], X[0][0]) and all(np.array_equal(saved[j], x) for j, x in enumerate(X[-1]))
    assert len(saved) == len(X[-1]) + 1
    assert abs(sc[-1][0].max() - att.score_min) < 1e-12 and abs(sc[0][0][0] - r.c0) < 1e-12 and abs(sc[0][1][0] - r.v0) < 1e-12
    e = pd.read_csv(os.path.join(run, 'edges.csv'))
    e = e[e.attack_id == int(r.c_id)]
    mine = {tuple(x[:5]) for x in touched_edges(s0, states[-1], G)[0]}
    assert mine == set(zip(e.txId, e.address, e.direction, e.value_sat, e.block_number))
    assert paid_fee(s0, states[-1]) == att.extra_fee_sat
    print('final state equals the saved attack (edges, rows, score, fee)')

    # labels
    lab, txl = {r.address: 'addr_0'}, {}

    def A(x):
        if x not in lab:
            lab[x] = f'new_{x.rsplit("_n", 1)[1]}' if x.startswith('atk_') else f'addr_{sum(v.startswith("addr") for v in lab.values())}'
        return lab[x]

    def T(x):
        if x not in txl:
            txl[x] = f'new_tx_{x - 10_000_000_000}' if x >= 10_000_000_000 else f'tx_{sum(v.startswith("tx") for v in txl.values()) + 1}'
        return txl[x]

    btc = lambda v: round(v / 1e8, 8)  # noqa: E731
    lo = s0.block_range[0]

    def show(tx):
        return {'transaction': T(tx.txId), 'block_in_step': tx.block - lo,
                'inputs': [{'address': A(x), 'BTC': btc(v)} for x, v in tx.ins.items()],
                'outputs': [{'address': A(x), 'BTC': btc(v)} for x, v in tx.outs.items()], 'fee_BTC': btc(tx.fee)}

    def scores(j):
        st = states[j]
        o = {}
        for name, p, t in (('CS-XGB', sc[j][0], tc), ('V2_r2 alone', sc[j][1], tv)):
            o[name] = {'max_score': float(p.max()), 'threshold': t, 'flagged': bool(p.max() >= t),
                       'by_address': {A(x): float(v) for x, v in zip(st.attackers, p)}}
        return o

    orig_step = [show(tx) for tx in s0.txs.values() if tx.step == s0.t]
    res = {'selection': {'rule': 'first row of the 500-row task-8 sample by step, then address id, that CS-XGB and V2_r2 alone both '
                                 'flag at the 1% level, that S2 (D1, K=10) evades on CS-XGB and does not evade on V2_r2 alone',
                         'rows_meeting_the_rule': len(ok), 'step': int(r.step)},
           'setting': {'strategy': 'S2', 'donor': 'D1', 'K': K, 'B_BTC': B / 1e8, 'level': '1% validation FPR'},
           'clean_scores': scores(0), 'original_transactions_of_step': orig_step,
           'n_earlier_transactions': sum(tx.step < s0.t for tx in s0.txs.values()), 'operations': []}
    for j, op in enumerate(ops, 1):
        a, b = states[j - 1], states[j]
        ch = []
        for x, tx in b.txs.items():
            q = a.txs.get(x)
            if q is None or not tx.same_as(q):
                ch.append({'kind': 'new' if q is None else 'changed', 'before': None if q is None else show(q), 'after': show(tx)})
        p = {'A1': lambda: {'variant': op['variant']}, 'A2': lambda: {'split_output': A(op['output']), 'parts': op['m']},
             'A3': lambda: {'counterpart': A(op['counterpart'])}, 'A4': lambda: {'amount_BTC': btc(op['amount_sat']), 'm': op['m']},
             'A5': lambda: {'fee_percentile': op['percentile']}, 'A6': lambda: {'to_block_in_step': op['to_block'] - lo}}[op['op']]()
        if 'tx' in op:
            p['transaction'] = T(op['tx'])
        res['operations'].append({'number': j, 'type': op['op'], **p, 'new_attacker_addresses': [A(x) for x in op.get('new_addr', [])],
                                  'fee_change_BTC': btc(op['fee_sat']), 'fee_paid_so_far_BTC': btc(paid_fee(s0, b)),
                                  'transactions_created_or_changed': ch, 'scores_after': scores(j)})
    last = states[-1]
    res['result'] = {'operations': len(ops), 'new_transactions': last.n_new_tx, 'new_attacker_addresses': [A(x) for x in last.new_addresses],
                     'total_fee_BTC': btc(paid_fee(s0, last)), 'queries_of_the_search': int(att.queries), 'CS-XGB_evaded': True,
                     'V2_r2_evaded_by_this_attack': bool(sc[-1][1].max() < tv)}
    av = pd.read_csv(os.path.join(d.run_dir('V2_r2 alone', 'S2'), 'attacks.csv')).set_index('attack_id').loc[int(r.v_id)]
    res['attack_on_V2_r2'] = {'lowest_max_score': float(av.score_min), 'threshold': tv, 'success': False, 'queries': int(av.queries),
                              'operations_of_best_plan': int(av.iterations), 'stop': av.stop}
    x0, x1 = X[0][0], X[-1][0]
    ch = ~np.isclose(x0, x1, rtol=1e-9, atol=1e-12)
    res['address_features_addr_0'] = [{'feature': n, 'before': float(x0[i]), 'after': float(x1[i]), 'changed': bool(ch[i])}
                                      for i, n in enumerate(FEATURE_NAMES)]
    res['n_changed_address_features'] = int(ch[:55].sum())
    res['n_changed_transaction_mean_features'] = int(ch[55:].sum())
    txt = json.dumps(res, indent=1)
    assert r.address not in txt and not any(x in txt for x in lab if len(x) > 20) and not any(str(x) in txt for x in txl)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(txt)
    print(txt)


if __name__ == '__main__':
    main()

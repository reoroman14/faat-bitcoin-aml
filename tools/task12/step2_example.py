# -*- coding: utf-8 -*-
# Task 12, step 2b: the chosen address of data\v13\example_candidates.csv, described up to the operation after which CS-XGB scores below
# its 1% threshold. The saved operations are re-applied (no search). Absolute block numbers are given relative to the first block of the
# step. Usage: python step2_example.py          write data\v13\attack_example_v2.json
#              python step2_example.py --check  fresh re-application in a new process; must equal the saved file exactly
import json
import os
import sys

from t12 import B, K, LEVEL, OUT, RSE_DATA, apply, balance, needs_reserve, out
from step2_candidates import candidates

import numpy as np
import pandas as pd

NAME = 'attack_example_v2.json'
BLOCK_FEATURES = ('first_block_appeared_in', 'last_block_appeared_in', 'first_sent_block', 'first_received_block')


def build():
    from attack import operations as O
    from attack.feasibility import check, paid_fee
    from attack.local_rebuild import extract_state
    from attack2.rebuild2 import rebuild_rows
    from features.address_features import FEATURE_NAMES
    from final.evalcommon import Data
    from review.models import global_data
    from rse.views import load_booster
    t = pd.read_csv(os.path.join(OUT, 'example_candidates.csv'))
    i = int(t.index[t.chosen == 'yes'][0])
    row = t.loc[i]
    d = Data()
    ok, tc, tv = candidates(d)
    r = ok.loc[i]
    n = int(row.n_operations_to_evasion)
    q = pd.read_csv(os.path.join(d.run_dir('CS-XGB', 'S2'), 'attacks.csv')).set_index('attack_id').loc[int(r.c_id)]
    ops = json.loads(q.ops)[:n]
    G, _ = global_data('D1')
    bc, bv = (load_booster(os.path.join(RSE_DATA, 'models', f)) for f in ('V2_r0.json', 'V2_r2.json'))
    s0 = extract_state(G, r.address, int(r.step))
    op, start, peak, end = balance(s0)
    states = [s0]
    for o in ops:
        states.append(apply(O, states[-1], G.fees, o))
        assert not check(s0, states[-1], K, B, opening_a=op, reserve=None)
    X = [rebuild_rows(G, [(st, st.attackers)]) for st in states]
    sc = [(bc.inplace_predict(x).astype(float), bv.inplace_predict(x).astype(float)) for x in X]
    last = states[-1]
    lab, txl = {r.address: 'addr_0'}, {}

    def A(x):
        if x not in lab:
            lab[x] = f'new_{x.rsplit("_n", 1)[1]}' if x.startswith('atk_') else f'addr_{sum(v.startswith("addr") for v in lab.values())}'
        return lab[x]

    def T(x):
        if x not in txl:
            txl[x] = f'new_tx_{x - 10_000_000_000}' if x >= 10_000_000_000 else f'tx_{sum(v.startswith("tx") for v in txl.values()) + 1}'
        return txl[x]

    btc = lambda v: round(int(v) / 1e8, 8)  # noqa: E731
    lo = s0.block_range[0]

    def show(tx):
        return {'transaction': T(tx.txId), 'block_in_step': int(tx.block - lo), 'fee_BTC': btc(tx.fee),
                'inputs': [{'address': A(x), 'BTC': btc(v)} for x, v in tx.ins.items()],
                'outputs': [{'address': A(x), 'BTC': btc(v)} for x, v in tx.outs.items()]}

    def scores(j):
        return {name: {'max_score': float(p.max()), 'threshold': th, 'flagged': bool(p.max() >= th),
                       'by_address': {A(x): float(v) for x, v in zip(states[j].attackers, p)}}
                for name, p, th in (('CS-XGB', sc[j][0], tc), ('V2_r2 alone', sc[j][1], tv))}

    names = list(FEATURE_NAMES) + [f'transaction_mean_{k + 1}' for k in range(X[0].shape[1] - len(FEATURE_NAMES))]

    def feats(x):
        return {m: float(v) - (lo if m in BLOCK_FEATURES and v > 0 else 0) for m, v in zip(names, x)}

    orig = sorted([tx for tx in s0.txs.values() if tx.step == s0.t], key=lambda x: (x.block, x.txId))
    av = pd.read_csv(os.path.join(d.run_dir('V2_r2 alone', 'S2'), 'attacks.csv')).set_index('attack_id').loc[int(r.v_id)]
    ch = ~np.isclose(X[0][0], X[-1][0], rtol=1e-9, atol=1e-12)
    res = {'selection': {'candidate': row.address, 'step': int(r.step), 'candidates': len(t), 'qualifying': int((t.qualifies == 'yes').sum()),
                         'rule': 'first by step and address id with fees up to evasion at most 10% of the address value and B not needed'},
           'setting': {'strategy': 'S2', 'donor': 'D1', 'K': K, 'B_BTC': B / 1e8, 'level': '1% validation FPR'},
           'address_value': {'address_value_BTC': btc(peak), 'opening_balance_BTC': btc(op), 'balance_start_of_step_BTC': btc(start),
                             'balance_end_of_step_BTC': btc(end)},
           'earlier_transactions': sum(tx.step < s0.t for tx in s0.txs.values()),
           'original_transactions_of_step': [show(tx) for tx in orig], 'clean_scores': scores(0), 'operations': []}
    for j, o in enumerate(ops, 1):
        a, b = states[j - 1], states[j]
        res['operations'].append({
            'number': j, 'type': o['op'], 'new_attacker_addresses': [A(x) for x in o.get('new_addr', [])],
            'transactions_created_or_changed': [{'kind': 'changed' if x in a.txs else 'new', 'before': show(a.txs[x]) if x in a.txs else None,
                                                 'after': show(tx)} for x, tx in b.txs.items() if x not in a.txs or not tx.same_as(a.txs[x])],
            'fee_paid_so_far_BTC': btc(paid_fee(s0, b)), 'scores_after': scores(j)})
    fee = paid_fee(s0, last)
    res['result'] = {'operations': n, 'operations_in_saved_attack': int(q.iterations), 'new_transactions': last.n_new_tx,
                     'total_fee_BTC': btc(fee), 'fee_over_value': fee / peak, 'needed_B': needs_reserve(s0, last, op),
                     'queries_of_the_whole_saved_search': int(q.queries)}
    res['attack_on_V2_r2'] = {'success': False, 'lowest_max_score': float(av.score_min), 'threshold': tv, 'queries': int(av.queries),
                              'operations_of_best_plan': int(av.iterations)}
    res['n_changed_address_features'] = int(ch[:len(FEATURE_NAMES)].sum())
    res['n_changed_transaction_mean_features'] = int(ch[len(FEATURE_NAMES):].sum())
    res['block_features_relative_to_first_block_of_step'] = list(BLOCK_FEATURES)
    res['features'] = {'addr_0_before': feats(X[0][0]), **{A(x) + '_after': feats(v)
                                                           for x, v in zip(last.attackers, X[-1])}}
    # consistency with the candidate table
    assert abs(sc[-1][0].max() - row['CS-XGB_score_at_evasion']) < 1e-12 and abs(sc[-1][1].max() - row.V2_r2_score_at_evasion) < 1e-12
    assert abs(fee / 1e8 - row.fees_to_evasion_BTC) < 1e-12 and (row.needed_B == 'yes') == res['result']['needed_B']
    txt = json.dumps(res, indent=1)
    assert not any(x in txt for x in lab) and not any(f'"{x}"' in txt or f' {x},' in txt for x in txl)
    return txt, r, G, s0, last


def main():
    if '--check' in sys.argv:
        saved = open(os.path.join(OUT, NAME), encoding='utf-8').read()
        txt = build()[0]
        a, b = json.loads(saved), json.loads(txt)
        for k in a:
            print(f'{k}: {"equal" if a[k] == b[k] else "DIFFERENT"}')
        assert saved == txt
        print('fresh re-application equals the saved file exactly (transactions, features, scores, fee)')
        return
    path = out(NAME)
    txt, r, G, s0, _ = build()
    open(path, 'w', encoding='utf-8').write(txt)
    # could the numbers identify the address? Uniqueness inside the dataset's edge table
    from attack.data import load_edges
    e = load_edges()
    print(list(e.columns), len(e))
    me = e[(e.address == r.address) & (e.time_step == s0.t)]
    print('lines of the address:', len(me))
    vcol = [c for c in e.columns if 'value' in c][0]
    bcol = [c for c in e.columns if 'block' in c][0]
    for x in me.itertuples():
        same = e[(e[vcol] == getattr(x, vcol))]
        print(x.direction, 'same amount:', same.address.nunique(), 'addresses; same amount and block:',
              same[same[bcol] == getattr(x, bcol)].address.nunique(), '; same block only:', e[e[bcol] == getattr(x, bcol)].address.nunique())


if __name__ == '__main__':
    main()

# -*- coding: utf-8 -*-
# Task 12, step 1: fee of every successful attack of data\v13\attack_costs.csv against the value of the attacked address.
# The saved operations are re-applied to the original transactions (no search); new transactions and fee must equal the saved ones.
#   address_value_BTC        highest balance of the address in the attacked step in the balance record of the funding check (C10),
#                            before the attack and without the reserve B (common.balance)
#   opening_balance_BTC      the opening balance itself (feasibility.opening_need), the number handed to the funding check
#   balance_start_of_step_BTC, balance_end_of_step_BTC   the same record at the start and the end of the step
#   needed_B                 yes if the change fails the funding check with reserve 0
# Output: data\v13\attack_costs_vs_value.csv (lines in the order of attack_costs.csv).
import json
import os
import time

from t12 import MODELS, OUT, balance, needs_reserve, out, run_attacks, apply

import numpy as np
import pandas as pd


def main():
    path = out('attack_costs_vs_value.csv')
    from attack import operations as O
    from attack.feasibility import paid_fee
    from attack.local_rebuild import extract_state
    from final.evalcommon import Data
    from review.models import global_data
    t0 = time.time()
    d = Data()
    G, _ = global_data('D1')
    cache, rows = {}, []
    for m in MODELS:
        for S in ('S1', 'S2', 'S3', 'S4'):
            _, at = run_attacks(d, m, S)
            for r in at.itertuples():
                k = (r.address, r.step)
                if k not in cache:
                    s0 = extract_state(G, r.address, int(r.step))
                    cache[k] = (s0, balance(s0))
                s0, (op, start, peak, end) = cache[k]
                assert op == r.opening_a_sat
                st = s0
                for o in json.loads(r.ops):
                    st = apply(O, st, G.fees, o)
                assert paid_fee(s0, st) == r.extra_fee_sat and st.n_new_tx == r.n_new_tx and len(st.ops) == r.iterations
                val = sum(sum(x.outs.values()) for x in st.txs.values() if x.kind == 'new')
                rows.append((m, 'S4 (Q=1,000)' if S == 'S4' else S, r.step, r.iterations, r.n_new_tx, r.extra_fee_sat, val, op, start,
                             peak, end, needs_reserve(s0, st, op)))
            print(m, S, len(at), f'{time.time() - t0:.0f} s', flush=True)
    c = pd.read_csv(os.path.join(OUT, 'attack_costs.csv'))
    x = pd.DataFrame(rows, columns=['model', 'strategy', 'step', 'n_operations', 'n_new_transactions', 'fee', 'val', 'op', 'start',
                                    'peak', 'end', 'nb'])
    assert len(c) == len(x) == 5298
    for k in ('model', 'strategy', 'step', 'n_operations', 'n_new_transactions'):
        assert (c[k].values == x[k].values).all(), k
    assert np.allclose(c.total_fee_BTC, x.fee / 1e8, rtol=0, atol=1e-9) and np.allclose(c.total_value_moved_BTC, x.val / 1e8, rtol=0, atol=1e-9)
    assert (x.peak > 0).all()
    c['address_value_BTC'] = x.peak / 1e8
    c['opening_balance_BTC'] = x.op / 1e8
    c['balance_start_of_step_BTC'] = x.start / 1e8
    c['balance_end_of_step_BTC'] = x.end / 1e8
    c['fee_over_value'] = x.fee / x.peak
    c['fee_above_value'] = np.where(x.fee > x.peak, 'yes', 'no')
    c['needed_B'] = np.where(x.nb, 'yes', 'no')
    c.to_csv(path, index=False, float_format='%.8f')
    print('5,298 attacks re-applied; keys, fees and values equal attack_costs.csv;', len(cache), 'addresses')


if __name__ == '__main__':
    main()

# -*- coding: utf-8 -*-
# Task 11, step 4: cost of every successful attack at the 1% level (S1, S2, S3 and S4 with Q = 1,000; K = 10, D1, 500-row
# sample), from the saved attacks.csv / edges.csv. The cost is that of the saved final plan of the attack.
#   total_fee_BTC          extra fee paid (fees of new transactions plus fee increases of original ones)
#   total_value_moved_BTC  sum of the outputs of the attack's new transactions (coins that pass through k new transactions
#                          are counted k times); 0 if the attack adds no transaction
#   value_changed_tx_BTC   sum of the outputs of the original transactions the attack changed (they would have moved anyway)
# Checks: number of successes and mean fee equal task 10 (step5.csv). Output: data\v13\attack_costs.csv.
import os

from common import MODELS, REVIEW_ATTACKS, REVIEW_EVAL, out

import numpy as np
import pandas as pd
from final.evalcommon import Data, short

LEVEL = 'fpr0.01'


def main():
    path = out('attack_costs.csv')
    d = Data()
    s5 = pd.read_csv(os.path.join(REVIEW_EVAL, 'step5.csv'))
    s5 = s5[s5.level == LEVEL].set_index(['model', 'setting'])
    res = []
    for m in MODELS:
        t = d.thr[(m, LEVEL)]
        sc = pd.Series(d.scores[m], index=d.tree_index)
        for S in ('S1', 'S2', 'S3', 'S4'):
            p = os.path.join(REVIEW_ATTACKS, f's4_{short(m)}_K10') if S == 'S4' else d.run_dir(m, S)
            a = pd.read_csv(os.path.join(p, 'attacks.csv'))
            if S == 'S4':
                a = a[(a.level == LEVEL) & a.success & (a.queries <= 1000)]
            else:
                a = a[(sc.loc[a.tree_index].values >= t) & (a.score_min < t)]
            e = pd.read_csv(os.path.join(p, 'edges.csv'), usecols=['attack_id', 'txId', 'direction', 'value_sat', 'status'])
            e = e[e.attack_id.isin(a.attack_id) & (e.direction == 'out')]
            vn = e[e.status == 'new'].groupby('attack_id').value_sat.sum()
            vc = e[e.status != 'new'].groupby('attack_id').value_sat.sum()
            nt = e[e.status == 'new'].groupby('attack_id').txId.nunique()
            assert (nt.reindex(a.attack_id).fillna(0).values == a.n_new_tx.values).all(), (m, S)
            x = pd.DataFrame({'model': m, 'strategy': 'S4 (Q=1,000)' if S == 'S4' else S, 'step': a.step.values,
                              'n_operations': a.iterations.values, 'n_new_transactions': a.n_new_tx.values,
                              'total_fee_BTC': a.extra_fee_sat.values / 1e8,
                              'total_value_moved_BTC': vn.reindex(a.attack_id).fillna(0).values / 1e8,
                              'value_changed_tx_BTC': vc.reindex(a.attack_id).fillna(0).values / 1e8})
            r = s5.loc[(m, 'S4 Q=1000' if S == 'S4' else S)]
            assert len(x) == round(r.success * r.attacked_rows), (m, S)
            assert not len(x) or abs(x.total_fee_BTC.mean() - r.mean_fee_BTC) < 1e-12, (m, S)
            res.append(x)
    r = pd.concat(res, ignore_index=True)
    r.to_csv(path, index=False, float_format='%.8f')
    g = r.groupby(['model', 'strategy'], sort=False)
    q = g.agg(n=('step', 'size'), ops=('n_operations', 'median'), ntx=('n_new_transactions', 'median'),
              fee_med=('total_fee_BTC', 'median'), fee_q1=('total_fee_BTC', lambda v: v.quantile(.25)),
              fee_q3=('total_fee_BTC', lambda v: v.quantile(.75)), fee_max=('total_fee_BTC', 'max'),
              val_med=('total_value_moved_BTC', 'median'), val_q3=('total_value_moved_BTC', lambda v: v.quantile(.75)),
              val_max=('total_value_moved_BTC', 'max'), val0=('total_value_moved_BTC', lambda v: (v == 0).sum()))
    print(len(r), 'successful attacks; counts and mean fees equal task 10')
    print(q.round(5).to_string())
    print(r.groupby('strategy')[['n_operations', 'n_new_transactions', 'total_fee_BTC', 'total_value_moved_BTC']].median())
    print((r.total_fee_BTC > 0.01).sum(), 'above the budget;', (r.n_new_transactions > 10).sum(), 'above K')


if __name__ == '__main__':
    main()

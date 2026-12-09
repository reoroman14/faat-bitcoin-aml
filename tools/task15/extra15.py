# -*- coding: utf-8 -*-
# Task 15: the 10 features of V2_x4 with the largest mean positive XGBoost contribution on its subset (as task 14), and the operations in
# all FAAT training attacks of V2_x4 (task-7 rounds 1 and 2 as in tools\task14\faat_mix, rounds 3 and 4 of task 15).
# Output: data\v16\top_contributions.csv, training_mix.csv. Refuses to overwrite.
import json
import os
import sys
from collections import Counter

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task15')
from t15 import ATTACKS16, RSE, SUB_X4, V16, booster, feature_names, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xgboost as xgb  # noqa: E402


def main():
    outs = [os.path.join(V16, 'top_contributions.csv'), os.path.join(V16, 'training_mix.csv')]
    refuse_if_exists(*outs)
    import store
    from attack2.rebuild2 import rebuild_rows
    s, G = pd.read_csv(SUB_X4), store.load()
    X = np.vstack([rebuild_rows(G, [(store.state(r.tree_index, G), [r.address])]) for r in s.itertuples()])
    b = booster('v2x4', 4)
    assert np.abs(b.inplace_predict(X).astype(np.float64) - s.score_clean.values).max() < 1e-12
    C = b.predict(xgb.DMatrix(X), pred_contribs=True).astype(np.float64)[:, :237]
    P, nm = np.maximum(C, 0).mean(0), feature_names()
    o = np.argsort(-P)[:10]
    t = pd.DataFrame({'rank': range(1, 11), 'feature': [nm[i] for i in o], 'mean_positive_contribution': P[o], 'mean_contribution': C.mean(0)[o],
                      'share_of_rows_positive': (C > 0).mean(0)[o]})
    t.to_csv(outs[0], index=False)
    rec = []
    R = {'rounds 1 and 2 (task 7)': [os.path.join(RSE, 'attacks', x) for x in ('r1_v2_fit', 'r1_rse_fit', 'r2_v2_fit', 'r2_rse_fit')],
         'round 3': [os.path.join(ATTACKS16, f'x3_{x}') for x in ('fit', 'beam')], 'round 4': [os.path.join(ATTACKS16, f'x4_{x}') for x in ('fit', 'beam')]}
    R['all rounds'] = sum(R.values(), [])
    for k, ds in R.items():
        a = pd.concat([pd.read_csv(os.path.join(d, 'attacks.csv'), usecols=['iterations', 'ops']) for d in ds])
        a = a[a.iterations >= 1]
        ops = [o for x in a.ops for o in json.loads(x)]
        n, e = Counter(o['op'] for o in ops), Counter(o['op'] for o in ops if 'ext' in o)
        rec.append({'attacks': k, 'attacks_with_operations': len(a), 'operations': len(ops), **{f'share_{x}': n[x] / len(ops) for x in ('A1', 'A2', 'A3', 'A4', 'A5', 'A6')},
                    'share_extended_values': sum(e.values()) / len(ops), 'share_one_operation': (a.iterations == 1).mean(),
                    'mean_operations': a.iterations.mean()})
    pd.DataFrame(rec).to_csv(outs[1], index=False)
    print(t.round(4).to_string())
    print(pd.DataFrame(rec).round(3).T.to_string())


if __name__ == '__main__':
    main()

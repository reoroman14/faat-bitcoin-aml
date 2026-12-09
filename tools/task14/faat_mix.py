# -*- coding: utf-8 -*-
# Task 14, part 2: (a) operation types and parameter values of the FAAT training attacks, from the saved task-7 runs (nothing is
# rerun): the four runs whose final rows are in the training set of V2_r2 (r1_v2_fit, r1_rse_fit, r2_v2_fit, r2_rse_fit; attacks with
# at least one operation, all budgets). The task-7 search uses the task-5 candidate generator (src\attack\search.candidates).
# (b) the 10 features with the largest mean positive XGBoost contribution of V2_r2 alone on the subset; the contributions of every
# row go to data\v15\work\contributions.npz (used by the search of part 2).
# Output: data\v15\faat_training_attack_mix.csv, top_contributions.csv. Refuses to overwrite.
import json
import os
import sys
from collections import Counter

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task14')
from t14 import MODELS, RSE, SUBSET, TARGET, V15, WORK, feature_names, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xgboost as xgb  # noqa: E402

RUNS = ('r1_v2_fit', 'r1_rse_fit', 'r2_v2_fit', 'r2_rse_fit')


def pos_txt(b, rng, lo, hi):
    n = (lo + hi) // 2
    return 'first block of the step' if b == lo else 'middle block' if b == n else 'last block of the step' if b == hi else 'other block'


def mix():
    from attack.data import load_edges
    e = load_edges()
    br = e.groupby('time_step').block_number.agg(['min', 'max'])
    c, n_att, kb = Counter(), Counter(), Counter()
    for run in RUNS:
        a = pd.read_csv(os.path.join(RSE, 'attacks', run, 'attacks.csv'))
        a = a[a.iterations >= 1]
        n_att[run] = len(a)
        for k, v in a.groupby(['K', 'B_sat']).size().items():
            kb[k] += v
        for r in a[['ops', 'step', 'address', 'n_new_tx', 'extra_fee_sat']].itertuples():
            lo, hi = br.loc[r.step, 'min'], br.loc[r.step, 'max']
            ops = json.loads(r.ops)
            c[('attack', 'number of operations', len(ops))] += 1
            c[('attack', 'number of new transactions', int(r.n_new_tx))] += 1
            for o in ops:
                k = o['op']
                c[(k, 'operation', 'all')] += 1
                if k == 'A1':
                    c[(k, 'variant', o['variant'])] += 1
                elif k == 'A2':
                    c[(k, 'number of parts m', o['m'])] += 1
                    c[(k, 'split ratio', 'equal parts')] += 1
                    c[(k, 'split output', "the attacked address's change" if o['output'] == r.address else 'a hop address')] += 1
                elif k == 'A4':
                    c[(k, 'amount (satoshi)', o['amount_sat'])] += 1
                    c[(k, 'number of new addresses m', o['m'])] += 1
                    c[(k, 'amount x m', f"{o['amount_sat']} x {o['m']}")] += 1
                    c[(k, 'block', pos_txt(o['block'], None, lo, hi) + ' (always the first or last block of the address)')] += 1
                elif k == 'A5':
                    c[(k, 'fee percentile', o['percentile'])] += 1
                elif k == 'A6':
                    c[(k, 'block', pos_txt(o['to_block'], None, lo, hi))] += 1
    tot = sum(v for k, v in c.items() if k[1] == 'operation')
    rec = []
    for (op, par, val), v in c.items():
        base = tot if par == 'operation' else sum(n_att.values()) if op == 'attack' else c[(op, 'operation', 'all')]
        rec.append({'operation': op, 'parameter': 'share of all operations' if par == 'operation' else par, 'value': val, 'count': v,
                    'share': v / base})
    for (K, B), v in kb.items():
        rec.append({'operation': 'attack', 'parameter': 'budget', 'value': f'K={K}, B={B / 1e8} BTC', 'count': v,
                    'share': v / sum(n_att.values())})
    for r, v in n_att.items():
        rec.append({'operation': 'attack', 'parameter': 'source run', 'value': r, 'count': v, 'share': v / sum(n_att.values())})
    d = pd.DataFrame(rec)
    d['_v'] = d['value'].map(lambda x: (0, x, '') if isinstance(x, (int, np.integer)) else (1, 0, str(x)))
    return d.sort_values(['operation', 'parameter', '_v']).drop(columns='_v').reset_index(drop=True)


def contributions():
    from rse.views import load_booster
    import slim
    from attack2.rebuild2 import rebuild_rows
    s = pd.read_csv(SUBSET)
    G = slim.load()
    X = np.vstack([rebuild_rows(G, [(G.s0[(r.address, r.step)], [r.address])]) for r in s.itertuples()])
    b = load_booster(os.path.join(RSE, 'models', MODELS[TARGET][1].split(':')[1]), 4)
    d = np.abs(b.inplace_predict(X).astype(np.float64) - s.score_clean.values).max()
    print('largest difference between the rebuilt clean scores and subset.csv (csv rounding):', d)
    assert d < 1e-12
    C = b.predict(xgb.DMatrix(X), pred_contribs=True).astype(np.float64)
    m = b.inplace_predict(X, predict_type='margin')
    assert np.abs(C.sum(1) - m).max() < 1e-2
    C = C[:, :237]
    np.savez(os.path.join(WORK, 'contributions.npz'), tree_index=s.tree_index.values, contrib=C)
    P = np.maximum(C, 0)
    o = np.argsort(-P.mean(0))[:10]
    nm = feature_names()
    return pd.DataFrame({'rank': np.arange(1, 11), 'feature': [nm[i] for i in o], 'column': o,
                         'kind': ['address feature' if i < 55 else 'transaction feature (mean)' for i in o],
                         'mean_positive_contribution': P.mean(0)[o], 'mean_contribution': C.mean(0)[o],
                         'share_of_rows_positive': (C > 0).mean(0)[o],
                         'share_of_all_positive_contribution': P.mean(0)[o] / P.mean(0).sum()})


def main():
    outs = [os.path.join(V15, f) for f in ('faat_training_attack_mix.csv', 'top_contributions.csv')]
    refuse_if_exists(*outs)
    t = contributions()
    d = mix()
    d.to_csv(outs[0], index=False)
    t.to_csv(outs[1], index=False)
    print(d.to_string(), '\n')
    print(t.to_string())


if __name__ == '__main__':
    main()

# -*- coding: utf-8 -*-
# Task 9, step 1: check the GraphSAGE rescorer on UNMODIFIED edges against the saved predictions (seed given).
#   A. full path: every step graph 31..49 rebuilt from the original edge table (data\attacks\cache\edges.pkl) and scored
#      with the PyG model; all labelled validation and test rows compared with data\final\sage\seed<s>\pred.npz.
#   B. fast path (attack-time rescorer, no touched transaction): 200 random labelled rows of every step 31..49
#      (RandomState(1)).
#   C. fast path through the attack interface (state extraction + 237-feature rebuild) on the 500 sampled rows.
# Usage: python sage_check.py <seed>; output data\final\sage\check_seed<s>.json (refuses to overwrite).
import json
import os
import sys
import time

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from final.common import RSE_DATA, ROBUST, SAGE, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def summary(name, a, b):
    d = np.abs(np.asarray(a) - np.asarray(b))
    r = {'rows': len(d), 'max_abs_diff': float(d.max()), 'decisions_differing': int(((a >= 0.5) != (b >= 0.5)).sum())}
    print(name, r, flush=True)
    return r


def main():
    seed = int(sys.argv[1])
    out = os.path.join(SAGE, f'check_seed{seed}.json')
    refuse_if_exists(out)
    from attack.data import load_edges
    from attack.local_rebuild import extract_state
    from final.sage import SageScorer, full_scores_from_edges, load_net
    from robust.models import global_data
    c = np.load(os.path.join(RSE_DATA, 'base_components.npz'), allow_pickle=False)
    pred = np.load(os.path.join(SAGE, f'seed{seed}', 'pred.npz'))['prob']
    step = c['step'].astype('int64')
    net, sc = load_net(seed), SageScorer(seed)
    e = load_edges()
    rng = np.random.RandomState(1)
    A, B = [], []
    for t in range(31, 50):
        k = np.where(step == t)[0]
        ad = c['address'][k].tolist()
        A.append((full_scores_from_edges(net, e[e.time_step == t], t, ad, _rows(t, ad), sc.mn, sc.sc), pred[k]))
        j = rng.choice(len(k), min(200, len(k)), replace=False)
        g = sc.step(t)
        B.append((np.array([sc.score_delta(g, [], [ad[i]], _rows(t, [ad[i]]))[0] for i in j]), pred[k[j]]))
    res = {'A_full_rebuild': summary('A', *[np.concatenate(x) for x in zip(*A)]),
           'B_fast_rescorer': summary('B', *[np.concatenate(x) for x in zip(*B)])}
    G, _ = global_data()
    s = pd.read_csv(os.path.join(ROBUST, 'targets', 'sample.csv'))
    p = pd.Series(pred, index=c['tree_index'])
    t0, v = time.time(), []
    for r in s.itertuples():
        s0 = extract_state(G, r.address, r.step)
        v.append(sc.score(G, s0, [s0])[0][1]['score'][0])
    res['C_attack_interface'] = summary('C', np.array(v), p.loc[s.tree_index.values].values)
    res['C_seconds_per_state'] = (time.time() - t0) / len(s)
    print(res['C_seconds_per_state'])
    json.dump(res, open(out, 'w'), indent=1)


_XC = {}


def _rows(t, ads):
    from final.sage import load_step
    if t not in _XC:
        _XC.clear()
        d = load_step(t)
        _XC[t] = (d['Xaddr'], {a: i for i, a in enumerate(d['addr'].tolist())})
    X, pos = _XC[t]
    return X[[pos[a] for a in ads]]


if __name__ == '__main__':
    main()

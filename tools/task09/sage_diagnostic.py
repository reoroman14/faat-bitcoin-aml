# -*- coding: utf-8 -*-
# Task 9, step 1 (diagnostic only, nothing is tuned with it): why is GraphSAGE hard to evade, and does it matter that the
# feature rows of the counterpart addresses keep their pre-attack values (the task 6-8 convention)?
#   A. node degree (number of linked addresses) of the attacked address for evaded and not evaded rows (S2, K=10).
#   B. 100 random S2 K=10 attacks (RandomState(1)) with at least one change: the 237-feature rows of EVERY address of a
#      touched transaction are recomputed on the modified edge table (55 wallet features with the task-4 builder, 182
#      means with own / donor vectors), the whole step graph is rebuilt and rescored with the PyG model, and the max
#      score over the attacker addresses and the decision are compared with the saved ones.
# Output: data\final\sage\diagnostic.json, diagnostic_counterparts.csv. Refuses to overwrite.
import json
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from final.common import ATTACKS, SAGE, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402


def main():
    outs = [os.path.join(SAGE, 'diagnostic.json'), os.path.join(SAGE, 'diagnostic_counterparts.csv')]
    refuse_if_exists(*outs)
    from attack.data import load_pair_order
    from attack.local_rebuild import GlobalData, NEW_ORDER_BASE, csv_round_trip
    from attack.replay import load_run, replay
    from features.address_features import build_address_features
    from final.sage import full_scores_from_edges, load_net, load_scaler, load_step
    from rse.replay_score import SavedRun
    run = os.path.join(ATTACKS, 'sage_S2_K10')
    tables = load_run(run)
    att = tables['attacks']
    f = att[att.flag_own].copy()
    deg = []
    for t, g in f.groupby('step'):
        C = sp.load_npz(os.path.join(SAGE, 'graphs', f'step_{t:02d}.npz'))
        pos = {a: k for k, a in enumerate(load_step(t)['addr'].tolist())}
        dg = np.diff(C.indptr)
        deg.append(pd.Series([dg[pos[a]] for a in g.address], index=g.index))
    f['degree'] = pd.concat(deg)
    info = {'A_degree': {('evaded' if k else 'not_evaded'): {q: float(v) for q, v in
                         g.degree.describe(percentiles=[.25, .5, .75]).items()} for k, g in f.groupby('success')}}
    f['bin'] = pd.cut(f.degree, [0, 2, 5, 20, 100, 1e9], labels=['1-2', '3-5', '6-20', '21-100', '>100'])
    info['A_success_by_degree'] = {str(k): [len(g), float(g.success.mean()) if len(g) else None]
                                   for k, g in f.groupby('bin', observed=False)}
    G = GlobalData()
    po = load_pair_order()
    order = dict(zip(zip(po['address'].values, po['txId'].values), po['order'].values))
    net, (mn, sc) = load_net(1), load_scaler()
    ids = np.sort(np.random.RandomState(1).choice(att.attack_id[att.iterations >= 1].values, 100, replace=False))
    sr = SavedRun(run, ids)
    recs = []
    for aid in ids:
        mod, _, r = replay(tables, aid, G.edges)
        a, t = r['address'], int(r['step'])
        atk = [a] + json.loads(r['new_addresses'])
        ae = tables['edges'][tables['edges'].attack_id == aid]
        touched = set(ae.txId.astype('int64'))
        # addresses of the touched transactions before or after the attack that still have an edge in step t
        mt = mod[mod.time_step == t]
        cp = set(ae.address) | set(G.edges.address.values[np.concatenate([G.tx_rows[x] for x in touched if x in G.tx_rows]
                                                                          or [np.zeros(0, int)]).astype(int)])
        cp = sorted((cp - set(atk)) & set(mt.address))
        ads = atk + cp
        dl = sr.donor_list.get(int(aid), {})
        W = build_address_features(mod, cutoff=t, addresses=ads).values
        M = []
        for x in ads:
            txs = pd.unique(mt.loc[mt.address == x, 'txId'])
            key = sorted(txs, key=lambda tx: order.get((x, int(tx)), NEW_ORDER_BASE + int(tx)))
            M.append(np.vstack([G.tx_X[G.tx_pos[np.asarray(dl[int(tx)], dtype=np.int64)].values].mean(axis=0)
                                if int(tx) in dl else G.tx_X[G.tx_pos[int(tx)]] for tx in key]).mean(axis=0))
        R = np.hstack([W, csv_round_trip(np.vstack(M))])
        p = full_scores_from_edges(net, mt, t, ads, R, mn, sc)[:len(atk)].max()
        recs.append({'attack_id': int(aid), 'step': t, 'counterparts': len(cp), 'score_saved': r['score_min'],
                     'score_full_recompute': p, 'evaded_saved': bool(r['score_min'] < 0.5), 'evaded_full': bool(p < 0.5)})
    d = pd.DataFrame(recs)
    d.to_csv(outs[1], index=False)
    info['B'] = {'attacks': len(d), 'evaded_saved': int(d.evaded_saved.sum()), 'evaded_full': int(d.evaded_full.sum()),
                 'decisions_differing': int((d.evaded_saved != d.evaded_full).sum()),
                 'saved_only': int((d.evaded_saved & ~d.evaded_full).sum()),
                 'full_only': int((~d.evaded_saved & d.evaded_full).sum()),
                 'median_abs_diff': float((d.score_saved - d.score_full_recompute).abs().median()),
                 'max_abs_diff': float((d.score_saved - d.score_full_recompute).abs().max())}
    json.dump(info, open(outs[0], 'w'), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == '__main__':
    main()

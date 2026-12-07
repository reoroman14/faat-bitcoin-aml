# -*- coding: utf-8 -*-
# Task 9, step 1 (sensitivity, not part of the main tables): every saved K=10 attack on GraphSAGE (S1, S2, S3) rescored
# with the 237-feature rows of EVERY address of a touched transaction recomputed on the modified edge table (the main
# tables keep the pre-attack rows of the counterparts, as tasks 6-8 do for SGNN). The search itself is not repeated, so
# this is still not the strongest attack under the full recomputation. Same computation as sage_diagnostic.py part B.
# Usage: python sage_sensitivity.py <S1|S2|S3>; output data\final\sage\sensitivity_<S>.csv. Refuses to overwrite.
import json
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from final.common import ATTACKS, SAGE, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def main():
    S = sys.argv[1]
    out = os.path.join(SAGE, f'sensitivity_{S}.csv')
    refuse_if_exists(out)
    import torch
    torch.set_num_threads(2)
    from attack.data import load_pair_order
    from attack.local_rebuild import GlobalData, NEW_ORDER_BASE, csv_round_trip
    from attack.replay import load_run, replay
    from features.address_features import build_address_features
    from final.sage import full_scores_from_edges, load_net, load_scaler
    from rse.replay_score import SavedRun
    run = os.path.join(ATTACKS, f'sage_{S}_K10')
    tables = load_run(run)
    att = tables['attacks']
    G = GlobalData()
    po = load_pair_order()
    order = dict(zip(zip(po['address'].values, po['txId'].values), po['order'].values))
    net, (mn, sc) = load_net(1), load_scaler()
    ids = att.attack_id[att.iterations >= 1].values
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
        recs.append({'attack_id': int(aid), 'address': a, 'step': t, 'counterparts': len(cp), 'score_saved': r['score_min'],
                     'score_full_recompute': p, 'evaded_saved': bool(r['score_min'] < 0.5), 'evaded_full': bool(p < 0.5)})
    d = pd.DataFrame(recs)
    d.to_csv(out, index=False)
    print(S, len(d), 'attacks with a change; evaded saved', int(d.evaded_saved.sum()), 'full', int(d.evaded_full.sum()))


if __name__ == '__main__':
    main()

# -*- coding: utf-8 -*-
# Task 9 (sensitivity, not part of the main tables): the saved task-8 S2 K=10 attacks on SGNN and on RSE main rescored
# with the 237-feature rows of EVERY address of a touched transaction recomputed on the modified edge table, instead of
# keeping the pre-attack rows of the counterparts (the convention of tasks 6-8). Only the SGNN view sees the rows of other
# addresses; V2 and V3 of the attacker addresses do not change. The search is not repeated.
# Check: the same code without the counterpart rows reproduces the saved score.
# Usage: python sgnn_sensitivity.py <sgnn|rse_main>; output data\final\eval\counterparts_<model>.csv. Refuses to overwrite.
import json
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from final.common import EVAL, ROBUST, RSE_DATA, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def main():
    which = sys.argv[1]
    out = os.path.join(EVAL, f'counterparts_{which}.csv')
    refuse_if_exists(out)
    from attack.data import load_pair_order
    from attack.local_rebuild import GlobalData, NEW_ORDER_BASE, csv_round_trip
    from attack.replay import load_run, replay
    from attack2.sgnn_build import build_delta
    from features.address_features import build_address_features
    from rse.replay_score import SavedRun, v3_for_saved
    from rse.rse_model import load_rse
    from rse.sgnn_fast import FastSGNN
    from rse.views import V3Scorer, load_booster
    run = os.path.join(ROBUST, 'attacks', f'{which}_S2_K10')
    tables = load_run(run)
    att = tables['attacks']
    G = GlobalData()
    po = load_pair_order()
    order = dict(zip(zip(po['address'].values, po['txId'].values), po['order'].values))
    tz = np.load(os.path.join(RSE_DATA, 'v3', 'tx_scores.npz'))
    v3 = V3Scorer(load_booster(os.path.join(RSE_DATA, 'models', 'V3.json')),
                  pd.Series(tz['score'], index=tz['txId']).loc[G.tx_pos.index].values, G.tx_pos)
    sgnn = FastSGNN(max_steps=2)
    rse = load_rse('RSE_r2', 4) if which == 'rse_main' else None
    ids = att.attack_id[att.iterations >= 1].values
    sr = SavedRun(run, ids)

    def score(t, delta, tg, X, aid):
        s = sgnn.score_deltas(t, [delta])[0]
        p = np.array([s[a][0] for a in tg])
        if rse is None:
            return float(p.max())
        v = v3_for_saved(G, v3, sr, aid)
        return float(rse.predict(rse.frame(p, np.vstack([s[a][1] for a in tg]), rse.v2_score(X), v[:, 0],
                                           v[:, 1])).max())

    recs = []
    for aid in ids:
        r = sr.info.loc[aid]
        t, tg, X = int(r['step']), sr.targets(aid), sr.attacker_rows(aid)
        base = sgnn.step(t)
        ae = sr.edges_by[int(aid)]
        mod, _, _ = replay(tables, aid, G.edges)
        mt = mod[mod.time_step == t]
        touched = set(ae.txId.astype('int64'))
        old = np.concatenate([G.tx_rows[x] for x in touched if x in G.tx_rows] or [np.zeros(0, 'int64')]).astype('int64')
        cp = sorted(((set(ae.address) | set(G.edges.address.values[old])) - set(tg)) & set(mt.address))
        delta, _ = build_delta(base, ae, sr.donor_single.get(int(aid), {}), tg[0], tg[1:], X[0], list(X[1:]))
        s0 = score(t, delta, tg, X, aid)
        s1 = s0
        if cp:
            dl = sr.donor_list.get(int(aid), {})
            W = build_address_features(mod, cutoff=t, addresses=cp).values
            M = []
            for x in cp:
                txs = pd.unique(mt.loc[mt.address == x, 'txId'])
                key = sorted(txs, key=lambda tx: order.get((x, int(tx)), NEW_ORDER_BASE + int(tx)))
                M.append(np.vstack([G.tx_X[G.tx_pos[np.asarray(dl[int(tx)], dtype=np.int64)].values].mean(axis=0)
                                    if int(tx) in dl else G.tx_X[G.tx_pos[int(tx)]] for tx in key]).mean(axis=0))
            R = np.hstack([W, csv_round_trip(np.vstack(M))])
            delta['addr_feat'].update(dict(zip(cp, R)))
            s1 = score(t, delta, tg, X, aid)
        recs.append({'attack_id': int(aid), 'address': tg[0], 'step': t, 'counterparts': len(cp),
                     'score_saved': float(r['score_min']), 'score_rebuilt': s0, 'score_full_recompute': s1,
                     'threshold': float(r['threshold']), 'flag_own': bool(r['flag_own'])})
    d = pd.DataFrame(recs)
    d.to_csv(out, index=False)
    f = d[d.flag_own]
    print(which, len(d), 'attacks; max |rebuilt - saved|', float((d.score_rebuilt - d.score_saved).abs().max()))
    print('flagged at the own threshold', len(f), 'evaded saved', int((f.score_saved < f.threshold).sum()), 'evaded full',
          int((f.score_full_recompute < f.threshold).sum()))


if __name__ == '__main__':
    main()

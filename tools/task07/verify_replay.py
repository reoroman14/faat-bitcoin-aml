# -*- coding: utf-8 -*-
# Task 7, step 7: independent replay check of saved task-7 attacks (data\rse\attacks\<run>\, task-5 format).
# For a random sample of attacks of each given run (numpy RandomState(seed), default seed 1):
#   1. the full modified edge table is rebuilt from the saved tables (src\attack\replay.replay, unchanged);
#   2. the 237-feature rows of the attacked address and of every new attacker address are recomputed from scratch on
#      that table (55 causal wallet features with the task-4 builder; 182 means over the address's step-t transactions,
#      each with its own or its D1 donor's vector, in SGNN's order, csv round trip) and compared with rows.npz
#      (55 within 1e-9 relative, 182 within 1e-9 absolute) - the same check as tools\task06\verify_replay.py;
#   3. the decision is recomputed from the saved tables with the run's own model (src\rse\replay_score: SGNN on the
#      rebuilt step graph, V2 on the rebuilt rows, V3 on the address's transactions after the attack, meta-learner)
#      and compared with the saved success; the recomputed maximum score is compared with the saved one.
# Usage: python verify_replay.py <out_name> <n per run> <run1,run2[:succ],...> [seed]   (":succ" = successful attacks only)
# Output: data\rse\replay_check\<out_name>.csv (refuses to overwrite).
import json
import os
import sys
import time

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from rse.common import RSE_DATA, SGNN_THR, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = os.path.join(RSE_DATA, 'replay_check')


def main():
    out_name, n, runs = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(',')
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    out_csv = os.path.join(OUT, f'{out_name}.csv')
    refuse_if_exists(out_csv)
    os.makedirs(OUT, exist_ok=True)
    from attack.data import load_edges, load_pair_order
    from attack.local_rebuild import GlobalData, csv_round_trip, NEW_ORDER_BASE
    from attack.replay import load_run, replay
    from attack.models import load_models
    from features.address_features import build_address_features
    from rse.views import V3Scorer, load_booster
    from rse.rse_model import load_rse
    from rse.sgnn_fast import FastSGNN
    from rse.replay_score import SavedRun, sgnn_for_saved, v3_for_saved
    from rse.rows import v2_threshold
    t0 = time.time()
    G = GlobalData()
    edges = G.edges
    po = load_pair_order()
    pair_order = dict(zip(zip(po['address'].values, po['txId'].values), po['order'].values))
    tz = np.load(os.path.join(RSE_DATA, 'v3', 'tx_scores.npz'))
    v3 = V3Scorer(load_booster(os.path.join(RSE_DATA, 'models', 'V3.json')),
                  pd.Series(tz['score'], index=tz['txId']).loc[G.tx_pos.index].values, G.tx_pos)
    sgnn = FastSGNN(max_steps=15)
    trees = load_models(('RF', 'CS-XGB'), n_jobs=4)
    recs = []
    for run_spec in runs:
        # '<run>:succ' = sample among the successful attacks of the run only
        run_name, _, only = run_spec.partition(':')
        run_dir = os.path.join(RSE_DATA, 'attacks', run_name)
        tables = load_run(run_dir)
        att = tables['attacks']
        pool = att.attack_id.values[att.success.values] if only == 'succ' else att.attack_id.values
        ids = np.sort(np.random.RandomState(seed).choice(pool, size=min(n, len(pool)), replace=False))
        sr = SavedRun(run_dir, ids)
        model_name = att.model.iloc[0]
        rse = load_rse(model_name, 4) if model_name.startswith('RSE') else None
        v2b = None
        if model_name.startswith('V2['):
            f = model_name[3:-1]
            v2b = (load_booster(os.path.join(RSE_DATA, 'models', f), 4), v2_threshold(f))
        for aid in ids:
            mod, _, info = replay(tables, aid, edges)
            a, t = info['address'], int(info['step'])
            targets = [a] + json.loads(info['new_addresses'])
            dl = sr.donor_list.get(int(aid), {})
            W = build_address_features(mod, cutoff=t, addresses=targets).values
            mt = mod[mod['time_step'] == t]
            M = []
            for x in targets:
                txs = pd.unique(mt.loc[mt['address'] == x, 'txId'])
                key = sorted(txs, key=lambda tx: pair_order.get((x, int(tx)), NEW_ORDER_BASE + int(tx)) if x == a
                             else NEW_ORDER_BASE + int(tx))
                vecs = [G.tx_X[G.tx_pos[np.asarray(dl[int(tx)], dtype=np.int64)].values].mean(axis=0)
                        if int(tx) in dl else G.tx_X[G.tx_pos[int(tx)]] for tx in key]
                M.append(np.vstack(vecs).mean(axis=0))
            R = np.hstack([W, csv_round_trip(np.vstack(M))])
            saved = sr.attacker_rows(aid)
            ok55 = np.allclose(R[:, :55], saved[:, :55], rtol=1e-9, atol=1e-12)
            ok182 = np.allclose(R[:, 55:], saved[:, 55:], rtol=0, atol=1e-9)
            # decision from the saved tables with the run's model (margins: score - threshold)
            if rse is not None:
                p, e = sgnn_for_saved(sgnn, sr, aid) if 'V1' in rse.uses else (None, None)
                v = v3_for_saved(G, v3, sr, aid)
                sc = rse.predict(rse.frame(p, e, rse.v2_score(R), v[:, 0], v[:, 1]))
                marg = sc - rse.threshold
            elif model_name == 'SGNN':
                sc, _ = sgnn_for_saved(sgnn, sr, aid)
                marg = sc - SGNN_THR
            elif model_name == 'OR':
                p, _ = sgnn_for_saved(sgnn, sr, aid)
                sc = np.maximum(np.maximum(p - SGNN_THR, trees['RF'].score(R) - trees['RF'].threshold),
                                trees['CS-XGB'].score(R) - trees['CS-XGB'].threshold)
                marg = sc
            else:
                sc = v2b[0].inplace_predict(R).astype(np.float64)
                marg = sc - v2b[1]
            succ = bool((marg < 0).all())
            recs.append({'run': run_name, 'attack_id': int(aid), 'model': model_name, 'K': int(info['K']),
                         'n_rows': len(R), 'rows_equal': bool(ok55 and ok182),
                         'max_abs_row_diff': float(np.abs(R - saved).max()),
                         'success_saved': bool(info['success']), 'success_replay': succ,
                         'decision_equal': succ == bool(info['success']),
                         'score_max_saved': float(info['score_final_max']), 'score_max_replay': float(sc.max()),
                         'score_abs_diff': abs(float(info['score_final_max']) - float(sc.max()))})
        d = pd.DataFrame([x for x in recs if x['run'] == run_name])
        print(f'{run_name}: {len(d)} attacks, {d.n_rows.sum()} rows; rows differing {int((~d.rows_equal).sum())}; '
              f'decisions differing {int((~d.decision_equal).sum())}; max |score diff| {d.score_abs_diff.max():.2e} '
              f'({time.time()-t0:.0f}s)', flush=True)
    d = pd.DataFrame(recs)
    d.to_csv(out_csv, index=False)
    ok = d.rows_equal.all() and d.decision_equal.all()
    print(f'REPLAY CHECK: {len(d)} attacks, {d.n_rows.sum()} rows: {"PASS" if ok else "FAIL"}', flush=True)


if __name__ == '__main__':
    main()

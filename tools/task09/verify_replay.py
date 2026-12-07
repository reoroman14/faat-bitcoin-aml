# -*- coding: utf-8 -*-
# Task 9, step 5: independent replay check of saved task-9 attacks (data\final\attacks\<run>\, task-5 format).
# Copy of tools\task08\verify_replay.py with the task-9 models (reports\task_09_changes.md). GraphSAGE scores are
# recomputed on the WHOLE step graph rebuilt from the modified edge table with the PyG model
# (src\final\sage.full_scores_from_edges), i.e. not with the attack-time rescorer.
# For a random sample of attacks of each given run
# (numpy RandomState(seed), default seed 1):
#   1. the full modified edge table is rebuilt from the saved tables (src\attack\replay.replay, unchanged);
#   2. the 237-feature rows of the attacked address and of every new attacker address are recomputed from scratch on
#      that table (55 causal wallet features with the task-4 builder; 182 means over the address's step-t
#      transactions, own or D1-donor vectors, SGNN's order, csv round trip) and compared with rows.npz (55 within
#      1e-9 relative, 182 within 1e-9 absolute);
#   3. the max score is recomputed from the saved tables with the run's model (src\rse\replay_score: SGNN on the
#      rebuilt step graph, V2 / trees on the rebuilt rows, V3 on the address's transactions after the attack,
#      meta-learner) and compared with the saved lowest max score; the decision at the model's own threshold
#      (max score < threshold) is compared with the saved success.
# Usage: python verify_replay.py <out_name> <n per run> <run1,run2[:succ],...> [seed]  (":succ" = successful only)
# Output: data\final\replay_check\<out_name>.csv (refuses to overwrite).
import json
import os
import sys
import time

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from final.common import ATTACKS, FINAL, MODELS, RSE_DATA, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = os.path.join(FINAL, 'replay_check')


def main():
    out_name, n, runs = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(',')
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    out_csv = os.path.join(OUT, f'{out_name}.csv')
    refuse_if_exists(out_csv)
    os.makedirs(OUT, exist_ok=True)
    from attack.data import load_pair_order
    from attack.local_rebuild import GlobalData, csv_round_trip, NEW_ORDER_BASE
    from attack.replay import load_run, replay
    from features.address_features import build_address_features
    from rse.views import V3Scorer, load_booster
    from rse.sgnn_fast import FastSGNN
    from rse.replay_score import SavedRun, sgnn_for_saved, v3_for_saved
    from robust.models import load_rse_dir
    from final.models import load_sgnn_seed, v2f_threshold
    from final.sage import full_scores_from_edges, load_net, load_scaler
    t0 = time.time()
    G = GlobalData()
    edges = G.edges
    po = load_pair_order()
    pair_order = dict(zip(zip(po['address'].values, po['txId'].values), po['order'].values))
    tz = np.load(os.path.join(RSE_DATA, 'v3', 'tx_scores.npz'))
    v3 = V3Scorer(load_booster(os.path.join(RSE_DATA, 'models', 'V3.json')),
                  pd.Series(tz['score'], index=tz['txId']).loc[G.tx_pos.index].values, G.tx_pos)
    # SGNN is loaded on the GPU only for runs whose model needs it
    sgnns = {}
    net, (mn, scl) = None, load_scaler()
    recs = []
    for run_spec in runs:
        run_name, _, only = run_spec.partition(':')
        run_dir = os.path.join(ATTACKS, run_name)
        tables = load_run(run_dir)
        att = tables['attacks']
        pool = att.attack_id.values[att.success.values] if only == 'succ' else att.attack_id.values
        ids = np.sort(np.random.RandomState(seed).choice(pool, size=min(n, len(pool)), replace=False))
        sr = SavedRun(run_dir, ids)
        model_name = att.model.iloc[0]
        rse, v2b, thr = None, None, float(att.threshold.iloc[0])
        sgnn = None
        if model_name.startswith('RSE'):
            rse = load_rse_dir(model_name, MODELS, 4)
            if 1 not in sgnns:
                sgnns[1] = FastSGNN(max_steps=15)
            sgnn = sgnns[1]
        elif model_name.startswith('SGNN_s'):
            sgnn = load_sgnn_seed(int(model_name[6:]), max_steps=15)
        elif model_name.startswith('SAGE_s'):
            net = load_net(int(model_name[6:]))
        elif model_name.startswith('V2['):
            f = model_name[3:-1]
            v2b = load_booster(os.path.join(MODELS, f), 4)
            assert abs(v2f_threshold(f) - thr) < 1e-12
        else:
            raise ValueError(model_name)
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
            if rse is not None:
                p, e = sgnn_for_saved(sgnn, sr, aid) if 'V1' in rse.uses else (None, None)
                v = v3_for_saved(G, v3, sr, aid)
                sc = rse.predict(rse.frame(p, e, rse.v2_score(R), v[:, 0], v[:, 1]))
            elif model_name.startswith('SGNN_s'):
                sc, _ = sgnn_for_saved(sgnn, sr, aid)
            elif model_name.startswith('SAGE_s'):
                sc = full_scores_from_edges(net, mt, t, targets, R, mn, scl)
            else:
                sc = v2b.inplace_predict(R).astype(np.float64)
            succ = bool((sc - thr < 0).all())
            recs.append({'run': run_name, 'attack_id': int(aid), 'model': model_name,
                         'strategy': info.get('strategy'), 'K': int(info['K']),
                         'n_rows': len(R), 'rows_equal': bool(ok55 and ok182),
                         'max_abs_row_diff': float(np.abs(R - saved).max()),
                         'success_saved': bool(info['success']), 'success_replay': succ,
                         'decision_equal': succ == bool(info['success']),
                         'score_max_saved': float(info['score_min']), 'score_max_replay': float(sc.max()),
                         'score_abs_diff': abs(float(info['score_min']) - float(sc.max()))})
        d = pd.DataFrame([x for x in recs if x['run'] == run_name])
        print(f'{run_name}: {len(d)} attacks ({int(d.success_saved.sum())} successful), {d.n_rows.sum()} rows; '
              f'rows differing {int((~d.rows_equal).sum())}; decisions differing {int((~d.decision_equal).sum())}; '
              f'max |score diff| {d.score_abs_diff.max():.2e} ({time.time()-t0:.0f}s)', flush=True)
    d = pd.DataFrame(recs)
    d.to_csv(out_csv, index=False)
    ok = d.rows_equal.all() and d.decision_equal.all()
    print(f'REPLAY CHECK: {len(d)} attacks ({int(d.success_saved.sum())} successful), {d.n_rows.sum()} rows: '
          f'{"PASS" if ok else "FAIL"}', flush=True)


if __name__ == '__main__':
    main()

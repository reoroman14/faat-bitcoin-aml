# -*- coding: utf-8 -*-
# Task 10, step 10: independent replay check of saved task-10 attacks (data\review\attacks\<run>\). Copy of
# tools\task09\verify_replay.py; changes (reports\task_10_changes.md): the task-10 models and folders; the threshold is the one
# saved with each attack (S4 saves one attack per threshold); a transaction node of SGNN with several donors (D2) takes the mean
# of their raw features, as at attack time; a run can be limited to one S4 level.
# For a random sample of attacks of each run (numpy RandomState(seed)):
#   1. the full modified edge table is rebuilt from the saved tables (src\attack\replay.replay);
#   2. the 237-feature rows of the attacked address and of every new attacker address are recomputed from scratch on that
#      table and compared with rows.npz (55 wallet features within 1e-9 relative, 182 means within 1e-9 absolute);
#   3. the max score is recomputed from the saved tables with the run's model (SGNN on the rebuilt step graph; GraphSAGE on
#      the whole step graph rebuilt from the modified edges with the PyG model; trees on the rebuilt rows; V3 and the
#      meta-learner), and the decision max score < threshold is compared with the saved success.
# Usage: python verify_replay.py <out_name> <n per run> <run1[:succ],run2,...> [seed]   Output: data\review\replay_check\<out_name>.csv
import json
import os
import sys
import time

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from review.common import ATTACKS, MODELS, REVIEW, RSE_DATA, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = os.path.join(REVIEW, 'replay_check')
# S4 runs save the model label; the others save the scorer name
S4_NAME = {'RSE main': 'RSE_r2', 'RSE clean': 'RSE_clean', 'SGNN': 'SGNN', 'V2_r2 alone': 'V2[V2_r2.json]',
           'CS-XGB': 'V2[V2_r0.json]', 'XGBoost': 'XGB', 'RF': 'RF', 'GraphSAGE': 'SAGE_s1'}


def sgnn_for_saved(sgnn, run, aid):
    # src\rse\replay_score.sgnn_for_saved with the mean of all donors of a transaction
    from attack2.sgnn_build import build_delta
    r = run.info.loc[aid]
    t = int(r['step'])
    base = sgnn.step(t)
    tg = run.targets(aid)
    X = run.attacker_rows(aid)
    ae = run.edges_by.get(int(aid))
    if ae is None:
        ae = pd.DataFrame(columns=['txId', 'address', 'direction', 'value_sat', 'status'])
    delta, _ = build_delta(base, ae, run.donor_single.get(int(aid), {}), tg[0], tg[1:], X[0], list(X[1:]))
    dl = run.donor_list.get(int(aid), {})

    def vec(tx, v):
        ids = dl.get(int(tx), ())
        return base.Xtx[[base.tx_pos[int(i)] for i in ids]].mean(axis=0) if len(ids) > 1 else v
    new_ids = sorted(int(x) for x in ae.txId.unique() if int(x) >= 10_000_000_000) if len(ae) else []
    delta['orig'] = [(x, vec(x, v), i, o) for x, v, i, o in delta['orig']]
    delta['new'] = [(vec(x, v), i, o) for x, (v, i, o) in zip(new_ids, delta['new'])]
    sc = sgnn.score_deltas(t, [delta])[0]
    return np.array([sc[a][0] for a in tg]), np.vstack([sc[a][1] for a in tg])


def main():
    out_name, n, runs = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(',')
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    out_csv = os.path.join(OUT, f'{out_name}.csv')
    refuse_if_exists(out_csv)
    if runs[0] in ('@succ', '@any'):
        # every finished attack run of task 10: '@succ' = the successful attacks of the S2 and S4 runs, '@any' = the other runs
        full = [r for r in sorted(os.listdir(ATTACKS)) if not r.startswith(('pilot', 'failed')) and r.endswith('_K10')
                and os.path.exists(os.path.join(ATTACKS, r, 'rows.npz'))]
        hit = [r for r in full if '_S2_' in r or r.startswith('s4_')]
        runs = [r + ':succ' for r in hit] if runs[0] == '@succ' else [r for r in full if r not in hit]
        print(len(runs), 'runs', flush=True)
    from attack.data import load_pair_order
    from attack.local_rebuild import GlobalData, csv_round_trip, NEW_ORDER_BASE
    from attack.models import load_models
    from attack.replay import load_run, replay
    from features.address_features import build_address_features
    from final.sage import full_scores_from_edges, load_net, load_scaler
    from review.models import load_sage_net
    from rse.replay_score import SavedRun, v3_for_saved
    from rse.rse_model import load_rse
    from rse.views import V3Scorer, load_booster
    t0 = time.time()
    G = GlobalData()
    edges = G.edges
    po = load_pair_order()
    pair_order = dict(zip(zip(po['address'].values, po['txId'].values), po['order'].values))
    tz = np.load(os.path.join(RSE_DATA, 'v3', 'tx_scores.npz'))
    v3 = V3Scorer(load_booster(os.path.join(RSE_DATA, 'models', 'V3.json')),
                  pd.Series(tz['score'], index=tz['txId']).loc[G.tx_pos.index].values, G.tx_pos)
    sgnn, (mn, scl) = None, load_scaler()
    recs = []
    for run_spec in runs:
        run_name, _, only = run_spec.partition(':')
        run_dir = os.path.join(ATTACKS, run_name)
        tables = load_run(run_dir)
        att = tables['attacks']
        pool = att.attack_id.values[att.success.values] if only == 'succ' else att.attack_id.values
        if not len(pool):
            continue
        ids = np.sort(np.random.RandomState(seed).choice(pool, size=min(n, len(pool)), replace=False))
        sr = SavedRun(run_dir, ids)
        name = att.model.iloc[0]
        name = S4_NAME.get(name, name) if (att.strategy == 'S4').all() else name
        rse = fn = net = None
        if name.startswith('RSE'):
            rse = load_rse(name, 4)
        elif name.startswith('SAGE_s'):
            net = load_net(int(name[6:]))
        elif name.startswith('SAGEF_'):
            net = load_sage_net(name[6:])
        elif name in ('RF', 'XGB'):
            fn = load_models((name,), n_jobs=4)[name].score
        elif name.startswith('V2'):
            f = name[name.index('[') + 1:-1]
            own = name.startswith('V2[')
            b = load_booster(os.path.join(RSE_DATA, 'models', f) if own else os.path.join(MODELS, f), 4)
            k = 55 if name.startswith('V2A') else 237
            fn = (lambda b, k: lambda R: b.inplace_predict(R[:, :k]).astype(np.float64))(b, k)
        elif name != 'SGNN':
            raise ValueError(name)
        if sgnn is None and (rse is not None or name == 'SGNN'):
            from rse.sgnn_fast import FastSGNN
            sgnn = FastSGNN(max_steps=15)
        for aid in ids:
            mod, _, info = replay(tables, aid, edges)
            a, t, thr = info['address'], int(info['step']), float(info['threshold'])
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
                p, e = sgnn_for_saved(sgnn, sr, aid)
                v = v3_for_saved(G, v3, sr, aid)
                sc = rse.predict(rse.frame(p, e, rse.v2_score(R), v[:, 0], v[:, 1]))
            elif name == 'SGNN':
                sc, _ = sgnn_for_saved(sgnn, sr, aid)
            elif net is not None:
                sc = full_scores_from_edges(net, mt, t, targets, R, mn, scl)
            else:
                sc = fn(R)
            succ = bool((sc < thr).all())
            recs.append({'run': run_name, 'attack_id': int(aid), 'model': name, 'strategy': info.get('strategy'),
                         'K': int(info['K']), 'n_rows': len(R), 'rows_equal': bool(ok55 and ok182),
                         'max_abs_row_diff': float(np.abs(R - saved).max()), 'success_saved': bool(info['success']),
                         'success_replay': succ, 'decision_equal': succ == bool(info['success']),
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

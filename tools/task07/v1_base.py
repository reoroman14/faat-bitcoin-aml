# -*- coding: utf-8 -*-
# Task 7, step 1 (V1): base SGNN outputs for every address node of every step 1-49 (illicit probability and the 64-d
# embedding of the last hidden layer before the classifier), and the V1 checks:
#  (a) the base probabilities reproduce the task-4 prediction files (P2 validation and test rows): same rows, scores
#      within 1e-6 except GPU reduction noise (task 6 measured max ~1.5e-6), identical decisions (prob >= 0.5);
#  (b) the fast attack path (src\rse\sgnn_fast.FastSGNN.score_deltas: graph blocks on the full graph, per-node blocks
#      on the target rows only) equals the full forward on unmodified steps (all nodes of 4 steps);
#  (c) the fast path equals the task-6 scorer src\attack2\sgnn_rescore.apply_and_score on 150 random saved task-6 direct
#      SGNN attacks (deltas rebuilt by src\attack2\sgnn_build.build_delta), and its time per delta.
# Output: data\rse\v1\base_sgnn.npz (step, row, address, y, prob, emb float32) and checks.json. Refuses to overwrite.
# Seed: numpy RandomState(1) for the attack sample.
import json
import os
import sys
import time

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from rse.common import RSE_DATA, SGNN_PRED, TASK06, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

OUT = os.path.join(RSE_DATA, 'v1')


def main():
    refuse_if_exists(OUT)
    from rse.sgnn_fast import FastSGNN
    from attack2.sgnn_rescore import apply_and_score
    from attack2.sgnn_build import build_delta
    t0 = time.time()
    S = FastSGNN(max_steps=4)
    os.makedirs(OUT)
    checks = {}
    # ---- base outputs for all steps
    parts = []
    for t in range(1, 50):
        prob, emb = S.full_forward(t)
        b = S.step(t)
        parts.append((np.full(b.n_addr, t, np.int16), np.arange(b.n_addr, dtype=np.int32), b.addr, b.y.astype(np.int8),
                      prob.astype(np.float32), emb.astype(np.float32)))
    step, row, addr, y, prob, emb = (np.concatenate([p[k] for p in parts]) for k in range(6))
    np.savez(os.path.join(OUT, 'base_sgnn.npz'), step=step, row=row, address=addr, y=y, prob=prob, emb=emb)
    print(f'base outputs: {len(step):,} nodes, emb dim {emb.shape[1]} ({time.time()-t0:.0f}s)', flush=True)
    # ---- (a) task-4 predictions
    key = pd.Series(np.arange(len(step)), index=pd.MultiIndex.from_arrays([step.astype(int), row.astype(int)]))
    for split in ('val', 'test'):
        p = pd.read_csv(SGNN_PRED.format(split))
        k = key.loc[list(zip(p.time_step.astype(int), p.row.astype(int)))].values
        d = np.abs(prob[k].astype(np.float64) - p.prob_illicit.values)
        same_y = bool(((y[k] == 1).astype(int) == p.y.values).all())
        dec = int(((prob[k] >= 0.5) != (p.prob_illicit.values >= 0.5)).sum())
        pred_dec = int(((prob[k] >= 0.5).astype(int) != p.pred.values).sum())
        checks[f'task4_{split}'] = {'rows': len(p), 'max_abs_diff': float(d.max()), 'mean_abs_diff': float(d.mean()),
                                    'rows_above_1e-6': int((d > 1e-6).sum()), 'labels_equal': same_y,
                                    'decision_changes': dec, 'pred_column_changes': pred_dec}
        print(f'(a) task-4 {split}: {checks[f"task4_{split}"]}', flush=True)
    # ---- (b) fast path == full forward on unmodified steps
    for t in (3, 33, 40, 49):
        b = S.step(t)
        pf, ef = S.full_forward(t)
        pq, eq = S.score_nodes_fast(t, np.arange(b.n_addr))
        checks[f'fast_vs_full_step{t}'] = {'nodes': int(b.n_addr), 'max_prob_diff': float(np.abs(pf - pq).max()),
                                           'max_emb_diff': float(np.abs(ef - eq).max()),
                                           'decision_changes': int(((pf >= 0.5) != (pq >= 0.5)).sum())}
        print(f'(b) step {t}: {checks[f"fast_vs_full_step{t}"]}', flush=True)
    # ---- (d) GPU sklearn-exact scaling == sklearn MinMaxScaler (float32 result, bit for bit), all 49 steps
    from sklearn.preprocessing import MinMaxScaler
    from rse.sgnn_fast import _minmax_gpu
    nbad = 0
    for t in range(1, 50):
        b = S.step(t)
        for raw, g in ((b.Xaddr, b.Xaddr_g), (b.Xtx, b.Xtx_g)):
            ref = torch.Tensor(MinMaxScaler().fit_transform(raw)).numpy()
            nbad += int((ref != _minmax_gpu(g).cpu().numpy()).sum())
    checks['gpu_scaling_vs_sklearn_all_steps'] = {'values_differing': nbad}
    print(f'(d) GPU scaling vs sklearn, all steps: {nbad} differing values', flush=True)
    # ---- (c) on saved attacks: fast path == full forward on the same modified graph; and task-6 apply_and_score
    # == our graph built with the task-6 edge handling (task6_edges=True), confirming the diagnosis
    run = os.path.join(TASK06, 'direct_K10')
    att = pd.read_csv(os.path.join(run, 'attacks.csv'))
    ed = pd.read_csv(os.path.join(run, 'edges.csv'))
    dn = pd.read_csv(os.path.join(run, 'donors.csv'))
    rz = np.load(os.path.join(run, 'rows.npz'))
    pick = att[att.n_new_tx > 0].sample(n=150, random_state=np.random.RandomState(1))
    diffs, tf, ts, nd = [], [], [], 0
    d_full, d_bug, d_t6fix, nd_full, nd_t6fix = [], [], [], 0, 0
    for r in pick.itertuples():
        aid = int(r.attack_id)
        new_addr = json.loads(r.new_addresses)
        m = rz['attack_id'] == aid
        roles, X = rz['role'][m], rz['X'][m]
        a_row = X[roles == 0][0]
        new_rows = [X[roles == j + 1][0] for j in range(len(new_addr))]
        g = dn[(dn.attack_id == aid) & (dn.donor_txId >= 0)]
        dmap = dict(zip(g.txId.astype('int64'), g.donor_txId.astype('int64')))
        b = S.step(int(r.step))
        delta, _ = build_delta(b, ed[ed.attack_id == aid], dmap, r.address, new_addr, a_row, new_rows)
        torch.cuda.synchronize()
        q0 = time.time()
        ref = apply_and_score(S.model, S.device, b, [delta])[0]
        torch.cuda.synchronize()
        q1 = time.time()
        fast = S.score_deltas(int(r.step), [delta])[0]
        torch.cuda.synchronize()
        q2 = time.time()
        ts.append(q1 - q0)
        tf.append(q2 - q1)
        full = S.score_deltas_full(int(r.step), [delta])[0]
        bug = S.score_deltas_full(int(r.step), [delta], task6_edges=True)[0]
        for a_, pr in ref.items():
            diffs.append(abs(pr - fast[a_][0]))
            nd += int((pr >= 0.5) != (fast[a_][0] >= 0.5))
            d_full.append(max(abs(full[a_][0] - fast[a_][0]), float(np.abs(full[a_][1] - fast[a_][1]).max())))
            nd_full += int((full[a_][0] >= 0.5) != (fast[a_][0] >= 0.5))
            d_bug.append(abs(bug[a_][0] - pr))
    diffs, d_full, d_bug = np.array(diffs), np.array(d_full), np.array(d_bug)
    checks['fast_vs_full_on_attacked_graphs'] = {'attacks': len(pick), 'target_rows': len(d_full),
                                                 'max_diff_prob_or_emb': float(d_full.max()),
                                                 'decision_changes': nd_full}
    checks['task6_scorer_vs_ours_with_task6_edge_handling'] = {'max_prob_diff': float(d_bug.max()),
                                                               'mean_prob_diff': float(d_bug.mean())}
    checks['task6_scorer_vs_ours_correct_edges'] = {'max_prob_diff': float(diffs.max()),
                                                    'mean_prob_diff': float(diffs.mean()),
                                                    'rows_above_1e-6': int((diffs > 1e-6).sum()),
                                                    'decision_changes': nd}
    checks['timing'] = {'task6_sec_per_delta': float(np.mean(ts[5:])), 'fast_sec_per_delta': float(np.mean(tf[5:]))}
    for k in ('fast_vs_full_on_attacked_graphs', 'task6_scorer_vs_ours_with_task6_edge_handling',
              'task6_scorer_vs_ours_correct_edges', 'timing'):
        print(f'(c) {k}: {checks[k]}', flush=True)
    with open(os.path.join(OUT, 'checks.json'), 'w', encoding='utf-8') as f:
        json.dump(checks, f, indent=1)
    print(f'done ({time.time()-t0:.0f}s)', flush=True)


if __name__ == '__main__':
    main()

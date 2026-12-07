# -*- coding: utf-8 -*-
# Task 6, step 6: direct greedy query attack on SGNN (src\attack2\sgnn_search.attack_row_sgnn), D1 donors, the task-5
# operations/feasibility/budgets. Targets: the illicit P2 test rows SGNN flags correctly (prob_illicit >= 0.5). With
# n_sample = 'all' every flagged row is attacked; otherwise a sample stratified by time step (numpy RandomState(1)),
# the same rows for every budget. Single process (one GPU).
# Usage: python run_direct_sgnn.py <run_name> <n_sample|all> [budgets e.g. 2,5,10]
# Output: data\attacks_task06\<run_name>\ (attacks.csv, edges.csv, donors.csv, history.jsonl, rows.npz). Refuses to
# overwrite.
import json
import os
import sys
import time

os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
os.environ.setdefault('SGNN_PROTOCOL', 'P2')
sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')

import numpy as np
import pandas as pd

BUDGET_MAP = {2: 50_000, 5: 200_000, 10: 1_000_000}
BASE_SCORES = r'D:\BitcoinAML_SGNN\data\attacks_task06\transfer\base_sgnn_scores.csv'
FEE_TABLE = r'D:\BitcoinAML_SGNN\data\attacks\fee_table.csv'
OUT_ROOT = r'D:\BitcoinAML_SGNN\data\attacks_task06'
THR = 0.5


def stratified(df, n, seed=1):
    # sample n rows stratified by step (proportional, at least the rounded share), deterministic
    rng = np.random.RandomState(seed)
    if n >= len(df):
        return df
    frac = n / len(df)
    parts = []
    for s, g in df.groupby('step'):
        k = int(round(len(g) * frac))
        k = max(1, min(k, len(g)))
        parts.append(g.iloc[np.sort(rng.choice(len(g), size=k, replace=False))])
    out = pd.concat(parts)
    if len(out) > n:
        out = out.iloc[np.sort(rng.choice(len(out), size=n, replace=False))]
    return out.sort_values(['step', 'address'])


def main():
    run = sys.argv[1]
    n_arg = sys.argv[2]
    budgets = [int(x) for x in (sys.argv[3].split(',') if len(sys.argv) > 3 else '2,5,10'.split(','))]
    out_dir = os.path.join(OUT_ROOT, run)
    if os.path.exists(out_dir):
        sys.exit(f'refusing to run: {out_dir} exists')

    from attack.local_rebuild import GlobalData
    from attack.market import FeeTable
    from attack2.donors2 import VecDonor
    from attack2.sgnn_rescore import load_model, StepBase
    from attack2.sgnn_search import attack_row_sgnn

    t0 = time.time()
    model, device = load_model()
    G = GlobalData()
    G.fees = FeeTable(pd.read_csv(FEE_TABLE))
    G.vecdonor = VecDonor(G.edges, G.tx_class, G.tx_X, G.tx_pos, 'D1')
    G.keep_changed_features = False
    print(f'device {device}; data loaded ({time.time()-t0:.0f}s)', flush=True)

    base = pd.read_csv(BASE_SCORES)
    flagged = base[(base.y == 1) & (base.prob >= THR)][['step', 'address']].copy()
    targets = flagged if n_arg == 'all' else stratified(flagged, int(n_arg))
    print(f'SGNN-flagged illicit test rows {len(flagged)}; attacking {len(targets)} '
          f'(sample {"all" if n_arg=="all" else n_arg}); budgets {budgets}', flush=True)
    os.makedirs(out_dir)

    att, edges, donors, rows_id, rows_role, rows_X = [], [], [], [], [], []
    hist = open(os.path.join(out_dir, 'history.jsonl'), 'w', encoding='utf-8')
    aid = 0
    for bi, K in enumerate(budgets):
        B = BUDGET_MAP[K]
        for ti, (_, row) in enumerate(targets.iterrows()):
            a, t = row['address'], int(row['step'])
            b = StepBase.get(t)
            r = attack_row_sgnn(G, b, model, device, a, t, K, B, reserve=None)
            aid += 1
            r['attack_id'] = aid
            r['K'] = K
            r['B_sat'] = B
            for e in r.pop('edges'):
                edges.append((aid,) + tuple(e))
            for d in r.pop('donors'):
                donors.append((aid,) + tuple(d))
            rows_id += [aid] * (len(r['rows_final']) + 1)
            rows_role += [-1] + list(range(len(r['rows_final'])))
            rows_X.append(r.pop('row_initial')[None, :])
            rows_X.append(r.pop('rows_final'))
            hist.write(json.dumps({'attack_id': aid, 'history': r.pop('history')}) + '\n')
            r['ops'] = json.dumps(r['ops'])
            r['new_addresses'] = json.dumps(r['new_addresses'])
            att.append(r)
            if (ti + 1) % 25 == 0:
                done = pd.DataFrame(att)
                print(f'  K={K} {ti+1}/{len(targets)}; attacks {len(att)}, success {done.success.mean():.3f}, '
                      f'{time.time()-t0:.0f}s', flush=True)
    hist.close()
    cols = ['attack_id', 'model', 'K', 'B_sat', 'address', 'step', 'threshold', 'score_initial', 'flagged_initial',
            'success', 'stop', 'iterations', 'score_final_max', 'score_final_a', 'n_new_tx', 'extra_fee_sat',
            'net_fee_change_sat', 'reserve_sat', 'new_addresses', 'ops', 'queries', 'seconds', 'opening_a_sat']
    pd.DataFrame(att)[cols].to_csv(os.path.join(out_dir, 'attacks.csv'), index=False)
    pd.DataFrame(edges, columns=['attack_id', 'txId', 'address', 'direction', 'value_sat', 'block_number',
                                 'time_step', 'tx_out_other_sat', 'status']).to_csv(
        os.path.join(out_dir, 'edges.csv'), index=False)
    pd.DataFrame(donors, columns=['attack_id', 'txId', 'status', 'donor_txId', 'donor_exact_shape',
                                  'donor_txIds']).to_csv(os.path.join(out_dir, 'donors.csv'), index=False)
    np.savez_compressed(os.path.join(out_dir, 'rows.npz'), attack_id=np.array(rows_id), role=np.array(rows_role),
                        X=np.vstack(rows_X))
    a = pd.DataFrame(att)
    print(f'done: {len(a):,} attacks in {time.time()-t0:.0f}s; mean {a.seconds.mean():.2f}s/attack, '
          f'max {a.seconds.max():.1f}', flush=True)
    print(a.groupby('K').agg(n=('success', 'size'), success=('success', 'mean'), sec=('seconds', 'mean'),
                             fee=('extra_fee_sat', 'mean'), ntx=('n_new_tx', 'mean')).to_string())


if __name__ == '__main__':
    main()

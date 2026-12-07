# -*- coding: utf-8 -*-
# Task 6, step 1: re-run the full task-5 feasible attack on the tree models with a chosen donor rule (D0, D1 or D2).
# Same models, same targets (every flagged illicit P2 test row each model flags), same three budgets, same greedy
# search (src\attack2\search2 = the task-5 search with a vector-returning donor), same feasibility checker, same fee
# reserve (= budget B). Only the 182-feature donor rule changes (src\attack2\donors2.VecDonor).
# Usage: python run_attacks_donor.py <mode D0|D1|D2> <target: all | pilot:N> [workers]
# Output: data\attacks_task06\trees_<mode>\ (attacks.csv, history.jsonl, edges.csv, donors.csv, rows.npz); refuses to
# run if the folder exists. donors.csv has an extra column donor_txIds (JSON list: one id for D0/D1, up to five for D2).
import json
import os
import sys
import time
from multiprocessing import Pool

os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')

import numpy as np
import pandas as pd

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')

BUDGETS = [(2, 50_000), (5, 200_000), (10, 1_000_000)]
MODELS = ['RF', 'XGB', 'CS-XGB']
SCORES = r'D:\BitcoinAML_SGNN\data\attacks\models\p2_scores.csv'
FEE_TABLE = r'D:\BitcoinAML_SGNN\data\attacks\fee_table.csv'
OUT_ROOT = r'D:\BitcoinAML_SGNN\data\attacks_task06'
CHUNK = 25
_G, _M, _MODE = None, None, 'D1'


def init_worker(mode):
    global _G, _M, _MODE
    from attack.local_rebuild import GlobalData
    from attack.market import FeeTable
    from attack.models import load_models
    from attack2.donors2 import VecDonor
    G = GlobalData()
    G.fees = FeeTable(pd.read_csv(FEE_TABLE))
    G.vecdonor = VecDonor(G.edges, G.tx_class, G.tx_X, G.tx_pos, mode)
    G.keep_changed_features = False
    _G, _M, _MODE = G, load_models(n_jobs=1), mode


def run_task(task):
    from attack2.search2 import attack_row
    model_name, K, B, rows = task
    out = []
    for tree_index, a, t in rows:
        r = attack_row(_G, _M[model_name], a, int(t), K, B, reserve=None)
        r['tree_index'] = int(tree_index)
        r['mode'] = _MODE
        out.append(r)
    return out


def main():
    mode, target = sys.argv[1], sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    assert mode in ('D0', 'D1', 'D2'), mode
    out_dir = os.path.join(OUT_ROOT, f'trees_{mode}')
    if os.path.exists(out_dir):
        sys.exit(f'refusing to run: {out_dir} exists')
    sc = pd.read_csv(SCORES)
    ill = sc[(sc.split == 'test') & (sc.y == 1)].reset_index(drop=True)
    if target == 'all':
        pick = ill
    elif target.startswith('pilot:'):
        n = int(target.split(':')[1])
        pick = ill.iloc[np.sort(np.random.RandomState(1).choice(len(ill), size=n, replace=False))]
    else:
        ti = pd.read_csv(target)['tree_index']
        pick = ill[ill.tree_index.isin(set(ti))]
    tasks = []
    for m in MODELS:
        rows = pick[pick[f'flag_{m}'] == 1][['tree_index', 'address', 'step']].values.tolist()
        for K, B in BUDGETS:
            for i in range(0, len(rows), CHUNK):
                tasks.append((m, K, B, rows[i:i + CHUNK]))
    print(f'donor {mode}: {len(pick):,} target rows; flagged RF/XGB/CS-XGB: '
          + '/'.join(str(int(pick[f"flag_{m}"].sum())) for m in MODELS)
          + f'; {len(tasks)} tasks; {workers} workers', flush=True)
    os.makedirs(out_dir)
    t0 = time.time()
    att, edges, donors, rows_id, rows_role, rows_X = [], [], [], [], [], []
    hist = open(os.path.join(out_dir, 'history.jsonl'), 'w', encoding='utf-8')
    aid = 0
    with Pool(workers, initializer=init_worker, initargs=(mode,)) as pool:
        for k, res in enumerate(pool.imap_unordered(run_task, tasks)):
            for r in res:
                aid += 1
                for e in r.pop('edges'):
                    edges.append((aid,) + tuple(e))
                for d in r.pop('donors'):
                    donors.append((aid,) + tuple(d))
                rows_id += [aid] * (len(r['rows_final']) + 1)
                rows_role += [-1] + list(range(len(r['rows_final'])))
                rows_X.append(r.pop('row_initial')[None, :])
                rows_X.append(r.pop('rows_final'))
                hist.write(json.dumps({'attack_id': aid, 'history': r.pop('history')}) + '\n')
                r['attack_id'] = aid
                r['ops'] = json.dumps(r['ops'])
                r['new_addresses'] = json.dumps(r['new_addresses'])
                att.append(r)
            if (k + 1) % 10 == 0 or k + 1 == len(tasks):
                done = pd.DataFrame(att)
                print(f'{k + 1}/{len(tasks)} tasks, {len(att):,} attacks, success {done.success.mean():.3f}, '
                      f'{time.time() - t0:.0f} s', flush=True)
    hist.close()
    cols = ['attack_id', 'mode', 'model', 'K', 'B_sat', 'address', 'step', 'tree_index', 'threshold', 'score_initial',
            'flagged_initial', 'success', 'stop', 'iterations', 'score_final_max', 'score_final_a', 'n_new_tx',
            'extra_fee_sat', 'net_fee_change_sat', 'reserve_sat', 'new_addresses', 'ops', 'queries', 'seconds',
            'opening_a_sat']
    pd.DataFrame(att)[cols].to_csv(os.path.join(out_dir, 'attacks.csv'), index=False)
    pd.DataFrame(edges, columns=['attack_id', 'txId', 'address', 'direction', 'value_sat', 'block_number',
                                 'time_step', 'tx_out_other_sat', 'status']).to_csv(os.path.join(out_dir, 'edges.csv'),
                                                                                    index=False)
    pd.DataFrame(donors, columns=['attack_id', 'txId', 'status', 'donor_txId', 'donor_exact_shape',
                                  'donor_txIds']).to_csv(os.path.join(out_dir, 'donors.csv'), index=False)
    np.savez_compressed(os.path.join(out_dir, 'rows.npz'), attack_id=np.array(rows_id), role=np.array(rows_role),
                        X=np.vstack(rows_X))
    a = pd.DataFrame(att)
    print(f'done: {len(a):,} attacks in {time.time() - t0:.0f} s wall; mean {a.seconds.mean():.2f} s/attack, '
          f'max {a.seconds.max():.1f}')
    print(a.groupby(['model', 'K']).agg(n=('success', 'size'), success=('success', 'mean'),
                                        fee=('extra_fee_sat', 'mean'), ntx=('n_new_tx', 'mean')).to_string())


if __name__ == '__main__':
    main()

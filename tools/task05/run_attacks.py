# -*- coding: utf-8 -*-
# Task 5, steps 4-5 and 8: run the greedy feasible attack (src\attack\search.py) on illicit P2 test rows.
# Usage: python run_attacks.py <run name> <target> [workers] [variant]
#   target  pilot:N        N illicit P2 test rows drawn at random (numpy RandomState(1)) from the 5,023 illicit rows
#           all            all 5,023 illicit P2 test rows
#           <target file>  csv with a column tree_index (rows to attack)
#   Each model attacks those target rows it flags correctly.
#   variant main (default): the threat model of the task (donor features for new and changed transactions, fee
#                 reserve of a = budget B)
#           keep_changed_tx_features: sensitivity run, changed original transactions keep their own 182 features
#           strict_no_reserve: sensitivity run, a has no fee reserve (fees and decoys only from coins it provably holds)
# Every model (RF, XGB, CS-XGB) attacks every target row it flags correctly, under each budget
# (K=2, B=0.0005), (K=5, B=0.002), (K=10, B=0.01). Work is split into tasks (model, budget, chunk of rows) and run in
# a process pool; every worker loads the data and the models once.
# Outputs in data\attacks\<run name>\ (refuses to run if the folder exists):
#   attacks.csv   one row per attack: attack_id, model, K, B_sat, address, step, tree_index, success, stop,
#                 scores, iterations, n_new_tx, extra_fee_sat, new addresses, operations (json), seconds, queries
#   history.jsonl per attack: the score after every iteration and the operation applied
#   edges.csv     final edges of every new / changed / relabelled transaction of every attack (for replay)
#   donors.csv    per new / changed transaction: donor txId of its 182 features and whether the donor shape is exact
#   rows.npz      attack_id, role (0 = attacked address, k = k-th new address) and the 237 features of the final rows;
#                 initial rows of the attacked addresses (role -1)
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')

BUDGETS = [(2, 50_000), (5, 200_000), (10, 1_000_000)]   # (K, B in satoshi): 0.0005, 0.002, 0.01 BTC
MODELS = ['RF', 'XGB', 'CS-XGB']
SCORES = r'D:\BitcoinAML_SGNN\data\attacks\models\p2_scores.csv'
OUT_ROOT = r'D:\BitcoinAML_SGNN\data\attacks'
CHUNK = 25
_G, _M, _VARIANT = None, None, 'main'
VARIANTS = ('main', 'keep_changed_tx_features', 'strict_no_reserve')


def init_worker(variant='main'):
    global _G, _M, _VARIANT
    import pandas as pd  # noqa: F401
    from attack.data import CACHE
    from attack.local_rebuild import GlobalData
    from attack.market import FeeTable, DonorIndex
    from attack.models import load_models
    G = GlobalData()
    G.fees = FeeTable(pd.read_csv(os.path.join(OUT_ROOT, 'fee_table.csv')))
    G.donors = DonorIndex(G.edges, G.tx_class)
    G.keep_changed_features = variant == 'keep_changed_tx_features'
    _G, _M, _VARIANT = G, load_models(n_jobs=1), variant


def run_task(task):
    from attack.search import attack_row
    model_name, K, B, rows = task
    out = []
    for tree_index, a, t in rows:
        r = attack_row(_G, _M[model_name], a, int(t), K, B, reserve=0 if _VARIANT == 'strict_no_reserve' else None)
        r['tree_index'] = int(tree_index)
        r['variant'] = _VARIANT
        out.append(r)
    return out


def main():
    run, target = sys.argv[1], sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    variant = sys.argv[4] if len(sys.argv) > 4 else 'main'
    assert variant in VARIANTS, variant
    out_dir = os.path.join(OUT_ROOT, run)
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
    # longest-first is unknown; interleave models and budgets so that workers share the load
    print(f'run {run}: {len(pick):,} target rows; flagged by RF/XGB/CS-XGB: '
          + '/'.join(str(int(pick[f"flag_{m}"].sum())) for m in MODELS)
          + f'; {len(tasks)} tasks of <= {CHUNK} rows; {workers} workers; variant {variant}', flush=True)
    os.makedirs(out_dir)
    t0 = time.time()
    att, edges, donors, rows_id, rows_role, rows_X = [], [], [], [], [], []
    hist = open(os.path.join(out_dir, 'history.jsonl'), 'w', encoding='utf-8')
    aid = 0
    with Pool(workers, initializer=init_worker, initargs=(variant,)) as pool:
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
    cols = ['attack_id', 'variant', 'model', 'K', 'B_sat', 'address', 'step', 'tree_index', 'threshold', 'score_initial',
            'flagged_initial', 'success', 'stop', 'iterations', 'score_final_max', 'score_final_a', 'n_new_tx',
            'extra_fee_sat', 'net_fee_change_sat', 'reserve_sat', 'new_addresses', 'ops', 'queries', 'seconds',
            'opening_a_sat']
    pd.DataFrame(att)[cols].to_csv(os.path.join(out_dir, 'attacks.csv'), index=False)
    pd.DataFrame(edges, columns=['attack_id', 'txId', 'address', 'direction', 'value_sat', 'block_number',
                                 'time_step', 'tx_out_other_sat', 'status']).to_csv(os.path.join(out_dir, 'edges.csv'),
                                                                                    index=False)
    pd.DataFrame(donors, columns=['attack_id', 'txId', 'status', 'donor_txId', 'donor_exact_shape']).to_csv(
        os.path.join(out_dir, 'donors.csv'), index=False)
    np.savez_compressed(os.path.join(out_dir, 'rows.npz'), attack_id=np.array(rows_id), role=np.array(rows_role),
                        X=np.vstack(rows_X))
    a = pd.DataFrame(att)
    print(f'done: {len(a):,} attacks in {time.time() - t0:.0f} s wall; mean {a.seconds.mean():.2f} s per attack '
          f'(worker time), median {a.seconds.median():.2f}, max {a.seconds.max():.1f}')
    print(a.groupby(['model', 'K']).agg(n=('success', 'size'), success=('success', 'mean'), sec=('seconds', 'mean'),
                                        fee=('extra_fee_sat', 'mean'), ntx=('n_new_tx', 'mean')).to_string())


if __name__ == '__main__':
    main()

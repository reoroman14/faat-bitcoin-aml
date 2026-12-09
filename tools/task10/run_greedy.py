# -*- coding: utf-8 -*-
# Task 10, steps 7 and 9: the FAAT attack of task 7 (src\rse\search_rse.attack_row: task-5 greedy, D1 donors, stops at success)
# against a task-10 model. Copy of tools\task07\run_attacks.py; changes (reports\task_10_changes.md): the model interface is
# src\review\models; output data\review\attacks; the SGNN / V3 components of the final rows are not computed (the models
# trained from these rows do not use them), so there is no comps.npz.
# Usage: python run_greedy.py <run_name> <spec> <targets.csv> <budgets e.g. 5,10> <workers>
import json
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from review.common import ATTACKS, BUDGETS, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CHUNK = 8
_W = {}


def init_worker(spec):
    from review.models import global_data, make_scorer
    G, v3 = global_data('D1')
    _W.update(G=G, scorer=make_scorer(spec, G, v3))


def run_task(task):
    from rse.search_rse import attack_row
    K, B, rows = task
    out = []
    for extra in rows:
        r = attack_row(_W['G'], _W['scorer'], extra['address'], int(extra['step']), K, B, reserve=None)
        r.update({k: v for k, v in extra.items() if k not in ('address', 'step')})
        out.append(r)
    return out


def main():
    run, spec, targets_csv, budgets, workers = sys.argv[1:6]
    budgets = [int(x) for x in budgets.split(',')]
    workers = int(workers)
    out_dir = os.path.join(ATTACKS, run)
    refuse_if_exists(out_dir)
    tg = pd.read_csv(targets_csv)
    tg = tg.sort_values(['step', 'address'], kind='mergesort').reset_index(drop=True)
    recs = tg.to_dict('records')
    tasks = []
    for K in budgets:
        for s, g in tg.groupby('step', sort=True):
            rr = [recs[i] for i in g.index]
            for i in range(0, len(rr), CHUNK):
                tasks.append((K, BUDGETS[K], rr[i:i + CHUNK]))
    print(f'run {run}: scorer {spec}; {len(tg):,} target rows x budgets {budgets}; {len(tasks)} tasks; '
          f'{workers} workers', flush=True)
    os.makedirs(out_dir)
    t0 = time.time()
    att, edges, donors = [], [], []
    rid, rrole, rX = [], [], []
    hist = open(os.path.join(out_dir, 'history.jsonl'), 'w', encoding='utf-8')
    aid = 0
    with Pool(workers, initializer=init_worker, initargs=(spec,)) as pool:
        for k, res in enumerate(pool.imap_unordered(run_task, tasks)):
            for r in res:
                aid += 1
                for e in r.pop('edges'):
                    edges.append((aid,) + tuple(e))
                for d in r.pop('donors'):
                    donors.append((aid,) + tuple(d))
                nf = len(r['rows_final'])
                rid += [aid] * (nf + 1)
                rrole += [-1] + list(range(nf))
                rX.append(r.pop('row_initial')[None, :])
                rX.append(r.pop('rows_final'))
                for c in ('comp_initial', 'comp_final', 'scores_final'):
                    r.pop(c)
                hist.write(json.dumps({'attack_id': aid, 'history': r.pop('history')}) + '\n')
                r['attack_id'] = aid
                r['ops'] = json.dumps(r['ops'])
                r['new_addresses'] = json.dumps(r['new_addresses'])
                att.append(r)
            if (k + 1) % 20 == 0 or k + 1 == len(tasks):
                done = pd.DataFrame(att)
                print(f'{k + 1}/{len(tasks)} tasks, {len(att):,} attacks, success '
                      f'{done.success.mean():.3f}, {time.time() - t0:.0f} s', flush=True)
    hist.close()
    a = pd.DataFrame(att)
    first = ['attack_id', 'model', 'K', 'B_sat', 'address', 'step']
    a = a[first + [c for c in a.columns if c not in first]]
    a.to_csv(os.path.join(out_dir, 'attacks.csv'), index=False)
    pd.DataFrame(edges, columns=['attack_id', 'txId', 'address', 'direction', 'value_sat', 'block_number',
                                 'time_step', 'tx_out_other_sat', 'status']).to_csv(
        os.path.join(out_dir, 'edges.csv'), index=False)
    pd.DataFrame(donors, columns=['attack_id', 'txId', 'status', 'donor_txId', 'donor_exact_shape',
                                  'donor_txIds']).to_csv(os.path.join(out_dir, 'donors.csv'), index=False)
    np.savez_compressed(os.path.join(out_dir, 'rows.npz'), attack_id=np.array(rid), role=np.array(rrole),
                        X=np.vstack(rX))
    print(f'done: {len(a):,} attacks in {time.time() - t0:.0f} s wall; mean {a.seconds.mean():.2f} s/attack '
          f'(per process), max {a.seconds.max():.1f}', flush=True)
    print(a.groupby('K').agg(n=('success', 'size'), success=('success', 'mean'), sec=('seconds', 'mean'),
                             fee=('extra_fee_sat', 'mean'), ntx=('n_new_tx', 'mean'),
                             queries=('queries', 'mean')).to_string(), flush=True)


if __name__ == '__main__':
    main()

# -*- coding: utf-8 -*-
# Task 8: run one score-minimising attack strategy (src\robust\search: S1 greedy, S2 beam, S3 random restarts; D1
# donors, task-5 operations / checker / fee reserve = B) against one model, on a list of target rows, for the given
# budgets. Copy of tools\task07\run_attacks.py with the strategy as a parameter and the task-8 model specs
# (src\robust\models). Worker processes each hold the data, the model and (if needed) the fast SGNN scorer on the GPU;
# tasks are chunks of rows of one step.
# Usage:
#   python run_attacks.py <run_name> <spec> <S1|S2|S3> <targets.csv> <budgets e.g. 5,10> <workers>
#                         [--chunk n] [--width 8] [--patience 4] [--max-depth 30] [--restarts 5] [--floor x]
#   spec: rse:<name> | rsew:<name> | v2:<file> | tree:RF | tree:XGB | sgnn
#   --floor x: S2/S3 stop once the max score is below x (see src/robust/search.py); 'auto' = the lowest of the
#              model's own and equal-FPR thresholds (data/robust/eval/thresholds.csv); 'own' = its own threshold
#              (the weighted RSE models of step 4, which are studied at their own threshold only)
# Output: data\robust\attacks\<run_name>\ in the task-5 format (attacks.csv, edges.csv, donors.csv, history.jsonl,
# rows.npz) plus comps.npz (per attack and role: SGNN probability, embedding, V3 max/mean when the model computes
# them, model score). rows.npz / comps.npz role: -1 = initial row of the attacked address, 0 = its row in the returned
# (lowest max score) state, k >= 1 = k-th new address. Refuses to run if the output folder exists.
import json
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from robust.common import ATTACKS, BUDGETS, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

_W = {}


def opt(name, default, cast=int):
    a = sys.argv
    return cast(a[a.index(name) + 1]) if name in a else default


def floor_value(spec):
    f = opt('--floor', None, str)
    if f is None:
        return None
    if f == 'auto':
        from robust.common import EVAL
        th = pd.read_csv(os.path.join(EVAL, 'thresholds.csv'))
        return float(th[th.spec == spec].threshold.min())
    if f == 'own':
        from robust.models import load_rse_spec
        return float(load_rse_spec(spec).threshold)
    return float(f)


def init_worker(spec):
    from robust.models import global_data, make_scorer
    G, v3 = global_data()
    scorer, sgnn = make_scorer(spec, G, v3)
    _W.update(G=G, scorer=scorer)


def run_task(task):
    from robust.search import attack_row
    K, B, strategy, kw, rows = task
    out = []
    for extra in rows:
        r = attack_row(_W['G'], _W['scorer'], extra['address'], int(extra['step']), K, B, strategy, **kw)
        r.update({k: v for k, v in extra.items() if k not in ('address', 'step')})
        out.append(r)
    return out


def comp_arrays(c, n):
    p, e, v = c.get('sgnn_prob'), c.get('emb'), c.get('v3')
    return (np.asarray(p, dtype=np.float64) if p is not None else np.full(n, np.nan),
            np.asarray(e, dtype=np.float32) if e is not None else np.full((n, 64), np.nan, np.float32),
            np.asarray(v, dtype=np.float64) if v is not None else np.full((n, 2), np.nan))


def main():
    run, spec, strategy, targets_csv, budgets, workers = sys.argv[1:7]
    chunk = opt('--chunk', 4)
    kw = {'width': opt('--width', 8), 'patience': opt('--patience', 4), 'max_depth': opt('--max-depth', 30),
          'n_restarts': opt('--restarts', 5), 'seed': 1, 'floor': floor_value(spec)}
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
            for i in range(0, len(rr), chunk):
                tasks.append((K, BUDGETS[K], strategy, kw, rr[i:i + chunk]))
    print(f'run {run}: {spec} {strategy} {kw}; {len(tg):,} target rows x budgets {budgets}; {len(tasks)} tasks; '
          f'{workers} workers', flush=True)
    os.makedirs(out_dir)
    t0 = time.time()
    att, edges, donors = [], [], []
    rid, rrole, rX, cp, ce, cv, cs = [], [], [], [], [], [], []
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
                c0, c1 = r.pop('comp_initial'), r.pop('comp_final')
                p0, e0, v0 = comp_arrays(c0, 1)
                p1, e1, v1 = comp_arrays(c1, nf)
                cp += [p0[:1], p1]
                ce += [e0[:1], e1]
                cv += [v0[:1], v1]
                cs += [np.array([r['score_initial']]), r.pop('scores_final')]
                hist.write(json.dumps({'attack_id': aid, 'history': r.pop('history')}, default=float) + '\n')
                r['attack_id'] = aid
                r['ops'] = json.dumps(r['ops'])
                r['new_addresses'] = json.dumps(r['new_addresses'])
                r['search_params'] = json.dumps(r['search_params'])
                att.append(r)
            if (k + 1) % 10 == 0 or k + 1 == len(tasks):
                done = pd.DataFrame(att)
                print(f'{k + 1}/{len(tasks)} tasks, {len(att):,} attacks, success {done.success.mean():.3f}, '
                      f'{time.time() - t0:.0f} s', flush=True)
    hist.close()
    a = pd.DataFrame(att)
    first = ['attack_id', 'model', 'strategy', 'K', 'B_sat', 'address', 'step']
    a = a[first + [c for c in a.columns if c not in first]]
    a.to_csv(os.path.join(out_dir, 'attacks.csv'), index=False)
    pd.DataFrame(edges, columns=['attack_id', 'txId', 'address', 'direction', 'value_sat', 'block_number',
                                 'time_step', 'tx_out_other_sat', 'status']).to_csv(
        os.path.join(out_dir, 'edges.csv'), index=False)
    pd.DataFrame(donors, columns=['attack_id', 'txId', 'status', 'donor_txId', 'donor_exact_shape',
                                  'donor_txIds']).to_csv(os.path.join(out_dir, 'donors.csv'), index=False)
    np.savez_compressed(os.path.join(out_dir, 'rows.npz'), attack_id=np.array(rid), role=np.array(rrole),
                        X=np.vstack(rX))
    np.savez_compressed(os.path.join(out_dir, 'comps.npz'), attack_id=np.array(rid), role=np.array(rrole),
                        sgnn_prob=np.concatenate(cp), emb=np.vstack(ce), v3=np.vstack(cv), score=np.concatenate(cs))
    print(f'done: {len(a):,} attacks in {time.time() - t0:.0f} s wall; mean {a.seconds.mean():.2f} s/attack '
          f'(per process), max {a.seconds.max():.1f}', flush=True)
    print(a.groupby('K').agg(n=('success', 'size'), success=('success', 'mean'), sec=('seconds', 'mean'),
                             score_min=('score_min', 'median'), fee=('extra_fee_sat', 'mean'),
                             ntx=('n_new_tx', 'mean'), queries=('queries', 'mean')).to_string(), flush=True)


if __name__ == '__main__':
    main()

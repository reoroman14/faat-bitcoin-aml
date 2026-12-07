# -*- coding: utf-8 -*-
# Task 7: run the greedy feasible attack (src\rse\search_rse, D1 donors, task-5 operations / checker / fee reserve)
# against one target model, on a list of target rows, for the given budgets. Worker processes each hold the data,
# the target model and (if needed) the fast SGNN scorer on the GPU; tasks are chunks of rows of one step.
# Usage:
#   python run_attacks.py <run_name> <scorer> <targets.csv> <budgets e.g. 5,10> <workers> [--sgnn]
#   scorer: rse:<RSE model name> | v2:<V2 model file in data\rse\models> | or | sgnn
#   targets.csv: columns step, address (other columns, e.g. split, are carried into attacks.csv)
#   --sgnn: also load SGNN in the workers when the scorer itself does not use it (to record the SGNN components of the
#           final attacked rows, needed for the meta-learner augmentation)
# Output: data\rse\attacks\<run_name>\ in the task-5 format (attacks.csv, edges.csv, donors.csv, history.jsonl,
# rows.npz) plus comps.npz (per attack and role: SGNN probability, 64-d embedding, V3 max/mean, model score).
# rows.npz / comps.npz role: -1 = initial row of the attacked address, 0 = its final row, k >= 1 = k-th new address.
# Refuses to run if the output folder exists.
import json
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from rse.common import RSE_DATA, BUDGETS, FEE_TABLE, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CHUNK = 8
_W = {}


def v2_threshold(fname):
    # own validation-optimal threshold of a V2 model: <name>_info.json (augmented rounds) or, for the clean V2_r0,
    # models_step1.json (V2_check.threshold, equal to the task-5 threshold)
    p = os.path.join(RSE_DATA, 'models', fname.replace('.json', '_info.json'))
    if os.path.exists(p):
        with open(p, encoding='utf-8') as f:
            return json.load(f)['threshold']
    assert fname == 'V2_r0.json', fname
    with open(os.path.join(RSE_DATA, 'models', 'models_step1.json'), encoding='utf-8') as f:
        return json.load(f)['V2_check']['threshold']


def make_scorer(spec, need_sgnn):
    from attack.local_rebuild import GlobalData
    from attack.market import FeeTable
    from attack2.donors2 import VecDonor
    from rse.views import V3Scorer, load_booster, BoosterModel
    from rse import rse_model as RM
    G = GlobalData()
    G.fees = FeeTable(pd.read_csv(FEE_TABLE))
    G.vecdonor = VecDonor(G.edges, G.tx_class, G.tx_X, G.tx_pos, 'D1')
    G.keep_changed_features = False
    tz = np.load(os.path.join(RSE_DATA, 'v3', 'tx_scores.npz'))
    sc = pd.Series(tz['score'], index=tz['txId'])
    v3 = V3Scorer(load_booster(os.path.join(RSE_DATA, 'models', 'V3.json')), sc.loc[G.tx_pos.index].values,
                  G.tx_pos)
    sgnn = None
    kind, _, arg = spec.partition(':')
    if kind in ('rse', 'or', 'sgnn') or need_sgnn:
        from rse.sgnn_fast import FastSGNN
        sgnn = FastSGNN(max_steps=6)
    if kind == 'rse':
        rse = RM.load_rse(arg)
        if 'V1' not in rse.uses and not need_sgnn:
            sgnn = None
        scorer = RM.RSEScorer(rse, sgnn, v3)
    elif kind == 'v2':
        thr = v2_threshold(arg)
        scorer = RM.TreeScorer(BoosterModel(f'V2[{arg}]', load_booster(os.path.join(RSE_DATA, 'models', arg)), thr))
    elif kind == 'sgnn':
        scorer = RM.SGNNScorer(sgnn)
    elif kind == 'or':
        from attack.models import load_models
        tm = load_models(('RF', 'CS-XGB'), n_jobs=1)
        scorer = RM.ORScorer(sgnn, tm['RF'], tm['CS-XGB'])
    else:
        raise ValueError(spec)
    return G, scorer, sgnn, v3


def init_worker(spec, need_sgnn):
    G, scorer, sgnn, v3 = make_scorer(spec, need_sgnn)
    _W.update(G=G, scorer=scorer, sgnn=sgnn, v3=v3)


def run_task(task):
    from rse.search_rse import attack_row
    K, B, rows = task
    out = []
    for extra in rows:
        r = attack_row(_W['G'], _W['scorer'], extra['address'], int(extra['step']), K, B, reserve=None,
                       sgnn=_W['sgnn'], v3=_W['v3'])
        r.update({k: v for k, v in extra.items() if k not in ('address', 'step')})
        out.append(r)
    return out


def comp_arrays(c, n):
    p = c.get('sgnn_prob')
    e = c.get('emb')
    v = c.get('v3')
    return (np.asarray(p, dtype=np.float64) if p is not None else np.full(n, np.nan),
            np.asarray(e, dtype=np.float32) if e is not None else np.full((n, 64), np.nan, np.float32),
            np.asarray(v, dtype=np.float64) if v is not None else np.full((n, 2), np.nan))


def main():
    run, spec, targets_csv, budgets, workers = sys.argv[1:6]
    need_sgnn = '--sgnn' in sys.argv[6:]
    budgets = [int(x) for x in budgets.split(',')]
    workers = int(workers)
    out_dir = os.path.join(RSE_DATA, 'attacks', run)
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
          f'{workers} workers; sgnn components {need_sgnn}', flush=True)
    os.makedirs(out_dir)
    t0 = time.time()
    att, edges, donors = [], [], []
    rid, rrole, rX, cp, ce, cv, cs = [], [], [], [], [], [], []
    hist = open(os.path.join(out_dir, 'history.jsonl'), 'w', encoding='utf-8')
    aid = 0
    with Pool(workers, initializer=init_worker, initargs=(spec, need_sgnn)) as pool:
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
                p0, e0, v0 = comp_arrays(c0, len(c0['v3']) if c0.get('v3') is not None else 1)
                p1, e1, v1 = comp_arrays(c1, nf)
                cp += [p0[:1], p1]
                ce += [e0[:1], e1]
                cv += [v0[:1], v1]
                sf = r.pop('scores_final')
                cs += [np.array([r['score_initial']]), sf]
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
    np.savez_compressed(os.path.join(out_dir, 'comps.npz'), attack_id=np.array(rid), role=np.array(rrole),
                        sgnn_prob=np.concatenate(cp), emb=np.vstack(ce), v3=np.vstack(cv), score=np.concatenate(cs))
    print(f'done: {len(a):,} attacks in {time.time() - t0:.0f} s wall; mean {a.seconds.mean():.2f} s/attack '
          f'(per process), max {a.seconds.max():.1f}', flush=True)
    print(a.groupby('K').agg(n=('success', 'size'), success=('success', 'mean'), sec=('seconds', 'mean'),
                             fee=('extra_fee_sat', 'mean'), ntx=('n_new_tx', 'mean'),
                             queries=('queries', 'mean')).to_string(), flush=True)


if __name__ == '__main__':
    main()

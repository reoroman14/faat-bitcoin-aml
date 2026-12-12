# -*- coding: utf-8 -*-
# Task 19: run one attack against one model on a list of rows, with a chosen donor rule. Copy of tools\task15\run15.py (searches
# imported unchanged), changes in reports\task_19_changes.md:
#   - models from the task-19 registry (t19.REG: P2 models and the P3 models of data\v19\models), output in data\v19\attacks\<run>\;
#   - the generator is the task-5 grid (src\attack\search.candidates) for every attack: no extended grid is installed;
#   - --donor D1|D3|D4|D5 (tools\task19\donors19.install); at most 6 workers; no new row below 9.5 GB of free RAM.
# Attacks: greedy = src\rse\search_rse.attack_row (task-5/7 greedy, stops at the own threshold; FAAT training);
#          S1, S2 = src\robust\search.attack_row (task 8), floor = the lowest of the model's own and three validation-FPR thresholds.
# Usage: python run19.py <run> <model key> <attack> <targets.csv> <workers> [--K 5,10] [--donor D1] [--chunk n] [--rows n]
# Output: data\v19\attacks\<run>\ (attacks.csv, edges.csv, donors.csv, rows.npz). Refuses to overwrite.
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task19')
from t19 import ATTACKS19, BUDGETS, GUARD_GB, MAX_WORKERS, MIN_GB, REG, WORK19, MemWatch, free_ram, load_model, refuse_if_exists, \
    thresholds  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

_W = {}


def opt(name, default, cast=int):
    a = sys.argv
    return cast(a[a.index(name) + 1]) if name in a else default


def init_worker(key, attack, th, donor, work):
    import attack.local_rebuild as LR
    import robust.search as RS
    import rse.search_rse as SR
    import store
    from donors19 import install
    from rse.rse_model import TreeScorer
    G = store.load()

    def s0_of(G_, a, t):
        return G.s0[(a, int(t))]

    # starting states from the task-15 store instead of the full edge table (in memory only, the files are not touched)
    for m in (RS, SR, LR):
        m.extract_state = s0_of
    model = load_model(key, 1, th['own'])
    install(G, donor, model)
    _W.update(G=G, model=model, scorer=TreeScorer(model), th=th, floor=min(th.values()), attack=attack, work=work, donor=donor)


def one(rec):
    import store
    G, k, B = _W['G'], _W['attack'], BUDGETS[rec['K']]
    a, t = rec['address'], rec['step']
    G.s0 = {(a, t): store.state(rec['tree_index'], G)}
    assert G.s0[(a, t)].a == a and G.s0[(a, t)].t == t
    if k == 'greedy':
        import rse.search_rse as SR
        r = SR.attack_row(G, _W['scorer'], a, t, rec['K'], B, reserve=None)
        r['score_min'] = r['score_final_max']
    else:
        import robust.search as RS
        r = RS.attack_row(G, _W['scorer'], a, t, rec['K'], B, k, floor=_W['floor'])
    r['tree_index'] = rec['tree_index']
    G.vecdonor._ids_cache.clear()
    G.vecdonor._cand_cache.clear()
    return [r]


def run_task(task):
    i, recs = task
    while free_ram() < GUARD_GB:       # no new row while RAM is short
        time.sleep(3)
    out = [r for rec in recs for r in one(rec)]
    f = os.path.join(_W['work'], f'{i}.pkl')
    with open(f + '.tmp', 'wb') as h:
        pickle.dump(out, h)
    os.replace(f + '.tmp', f)
    return [(r['tree_index'], r['score_min'], r['stop'], r['queries'], len(r['ops']), r['seconds'], r['score_min'] < r['threshold'])
            for r in out]


def main():
    run, key, attack, targets, workers = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
    assert workers <= MAX_WORKERS and attack in ('greedy', 'S1', 'S2')
    Ks, chunk, donor = [int(x) for x in opt('--K', '10', str).split(',')], opt('--chunk', 1), opt('--donor', 'D1', str)
    out = os.path.join(ATTACKS19, run)
    refuse_if_exists(out)
    if free_ram() < GUARD_GB:
        sys.exit(f'not started: only {free_ram():.1f} GB of RAM free')
    mem = MemWatch()
    th = thresholds(key)
    s = pd.read_csv(targets)[['step', 'address', 'tree_index']]
    if '--rows' in sys.argv:
        s = s.iloc[np.random.RandomState(1).permutation(len(s))[:opt('--rows', len(s))]]
    s = s.sort_values(['step', 'address'], kind='mergesort')
    recs = [{'address': r.address, 'step': int(r.step), 'tree_index': int(r.tree_index), 'K': k} for k in Ks for r in s.itertuples()]
    work = os.path.join(WORK19, run)
    os.makedirs(work, exist_ok=True)
    tasks = [(i, recs[j:j + chunk]) for i, j in enumerate(range(0, len(recs), chunk))]
    todo = [x for x in tasks if not os.path.exists(os.path.join(work, f'{x[0]}.pkl'))]
    todo = [todo[i] for i in np.random.RandomState(1).permutation(len(todo))]
    print(f'{run}: {attack} on {REG[key][0]} ({key}); donor {donor}; {len(recs)} attacks ({len(tasks) - len(todo)} of {len(tasks)} chunks '
          f'already done); K {Ks}; thresholds {th}; {workers} workers; {mem.txt()}', flush=True)
    t0, done = time.time(), 0
    every = max(1, len(todo) // 40)
    if todo:
        with Pool(workers, initializer=init_worker, initargs=(key, attack, th, donor, work), maxtasksperchild=max(8, 200 // chunk)) as p:
            for k, x in enumerate(p.imap_unordered(run_task, todo)):
                done += len(x)
                if (k + 1) % every == 0 or k + 1 == len(todo):
                    e = time.time() - t0
                    print(f'{k + 1}/{len(todo)} chunks, {e:.0f} s, estimate for all {e / (k + 1) * len(todo):.0f} s; {mem.txt()}', flush=True)
    os.makedirs(out)
    att, edges, donors, rid, role, X, aid = [], [], [], [], [], [], 0
    for i, _ in tasks:
        with open(os.path.join(work, f'{i}.pkl'), 'rb') as h:
            rs = pickle.load(h)
        for r in rs:
            aid += 1
            edges += [(aid,) + tuple(e) for e in r.pop('edges')]
            donors += [(aid,) + tuple(e) for e in r.pop('donors')]
            x0, xf = r.pop('row_initial'), r.pop('rows_final')
            rid += [aid] * (len(xf) + 1)
            role += [-1] + list(range(len(xf)))
            X += [x0[None, :], xf]
            for k in ('comp_final', 'comp_initial', 'scores_final', 'history'):
                r.pop(k, None)
            for k in ('ops', 'new_addresses', 'search_params'):
                if k in r:
                    r[k] = json.dumps(r[k], default=float)
            att.append({'attack_id': aid, 'label': REG[key][0], 'model_key': key, 'attack': attack, 'donor': donor, **r})
    a = pd.DataFrame(att)
    a.to_csv(os.path.join(out, 'attacks.csv'), index=False)
    pd.DataFrame(edges, columns=['attack_id', 'txId', 'address', 'direction', 'value_sat', 'block_number', 'time_step', 'tx_out_other_sat',
                                 'status']).to_csv(os.path.join(out, 'edges.csv'), index=False)
    pd.DataFrame(donors, columns=['attack_id', 'txId', 'status', 'donor_txId', 'donor_exact_shape', 'donor_txIds']).to_csv(
        os.path.join(out, 'donors.csv'), index=False)
    np.savez_compressed(os.path.join(out, 'rows.npz'), attack_id=np.array(rid), role=np.array(role), X=np.vstack(X))
    print(f'done in {time.time() - t0:.0f} s; {len(a)} attacks; {a.seconds.mean():.2f} s per attack (per process), max {a.seconds.max():.0f}; '
          f'below the floor {int((a.score_min < min(th.values())).sum())}, below the own threshold {int((a.score_min < th["own"]).sum())}; '
          f'stop {a.stop.value_counts().head(6).to_dict()}; {workers} workers; {mem.txt()}', flush=True)


if __name__ == '__main__':
    main()

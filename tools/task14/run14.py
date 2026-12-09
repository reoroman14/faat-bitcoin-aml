# -*- coding: utf-8 -*-
# Task 14: run one part (1, 2 or 3; search14.py) against one model on a list of subset rows. Modelled on tools\task13\run_attacks.py
# and run_s4.py: CPU only, no start with less than 8 GB of free RAM, every finished row saved at once in data\v15\work\<run>\, so that a
# stopped run can be started again. Floor = the lowest of the model's own and three validation-FPR thresholds (task 8).
# Usage: python run14.py <run> <v2r2|csxgb> <part> <workers> [--rows n (first n of RandomState(1) order)] [--tree file.csv]
#                        [--width w --patience p --max-depth d]
# Output: data\v15\attacks\<run>\ (attacks.csv, edges.csv, donors.csv, rows.npz, history.jsonl; task-13 format without comps.npz).
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task14')
from t14 import ATTACKS, B_SAT, K, MIN_GB, MODELS, MemWatch, RSE, SUBSET, WORK, free_ram, refuse_if_exists, thresholds  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BY = {sh: (lab, spec) for lab, (sh, spec) in MODELS.items()}
_W = {}


def opt(name, default, cast=int):
    a = sys.argv
    return cast(a[a.index(name) + 1]) if name in a else default


def init_worker(short, part, floor, over, work):
    import slim
    from rse.rows import v2_threshold
    from rse.rse_model import TreeScorer
    from rse.views import BoosterModel, load_booster
    from search14 import ChunkScorer
    f = BY[short][1].split(':')[1]
    m = BoosterModel(f'V2[{f}]', load_booster(os.path.join(RSE, 'models', f)), v2_threshold(f))
    c = np.load(os.path.join(WORK, 'contributions.npz'))
    sur = None
    if part == 3:
        from sur14 import Surrogate
        sur = Surrogate(short)
    _W.update(G=slim.load(), scorer=ChunkScorer(TreeScorer(m)), part=part, floor=floor, over=over, work=work, sur=sur,
              contrib=dict(zip(c['tree_index'].tolist(), c['contrib'])))


def run_task(rec):
    from search14 import attack_row
    while free_ram() < MIN_GB + 1.5:     # no new row while RAM is short
        time.sleep(5)
    r = attack_row(_W['G'], _W['scorer'], rec['address'], rec['step'], K, B_SAT, _W['part'], _W['floor'],
                   contrib=_W['contrib'][rec['tree_index']], sur=_W['sur'], **_W['over'])
    r['tree_index'] = rec['tree_index']
    _W['G'].vecdonor._ids_cache.clear()
    f = os.path.join(_W['work'], f'{rec["tree_index"]}.pkl')
    with open(f + '.tmp', 'wb') as h:
        pickle.dump(r, h)
    os.replace(f + '.tmp', f)
    return rec['tree_index'], r['score_min'], r['stop'], r['queries'], len(r['history']), r['seconds']


def main():
    run, short, part, workers = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    lab, _ = BY[short]
    out = os.path.join(ATTACKS, run)
    refuse_if_exists(out)
    if free_ram() < MIN_GB:
        sys.exit(f'not started: only {free_ram():.1f} GB of RAM free')
    mem = MemWatch()
    th = thresholds(lab)
    floor = min(th.values())
    over = {k.replace('-', '_'): opt('--' + k, None) for k in ('width', 'patience', 'max-depth') if '--' + k in sys.argv}
    s = pd.read_csv(SUBSET)
    if '--tree' in sys.argv:
        s = s[s.tree_index.isin(pd.read_csv(opt('--tree', None, str)).tree_index)]
    perm = np.random.RandomState(1).permutation(len(s))
    s = s.iloc[perm[:opt('--rows', len(s))]]
    recs = [{'address': r.address, 'step': int(r.step), 'tree_index': int(r.tree_index)} for r in s.itertuples()]
    work = os.path.join(WORK, run)
    os.makedirs(work, exist_ok=True)
    todo = [r for r in recs if not os.path.exists(os.path.join(work, f'{r["tree_index"]}.pkl'))]
    print(f'{run}: part {part} on {lab}; {len(recs)} rows ({len(recs) - len(todo)} already done); floor {floor:.6f}; overrides {over}; '
          f'{workers} workers; {mem.txt()}', flush=True)
    t0 = time.time()
    if todo:
        with Pool(workers, initializer=init_worker, initargs=(short, part, floor, over, work), maxtasksperchild=8) as pool:
            for k, (ti, sc, stop, q, dep, sec) in enumerate(pool.imap_unordered(run_task, todo)):
                print(f'{k + 1}/{len(todo)} row {ti}: lowest score {sc:.4f}, {stop}, {q:,} queries, {dep} depths, {sec:.0f} s; '
                      f'{time.time() - t0:.0f} s; {mem.txt()}', flush=True)
    recs.sort(key=lambda r: (r['step'], r['address']))
    os.makedirs(out)
    att, edges, donors, rid, role, X = [], [], [], [], [], []
    hist = open(os.path.join(out, 'history.jsonl'), 'w', encoding='utf-8')
    for aid, rec in enumerate(recs, 1):
        with open(os.path.join(work, f'{rec["tree_index"]}.pkl'), 'rb') as h:
            r = pickle.load(h)
        edges += [(aid,) + tuple(e) for e in r.pop('edges')]
        donors += [(aid,) + tuple(e) for e in r.pop('donors')]
        x0, xf = r.pop('row_initial'), r.pop('rows_final')
        rid += [aid] * (len(xf) + 1)
        role += [-1] + list(range(len(xf)))
        X += [x0[None, :], xf]
        hist.write(json.dumps({'attack_id': aid, 'history': r.pop('history')}, default=float) + '\n')
        for k in ('comp_final', 'comp_initial', 'scores_final'):
            r.pop(k, None)
        for k in ('ops', 'new_addresses', 'search_params'):
            r[k] = json.dumps(r[k])
        att.append({'attack_id': aid, 'label': lab, 'part': part, **r})
    hist.close()
    a = pd.DataFrame(att)
    a.to_csv(os.path.join(out, 'attacks.csv'), index=False)
    pd.DataFrame(edges, columns=['attack_id', 'txId', 'address', 'direction', 'value_sat', 'block_number', 'time_step', 'tx_out_other_sat',
                                 'status']).to_csv(os.path.join(out, 'edges.csv'), index=False)
    pd.DataFrame(donors, columns=['attack_id', 'txId', 'status', 'donor_txId', 'donor_exact_shape', 'donor_txIds']).to_csv(
        os.path.join(out, 'donors.csv'), index=False)
    np.savez_compressed(os.path.join(out, 'rows.npz'), attack_id=np.array(rid), role=np.array(role), X=np.vstack(X))
    print(f'done in {time.time() - t0:.0f} s; {a.seconds.mean():.1f} s per row (per process), max {a.seconds.max():.0f}; below the floor '
          f'{int((a.stop == "below floor").sum())}/{len(a)}; stop {a.stop.value_counts().to_dict()}; {workers} workers; {mem.txt()}',
          flush=True)


if __name__ == '__main__':
    main()

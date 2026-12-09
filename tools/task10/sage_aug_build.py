# -*- coding: utf-8 -*-
# Task 10, step 9b: extra nodes of the GraphSAGE train graphs (src\review\sage_aug) from the saved FAAT attacks that trained
# V2_r2 (data\rse\attacks\r1_v2_fit, r1_rse_fit, r2_v2_fit, r2_rse_fit: every attack with at least one operation; 72,909 + 18,873
# address rows). Attacks without an operation are skipped, as in tools\task07\build_round.
# Usage: python sage_aug_build.py <workers> [--pilot]   (pilot: 2 steps, nothing written)
#        python sage_aug_build.py <workers> --runs <out name> <run dir> [<run dir> ...]   other attack runs
# Check on 10 random attacks per step: the score of the seed-1 task-9 model from these inputs against the attack-time rescorer
# (SageScorer.score_delta), with the clean neighbours used for DEG_COPY (reported, not asserted) and with DEG_COPY = inf
# (must be equal).
# Output: data\review\sage\<out name>\<run>_step_XX.npz (refuses to overwrite).
import json
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from review.common import REVIEW, RSE_DATA, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RUNS = [os.path.join(RSE_DATA, 'attacks', r) for r in ('r1_v2_fit', 'r1_rse_fit', 'r2_v2_fit', 'r2_rse_fit')]
NEW_TX = 10_000_000_000
_W = {}


def init(out):
    import torch
    torch.set_num_threads(1)
    from final.sage import SageScorer
    _W.update(sc=SageScorer(1), out=out, ed={})


def task(a):
    run, t, pilot = a
    from review.sage_aug import layer_inputs, score_from_inputs
    sc = _W['sc']
    if run not in _W['ed']:
        at = pd.read_csv(os.path.join(run, 'attacks.csv'))
        at = at[at.iterations >= 1]
        e = pd.read_csv(os.path.join(run, 'edges.csv'), usecols=['attack_id', 'txId', 'address', 'direction', 'time_step'],
                        dtype={'txId': 'int64'})
        z = np.load(os.path.join(run, 'rows.npz'))
        _W['ed'] = {run: (at, e, z['attack_id'], z['role'], z['X'])}
    at, e, raid, rrole, rX = _W['ed'][run]
    q = at[at.step == t]
    eb = {k: v for k, v in e[e.attack_id.isin(q.attack_id)].groupby('attack_id')}
    m = (rrole >= 0) & np.isin(raid, q.attack_id.values)
    aid, X = raid[m], rX[m]
    start = {k: i for k, i in zip(*np.unique(aid, return_index=True))}
    g = sc.step(t)
    Mc = g.S / np.maximum(g.deg, 1.0)[:, None]
    rng = np.random.RandomState(t)
    chk = set(rng.choice(q.attack_id.values, min(10, len(q)), replace=False)) if len(q) else set()
    XX, MM, tgt, tr, rptr, cols = [], [], [], [], [0], []
    off, d1, d2 = 0, [0.0], [0.0]
    for r in q.itertuples():
        att = [r.address] + json.loads(r.new_addresses)
        s = start[r.attack_id]
        rows = X[s:s + len(att)]
        assert (aid[s:s + len(att)] == r.attack_id).all()
        touched = []
        for x, h in eb[r.attack_id].groupby('txId', sort=True):
            touched.append((None if x >= NEW_TX else int(x), h.address[h.direction == 'in'].tolist(),
                            h.address[h.direction == 'out'].tolist()))
        x, mm, nbr = layer_inputs(g, sc.mn, sc.sc, touched, att, rows)
        if r.attack_id in chk:
            ref = sc.score_delta(g, touched, att, rows)
            full = layer_inputs(g, sc.mn, sc.sc, touched, att, rows, np.inf)
            d1.append(np.abs(score_from_inputs(sc.w, *full, g.X, Mc) - ref).max())
            d2.append(np.abs(score_from_inputs(sc.w, x, mm, nbr, g.X, Mc) - ref).max())
        XX.append(x.astype(np.float32))
        MM.append(mm.astype(np.float32))
        for k, (ex, cl) in enumerate(nbr):
            tgt.append(off + k)
            tr.append(r.attack_id)
            # column index: clean node < n, extra node n + index
            c = np.concatenate([cl, g.n + off + np.array(ex, dtype=np.int64)])
            cols.append(c)
            rptr.append(rptr[-1] + len(c))
        off += len(x)
    if tgt and not pilot:
        np.savez(os.path.join(_W['out'], f'{os.path.basename(run)}_step_{t:02d}.npz'), X=np.vstack(XX), M=np.vstack(MM),
                 target=np.array(tgt), attack_id=np.array(tr), indptr=np.array(rptr), indices=np.concatenate(cols), n=g.n)
    return os.path.basename(run), t, len(q), len(tgt), off, rptr[-1], max(d1), max(d2)


def main():
    workers, pilot = int(sys.argv[1]), '--pilot' in sys.argv
    runs, name = RUNS, 'aug'
    if '--runs' in sys.argv:
        k = sys.argv.index('--runs')
        name, runs = sys.argv[k + 1], sys.argv[k + 2:]
    out = os.path.join(REVIEW, 'sage', name)
    if not pilot:
        refuse_if_exists(out)
        os.makedirs(out)
    t0 = time.time()
    tasks = [(r, t, pilot) for r in runs for t in (range(1, 31) if not pilot else (5, 22))]
    with Pool(workers, initializer=init, initargs=(out,)) as pool:
        res = list(pool.imap(task, tasks, chunksize=max(1, len(tasks) // (workers * 2))))
    d = pd.DataFrame(res, columns=['run', 'step', 'attacks', 'added_nodes', 'extra_rows', 'links', 'diff_exact', 'diff_used'])
    if not pilot:
        d.to_csv(os.path.join(out, 'counts.csv'), index=False)
    print(d.to_string() if pilot else d.groupby('run', sort=False).agg(
        {'attacks': 'sum', 'added_nodes': 'sum', 'extra_rows': 'sum', 'links': 'sum', 'diff_exact': 'max', 'diff_used': 'max'}))
    print(f'{time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()

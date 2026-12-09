# -*- coding: utf-8 -*-
# Task 10, step 9a: unconstrained feature-space attack (src\review\unconstrained, the task-5 runner) on the illicit P2 FIT
# rows that a model flags at its own threshold.
# Usage: python run_unconstrained.py <run name> <spec: v2:<file> | v2n:<file>> <targets.csv> <workers>
# Output: data\review\attacks\<run name>\ unconstrained.csv and rows.npz (tree_index, edit number, is_last, X of every row of
# the greedy paths). Refuses to overwrite.
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from review.common import ATTACKS, MODELS, RSE_DATA, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

_W = {}


def init(spec):
    from attack.data import load_tree_data, p2_selectors
    from review.unconstrained import make_grid
    from rse.views import load_booster
    d = load_tree_data()
    kind, _, arg = spec.partition(':')
    if kind == 'v2':
        from rse.rows import v2_threshold
        b, thr = load_booster(os.path.join(RSE_DATA, 'models', arg), 1), v2_threshold(arg)
    else:
        from review.models import own_threshold
        b, thr = load_booster(os.path.join(MODELS, arg), 1), own_threshold(arg)
    gj, gv = make_grid(d['X'][p2_selectors(d)['fit']])
    _W.update(X=d['X'], thr=thr, gj=gj, gv=gv, score=lambda X: b.inplace_predict(X).astype(np.float64))


def task(rows):
    from review.unconstrained import attack_one
    out = []
    for i in rows:
        ok, path, s = attack_one(_W['score'], _W['thr'], _W['X'][i].astype(np.float64), _W['gj'], _W['gv'])
        out.append((int(i), ok, np.array(path).reshape(-1, 237), s))
    return out


def main():
    run, spec, targets, workers = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    out = os.path.join(ATTACKS, run)
    refuse_if_exists(out)
    ix = pd.read_csv(targets).tree_index.values
    t0 = time.time()
    tasks = [ix[i:i + 20] for i in range(0, len(ix), 20)]
    with Pool(workers, initializer=init, initargs=(spec,)) as pool:
        res = []
        for k, r in enumerate(pool.imap(task, tasks)):
            res += r
            if (k + 1) % 50 == 0:
                print(f'{k + 1}/{len(tasks)} tasks, {time.time() - t0:.0f} s', flush=True)
    os.makedirs(out)
    d = pd.DataFrame([(i, ok, len(p), s) for i, ok, p, s in res], columns=['tree_index', 'success_at', 'edits', 'score'])
    d.to_csv(os.path.join(out, 'unconstrained.csv'), index=False)
    ti = np.concatenate([[i] * len(p) for i, _, p, _ in res]).astype('int64')
    ed = np.concatenate([np.arange(1, len(p) + 1) for _, _, p, _ in res]).astype('int64')
    last = np.concatenate([np.arange(1, len(p) + 1) == len(p) for _, _, p, _ in res]).astype(bool)
    np.savez_compressed(os.path.join(out, 'rows.npz'), tree_index=ti, edit=ed, last=last,
                        X=np.vstack([p for _, _, p, _ in res]))
    print(f'{spec}: {len(d)} rows, success within 5 / 10 / 20 edits ' + ' / '.join(
        f'{((d.success_at > 0) & (d.success_at <= c)).mean():.4f}' for c in (5, 10, 20)) +
        f'; mean edits {d.edits.mean():.2f}; path rows {len(ti)}; {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()

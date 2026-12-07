# -*- coding: utf-8 -*-
# Task 5, step 6: reference attack without feasibility (feature space only). This is the upper bound that shows how
# much the feasibility rules cost the attacker. It ignores transactions completely: no new addresses, no budget, no
# consistency between features.
# For every illicit P2 test row a model flags correctly (the same rows as the feasible attack), a greedy search edits
# the values of the attacked row's 237 features directly. At each step it considers every feature not yet edited and
# every value on a grid for that feature (the 0, 5, ..., 100 % quantiles over the P2 training (fit) rows, so each
# value stays inside the training range), and keeps the single (feature, value) edit that reduces the model score the
# most (ties: smaller feature index, then smaller value). It halts when the score falls below the threshold, when no
# edit reduces the score, or after 20 edited features. The greedy path is independent of the cap, so one run yields
# the result for caps of 5, 10 and 20 edited features (an attack counts under cap L if its score first fell below the
# threshold after at most L edits).
# Usage: python run_unconstrained.py <out name> [workers]
# Output: data\attacks\<out name>\unconstrained.csv (refuses to run if the folder exists)
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')

MAX_FEATURES = 20
QUANTILES = np.linspace(0, 1, 21)
SCORES = r'D:\BitcoinAML_SGNN\data\attacks\models\p2_scores.csv'
OUT_ROOT = r'D:\BitcoinAML_SGNN\data\attacks'
CHUNK = 20
_M, _GRID, _X = None, None, None


def init_worker():
    global _M, _GRID, _X
    from attack.data import load_tree_data, p2_selectors
    from attack.models import load_models
    d = load_tree_data()
    sel = p2_selectors(d)
    Xf = d['X'][sel['fit']]
    _GRID = [np.unique(np.quantile(Xf[:, j], QUANTILES)) for j in range(Xf.shape[1])]
    _X = d['X']
    _M = load_models(n_jobs=1)


def attack_one(model, x0):
    # greedy feature-space search; returns (edits_needed_for_success or -1, edited feature indices, score path)
    thr = model.threshold
    x = x0.copy()
    s = float(model.score(x[None, :])[0])
    edited, path = [], [s]
    success_at = -1
    while s >= thr and len(edited) < MAX_FEATURES:
        rowsC, meta = [], []
        for j, grid in enumerate(_GRID):
            if j in edited:
                continue
            for val in grid:
                if val == x[j]:
                    continue
                r = x.copy()
                r[j] = val
                rowsC.append(r)
                meta.append((j, val))
        sc = model.score(np.asarray(rowsC))
        k = int(np.argmin(sc))
        # ties: smallest score, then smallest feature index, then smallest value
        best = min(range(len(meta)), key=lambda i: (sc[i], meta[i][0], meta[i][1]))
        j, val = meta[best]
        if sc[best] >= s:                     # no edit reduces the score
            break
        x[j] = val
        s = float(sc[best])
        edited.append(j)
        path.append(s)
        if s < thr:
            success_at = len(edited)
            break
    return success_at, edited, path


def run_task(task):
    model_name, rows = task
    m = _M[model_name]
    out = []
    for tree_index in rows:
        success_at, edited, path = attack_one(m, _X[tree_index])
        out.append({'model': model_name, 'tree_index': int(tree_index), 'edits': success_at if success_at > 0 else len(edited),
                    'success_at': success_at, 'succ5': 0 < success_at <= 5, 'succ10': 0 < success_at <= 10,
                    'succ20': 0 < success_at <= 20, 'score_initial': path[0], 'score_final': path[-1],
                    'edited_features': ' '.join(map(str, edited))})
    return out


def main():
    run = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    out_dir = os.path.join(OUT_ROOT, run)
    if os.path.exists(out_dir):
        sys.exit(f'refusing to run: {out_dir} exists')
    sc = pd.read_csv(SCORES)
    ill = sc[(sc.split == 'test') & (sc.y == 1)]
    tasks = []
    for m in ['RF', 'XGB', 'CS-XGB']:
        rows = ill[ill[f'flag_{m}'] == 1]['tree_index'].tolist()
        for i in range(0, len(rows), CHUNK):
            tasks.append((m, rows[i:i + CHUNK]))
    print(f'unconstrained {run}: rows flagged per model '
          + '/'.join(str(int(ill[f'flag_{m}'].sum())) for m in ['RF', 'XGB', 'CS-XGB'])
          + f'; {len(tasks)} tasks; {workers} workers', flush=True)
    os.makedirs(out_dir)
    t0 = time.time()
    res = []
    with Pool(workers, initializer=init_worker) as pool:
        for k, r in enumerate(pool.imap_unordered(run_task, tasks)):
            res += r
            if (k + 1) % 20 == 0 or k + 1 == len(tasks):
                print(f'{k + 1}/{len(tasks)} tasks, {len(res):,} rows, {time.time() - t0:.0f} s', flush=True)
    df = pd.DataFrame(res)
    df.to_csv(os.path.join(out_dir, 'unconstrained.csv'), index=False)
    print(f'done in {time.time() - t0:.0f} s')
    print(df.groupby('model')[['succ5', 'succ10', 'succ20']].mean().to_string())


if __name__ == '__main__':
    main()

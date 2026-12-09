# -*- coding: utf-8 -*-
# Task 10, step 9a: the task-5 feature-space attack (tools\task05\run_unconstrained.attack_one) against one XGBoost booster,
# returning the edited rows. Copy of that function with these changes (reports\task_10_changes.md): the model is a booster
# passed as an argument; every row of the greedy path (after 1, 2, ... edits) is returned, not only the score path; the
# candidate rows are built as one array (same candidates, same tie rule: lowest score, smaller feature index, smaller value).
import numpy as np

MAX_FEATURES = 20
QUANTILES = np.linspace(0, 1, 21)


def make_grid(Xf):
    # the 0, 5, ..., 100 % quantiles of every feature over the P2 fit rows (as task 5)
    g = [np.unique(np.quantile(Xf[:, j], QUANTILES)) for j in range(Xf.shape[1])]
    return np.concatenate([np.full(len(v), j) for j, v in enumerate(g)]), np.concatenate(g)


def attack_one(score, thr, x0, gj, gv):
    # returns (number of edits at success or -1, list of rows along the path, final score)
    x = x0.copy()
    s = float(score(x[None, :])[0])
    edited, path = [], []
    ok = -1
    free = np.ones(len(gj), dtype=bool)
    while s >= thr and len(edited) < MAX_FEATURES:
        c = np.where(free & (gv != x[gj]))[0]
        R = np.repeat(x[None, :], len(c), axis=0)
        R[np.arange(len(c)), gj[c]] = gv[c]
        sc = score(R)
        # gj and gv are sorted by (feature, value), so the first minimum is the task-5 tie rule
        k = int(np.argmin(sc))
        if sc[k] >= s:
            break
        j = gj[c[k]]
        x = R[k].copy()
        s = float(sc[k])
        edited.append(int(j))
        free[gj == j] = False
        path.append(x)
        if s < thr:
            ok = len(edited)
            break
    return ok, path, s

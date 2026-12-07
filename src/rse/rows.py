# -*- coding: utf-8 -*-
# Task 7: scores of the unmodified labelled P2 rows (fit / val / test) for every model of the task, from the saved
# base components (data\rse\base_components.npz: SGNN probability and embedding, V3 max/mean) and the 237-feature
# tree rows (tools\task04\out\tree_data_causal.npz).
import json
import os

import numpy as np
import pandas as pd

from rse.common import RSE_DATA, SGNN_THR, TREE_SCORES

_CACHE = {}


def base():
    if 'comp' not in _CACHE:
        from attack.data import load_tree_data
        c = dict(np.load(os.path.join(RSE_DATA, 'base_components.npz'), allow_pickle=False))
        c['X'] = load_tree_data()['X'][c['tree_index']]
        _CACHE['comp'] = c
    return _CACHE['comp']


def v2_threshold(fname):
    p = os.path.join(RSE_DATA, 'models', fname.replace('.json', '_info.json'))
    if os.path.exists(p):
        with open(p, encoding='utf-8') as f:
            return json.load(f)['threshold']
    assert fname == 'V2_r0.json', fname
    with open(os.path.join(RSE_DATA, 'models', 'models_step1.json'), encoding='utf-8') as f:
        return json.load(f)['V2_check']['threshold']


def score_rows(spec, c=None):
    # returns (score, threshold) over all base rows for spec = rse:<name> | v2:<file> | sgnn | RF | XGB | CS-XGB | or
    from rse.views import load_booster
    c = base() if c is None else c
    kind, _, arg = spec.partition(':')
    if kind == 'rse':
        from rse.rse_model import load_rse
        r = load_rse(arg, nthread=16)
        F = r.frame(c['sgnn_prob'], c['emb'], r.v2_score(c['X']), c['v3_max'], c['v3_mean'])
        return r.predict(F), r.threshold
    if kind == 'v2':
        b = load_booster(os.path.join(RSE_DATA, 'models', arg), 16)
        return b.inplace_predict(c['X']).astype(np.float64), v2_threshold(arg)
    if kind == 'sgnn':
        return c['sgnn_prob'].astype(np.float64), SGNN_THR
    if kind in ('RF', 'XGB', 'CS-XGB'):
        from attack.models import load_models
        m = load_models((kind,), n_jobs=16)[kind]
        return m.score(c['X']), m.threshold
    if kind == 'or':
        from attack.models import load_models
        ms = load_models(('RF', 'CS-XGB'), n_jobs=16)
        marg = np.maximum(np.maximum(c['sgnn_prob'] - SGNN_THR, ms['RF'].score(c['X']) - ms['RF'].threshold),
                          ms['CS-XGB'].score(c['X']) - ms['CS-XGB'].threshold)
        return marg, 0.0
    raise ValueError(spec)


def stratified(df, n, seed=1):
    # n rows sampled proportionally by step (each step at least one row), numpy RandomState(seed); as task 6
    rng = np.random.RandomState(seed)
    if n >= len(df):
        return df
    frac = n / len(df)
    parts = []
    for s, g in df.groupby('step'):
        k = max(1, min(int(round(len(g) * frac)), len(g)))
        parts.append(g.iloc[np.sort(rng.choice(len(g), size=k, replace=False))])
    out = pd.concat(parts)
    if len(out) > n:
        out = out.iloc[np.sort(rng.choice(len(out), size=n, replace=False))]
    return out.sort_values(['step', 'address'])

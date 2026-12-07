# -*- coding: utf-8 -*-
# Task 8: the compared models behind one interface (read only), and their scores on the clean P2 rows.
# Model specs:
#   rse:<name>    an RSE variant of task 7 (data\rse\models\<name>\, src\rse\rse_model.load_rse)
#   rsew:<name>   an RSE variant rebuilt in task 8 with weighted augmentation (data\robust\models\<name>\, same
#                 format as task 7: spec.json + meta.joblib; its V2 file lives in data\robust\models too)
#   v2:<file>     a task-7 V2 booster attacked on its own (V2_r0 = task-5 cost-sensitive XGBoost, V2_r2 = after round 2)
#                 with its own validation threshold (src\rse\rows.v2_threshold)
#   tree:RF | tree:XGB   the task-5 models (src\attack\models)
#   sgnn          SGNN alone (src\rse\sgnn_fast, corrected graph), decision probability >= 0.5
# make_scorer() builds the attack-time scorer (src\rse\rse_model scorers, unchanged); score_rows() gives the score of
# every unmodified labelled P2 row (fit / val / test) and the model's own threshold.
import json
import os

import joblib
import numpy as np
import pandas as pd

from robust.common import FEE_TABLE, MODELS, RSE_DATA


def load_rse_dir(name, model_dir, nthread=1):
    # copy of src\rse\rse_model.load_rse with the model folder as a parameter (task-7 loader reads data\rse only)
    from rse.rse_model import RSE
    from rse.views import load_booster
    d = os.path.join(model_dir, name)
    with open(os.path.join(d, 'spec.json'), encoding='utf-8') as f:
        spec = json.load(f)
    meta = joblib.load(os.path.join(d, 'meta.joblib'))
    pca = joblib.load(os.path.join(RSE_DATA, 'models', 'pca.joblib'))
    v2 = load_booster(os.path.join(model_dir, spec['v2_file']), nthread)
    return RSE(name, spec['feats'], spec['kind'], spec['threshold'], meta, pca, v2)


def load_rse_spec(spec, nthread=1):
    kind, _, arg = spec.partition(':')
    if kind == 'rse':
        from rse.rse_model import load_rse
        return load_rse(arg, nthread)
    if kind == 'rsew':
        return load_rse_dir(arg, MODELS, nthread)
    raise ValueError(spec)


def global_data():
    from attack.local_rebuild import GlobalData
    from attack.market import FeeTable
    from attack2.donors2 import VecDonor
    from rse.views import V3Scorer, load_booster
    G = GlobalData()
    G.fees = FeeTable(pd.read_csv(FEE_TABLE))
    G.vecdonor = VecDonor(G.edges, G.tx_class, G.tx_X, G.tx_pos, 'D1')
    G.keep_changed_features = False
    tz = np.load(os.path.join(RSE_DATA, 'v3', 'tx_scores.npz'))
    sc = pd.Series(tz['score'], index=tz['txId'])
    v3 = V3Scorer(load_booster(os.path.join(RSE_DATA, 'models', 'V3.json')), sc.loc[G.tx_pos.index].values,
                  G.tx_pos)
    return G, v3


def needs_gpu(spec):
    kind, _, _ = spec.partition(':')
    if kind in ('rse', 'rsew'):
        return 'V1' in load_rse_spec(spec).uses
    return kind == 'sgnn'


def make_scorer(spec, G, v3, sgnn_steps=6):
    # returns (scorer, sgnn); same scorer classes as task 7 (src\rse\rse_model)
    from rse import rse_model as RM
    from rse.rows import v2_threshold
    from rse.views import BoosterModel, load_booster
    kind, _, arg = spec.partition(':')
    sgnn = None
    if kind in ('rse', 'rsew'):
        rse = load_rse_spec(spec)
        if 'V1' in rse.uses:
            from rse.sgnn_fast import FastSGNN
            sgnn = FastSGNN(max_steps=sgnn_steps)
        return RM.RSEScorer(rse, sgnn, v3), sgnn
    if kind == 'v2':
        thr = v2_threshold(arg)
        return RM.TreeScorer(BoosterModel(f'V2[{arg}]', load_booster(os.path.join(RSE_DATA, 'models', arg)),
                                          thr)), None
    if kind == 'tree':
        from attack.models import load_models
        return RM.TreeScorer(load_models((arg,), n_jobs=1)[arg]), None
    if kind == 'sgnn':
        from rse.sgnn_fast import FastSGNN
        sgnn = FastSGNN(max_steps=sgnn_steps)
        return RM.SGNNScorer(sgnn), sgnn
    raise ValueError(spec)


def score_rows(spec, c=None):
    # (score over all base rows, own threshold); extends src\rse\rows.score_rows with tree:<m> and rsew:<name>
    from rse.rows import base, score_rows as rse_score_rows
    c = base() if c is None else c
    kind, _, arg = spec.partition(':')
    if kind == 'tree':
        return rse_score_rows(arg, c)
    if kind == 'rsew':
        r = load_rse_dir(arg, MODELS, nthread=16)
        F = r.frame(c['sgnn_prob'], c['emb'], r.v2_score(c['X']), c['v3_max'], c['v3_mean'])
        return r.predict(F), r.threshold
    return rse_score_rows(spec, c)

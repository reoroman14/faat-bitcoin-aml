# -*- coding: utf-8 -*-
# Task 10: the new models behind the task-8 / task-9 interface (every other spec goes to src\final\models unchanged).
#   v2a:<file>    XGBoost on the 55 causal address features only (data\review\models); the 237-feature row is cut to its
#                 first 55 columns (the task-4 wallet features)
#   v2n:<file>    V2 trained with another augmentation (data\review\models), 237 features
#   sagef:<name>  GraphSAGE trained with attacked addresses (data\review\sage\<name>)
# global_data(mode): copy of src\robust\models.global_data with the donor rule (D0, D1 or D2) as a parameter.
import json
import os

import numpy as np
import pandas as pd

from review.common import FEE_TABLE, MODELS, REVIEW, RSE_DATA

N_ADDR_FEATS = 55


def global_data(mode='D1'):
    from attack.local_rebuild import GlobalData
    from attack.market import FeeTable
    from attack2.donors2 import VecDonor
    from rse.views import V3Scorer, load_booster
    G = GlobalData()
    G.fees = FeeTable(pd.read_csv(FEE_TABLE))
    G.vecdonor = VecDonor(G.edges, G.tx_class, G.tx_X, G.tx_pos, mode)
    G.keep_changed_features = False
    tz = np.load(os.path.join(RSE_DATA, 'v3', 'tx_scores.npz'))
    sc = pd.Series(tz['score'], index=tz['txId'])
    v3 = V3Scorer(load_booster(os.path.join(RSE_DATA, 'models', 'V3.json')), sc.loc[G.tx_pos.index].values, G.tx_pos)
    return G, v3


class AddrOnlyModel:
    # attack interface (score, threshold, name) of a booster on the first 55 columns
    def __init__(self, name, booster, threshold):
        self.name, self.booster, self.threshold = name, booster, float(threshold)

    def score(self, X):
        return self.booster.inplace_predict(np.asarray(X, dtype=np.float64)[:, :N_ADDR_FEATS]).astype(np.float64)


def own_threshold(fname):
    with open(os.path.join(MODELS, fname.replace('.json', '_info.json')), encoding='utf-8') as f:
        return float(json.load(f)['threshold'])


def sage_dir(name):
    return os.path.join(REVIEW, 'sage', name)


def make_sage(name):
    import torch
    from final import sage as S
    torch.set_num_threads(1)

    class Scorer(S.SageScorer):
        # src\final\sage.SageScorer with the weights of data\review\sage\<name>
        def __init__(self):
            net = load_sage_net(name)
            w = {k: v.numpy().astype(np.float64) for k, v in net.state_dict().items()}
            assert 'conv1.lin_r.bias' not in w
            self.w = w
            self.mn, self.sc = S.load_scaler()
            self.seed, self.name, self.threshold = name, f'SAGEF_{name}', S.SAGE_THR
            self.max_steps = 3
            self._steps = S.OrderedDict()
    return Scorer()


def load_sage_net(name, device='cpu'):
    import torch
    from final.sage import SageNet
    net = SageNet()
    net.load_state_dict(torch.load(os.path.join(sage_dir(name), 'model.pth'), map_location=device)['model'])
    return net.to(device).eval()


def make_scorer(spec, G, v3, sgnn_steps=6):
    from rse import rse_model as RM
    from rse.views import BoosterModel, load_booster
    kind, _, arg = spec.partition(':')
    if kind == 'v2a':
        return RM.TreeScorer(AddrOnlyModel(f'V2A[{arg}]', load_booster(os.path.join(MODELS, arg)), own_threshold(arg)))
    if kind == 'v2n':
        return RM.TreeScorer(BoosterModel(f'V2N[{arg}]', load_booster(os.path.join(MODELS, arg)), own_threshold(arg)))
    if kind == 'sagef':
        return make_sage(arg)
    from final.models import make_scorer as old
    return old(spec, G, v3, sgnn_steps)


def score_rows(spec, c):
    # (score of every labelled P2 row, aligned with data\rse\base_components.npz; own threshold)
    from rse.views import load_booster
    kind, _, arg = spec.partition(':')
    if kind == 'v2a':
        b = load_booster(os.path.join(MODELS, arg), 8)
        return b.inplace_predict(c['X'][:, :N_ADDR_FEATS]).astype(np.float64), own_threshold(arg)
    if kind == 'v2n':
        b = load_booster(os.path.join(MODELS, arg), 8)
        return b.inplace_predict(c['X']).astype(np.float64), own_threshold(arg)
    if kind == 'sagef':
        return np.load(os.path.join(sage_dir(arg), 'pred.npz'))['prob'], 0.5
    from final.models import score_rows as old
    return old(spec, c)

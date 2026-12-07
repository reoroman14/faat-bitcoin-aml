# -*- coding: utf-8 -*-
# Task 9: the new models behind the task-8 interface (src\robust\models; every other spec is passed on to it unchanged).
#   sage:<seed>    GraphSAGE (data\final\sage\seed<seed>), decision score >= 0.5
#   sgnns:<seed>   SGNN trained with another seed (baseline\SGNN_seeds), decision probability >= 0.5; scored with the
#                  corrected task-7 scorer src\rse\sgnn_fast, whose weights are replaced by the seed's weights
#   v2f:<file>     V2_r2 refitted with another seed (data\final\models), own validation threshold
#   rsef:<name>    RSE main refitted with another seed (data\final\models)
import glob
import json
import os

import numpy as np

from final.common import EVAL, MODELS, SAGE, SGNN_THR

SGNN_SEEDS = r'D:\BitcoinAML_SGNN\baseline\SGNN_seeds\results\addr\SGNN_addr_att'
SUB = '128128_128128_128128_128_12864_t3549_sTrue5.0_f1r1_P2tr1-30v31-34_val_loss_seed{}'

# label -> (spec, short name used for files); seed 1 of SGNN / V2_r2 / RSE main is the task-8 model
NEW_MODELS = {'GraphSAGE': ('sage:1', 'sage'), 'GraphSAGE s2': ('sage:2', 'sage_s2'),
              'GraphSAGE s3': ('sage:3', 'sage_s3'),
              'V2_r2 s2': ('v2f:V2_r2_s2.json', 'v2r2_s2'), 'V2_r2 s3': ('v2f:V2_r2_s3.json', 'v2r2_s3'),
              'RSE main s2': ('rsef:RSE_r2_s2', 'rse_main_s2'), 'RSE main s3': ('rsef:RSE_r2_s3', 'rse_main_s3'),
              'SGNN s2': ('sgnns:2', 'sgnn_s2'), 'SGNN s3': ('sgnns:3', 'sgnn_s3')}
# the parts in which thresholds and base scores are written (SGNN seeds are ready later)
PARTS = {'sage': ['GraphSAGE', 'GraphSAGE s2', 'GraphSAGE s3'],
         'aug': ['V2_r2 s2', 'V2_r2 s3', 'RSE main s2', 'RSE main s3'], 'sgnn': ['SGNN s2', 'SGNN s3']}


def sgnn_seed_pth(seed):
    f = [p for p in glob.glob(os.path.join(SGNN_SEEDS, 'paras', SUB.format(seed), '*.pth')) if 'testrule' not in p]
    assert len(f) == 1, f
    return f[0]


def load_sgnn_seed(seed, max_steps=6):
    import torch
    from rse.sgnn_fast import FastSGNN
    s = FastSGNN(max_steps=max_steps)
    s.model.load_state_dict(torch.load(sgnn_seed_pth(seed), map_location=s.device)['model'])
    s.model.eval()
    return s


def v2f_threshold(fname):
    with open(os.path.join(MODELS, fname.replace('.json', '_info.json')), encoding='utf-8') as f:
        return float(json.load(f)['threshold'])


def make_scorer(spec, G, v3, sgnn_steps=6):
    from rse import rse_model as RM
    from rse.views import BoosterModel, load_booster
    kind, _, arg = spec.partition(':')
    if kind == 'sage':
        import torch
        from final.sage import SageScorer
        torch.set_num_threads(1)
        return SageScorer(int(arg))
    if kind == 'sgnns':
        sc = RM.SGNNScorer(load_sgnn_seed(int(arg), sgnn_steps))
        sc.name = f'SGNN_s{arg}'
        return sc
    if kind == 'v2f':
        return RM.TreeScorer(BoosterModel(f'V2[{arg}]', load_booster(os.path.join(MODELS, arg)), v2f_threshold(arg)))
    if kind == 'rsef':
        from robust.models import load_rse_dir
        from rse.sgnn_fast import FastSGNN
        return RM.RSEScorer(load_rse_dir(arg, MODELS), FastSGNN(max_steps=sgnn_steps), v3)
    from robust.models import make_scorer as old
    return old(spec, G, v3, sgnn_steps)[0]


def score_rows(spec, c):
    # (score of every labelled P2 row, aligned with data\rse\base_components.npz; own threshold)
    kind, _, arg = spec.partition(':')
    if kind == 'sage':
        return np.load(os.path.join(SAGE, f'seed{arg}', 'pred.npz'))['prob'], 0.5
    if kind == 'sgnns':
        return np.load(os.path.join(EVAL, f'sgnn_seed{arg}_base.npz'))['prob'], SGNN_THR
    if kind == 'v2f':
        from rse.views import load_booster
        return (load_booster(os.path.join(MODELS, arg), 8).inplace_predict(c['X']).astype(np.float64),
                v2f_threshold(arg))
    if kind == 'rsef':
        from robust.models import load_rse_dir
        r = load_rse_dir(arg, MODELS, 8)
        return (r.predict(r.frame(c['sgnn_prob'], c['emb'], r.v2_score(c['X']), c['v3_max'], c['v3_mean'])),
                r.threshold)
    from robust.models import score_rows as old
    return old(spec, c)

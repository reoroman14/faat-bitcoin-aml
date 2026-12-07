# -*- coding: utf-8 -*-
# Task 9: scores, thresholds and attack results of the task-8 models and the task-9 models in one place.
import glob
import os

import numpy as np
import pandas as pd

from final.common import ATTACKS, EVAL, MODEL_SPECS, ROBUST, SHORT
from final.models import NEW_MODELS

# the eight compared models (seed 1)
MAIN = list(MODEL_SPECS) + ['GraphSAGE']
LEVELS = ['own', 'fpr0.005', 'fpr0.01', 'fpr0.02']
LEVEL_LABEL = {'own': 'own threshold', 'fpr0.005': 'val FPR 0.5%', 'fpr0.01': 'val FPR 1%', 'fpr0.02': 'val FPR 2%'}
GROUPS = {'all': (35, 49), 'steps_35_42': (35, 42), 'steps_43_49': (43, 49)}
# model families with three seeds: seed -> label
SEED_LABELS = {'GraphSAGE': {1: 'GraphSAGE', 2: 'GraphSAGE s2', 3: 'GraphSAGE s3'},
               'SGNN': {1: 'SGNN', 2: 'SGNN s2', 3: 'SGNN s3'},
               'V2_r2 alone': {1: 'V2_r2 alone', 2: 'V2_r2 s2', 3: 'V2_r2 s3'},
               'RSE main': {1: 'RSE main', 2: 'RSE main s2', 3: 'RSE main s3'}}


def short(label):
    return NEW_MODELS[label][1] if label in NEW_MODELS else SHORT[label]


class Data:
    def __init__(self):
        z = np.load(os.path.join(ROBUST, 'eval', 'base_scores.npz'), allow_pickle=True)
        self.test = z['split'] == 'test'
        self.tree_index = z['tree_index']
        self.y_all = z['y'].astype('int64')
        self.y = self.y_all[self.test]
        self.step = z['step'][self.test].astype('int64')
        self.scores = {k: z[SHORT[k]] for k in MODEL_SPECS}
        ths = [pd.read_csv(os.path.join(ROBUST, 'eval', 'thresholds.csv'))]
        for p in sorted(glob.glob(os.path.join(EVAL, 'base_scores_*.npz'))):
            q = np.load(p)
            assert (q['tree_index'] == self.tree_index).all()
            for lab, (_, sh) in NEW_MODELS.items():
                if sh in q.files:
                    self.scores[lab] = q[sh]
            ths.append(pd.read_csv(p.replace('base_scores_', 'thresholds_').replace('.npz', '.csv')))
        th = pd.concat(ths)
        self.thr = {(r.model, r.level): float(r.threshold) for r in th.itertuples()}
        self.sample = pd.read_csv(os.path.join(ROBUST, 'targets', 'sample.csv'))

    def test_score(self, label):
        return self.scores[label][self.test]

    def run_dir(self, label, S, K=10):
        base = ATTACKS if label in NEW_MODELS else os.path.join(ROBUST, 'attacks')
        return os.path.join(base, f'{short(label)}_{S}_K{K}')

    def attack_scores(self, label, strategies=('S1', 'S2', 'S3'), rows=None, K=10):
        # one row per sampled row (all 500, or `rows`): clean score and the lowest max score of each strategy and of
        # the best; rows the model does not flag at its lowest threshold were not attacked (their lowest score is set
        # to the clean score; they are never counted as flagged)
        s = (self.sample if rows is None else rows)[['step', 'address', 'tree_index']].reset_index(drop=True)
        sc = pd.Series(self.scores[label], index=self.tree_index)
        s['score_clean'] = sc.loc[s.tree_index.values].values
        lo = min(self.thr[(label, lv)] for lv in LEVELS)
        for S in strategies:
            a = pd.read_csv(os.path.join(self.run_dir(label, S, K), 'attacks.csv'))
            m = s.merge(a[['step', 'address', 'score_min']], on=['step', 'address'], how='left')
            assert len(m) == len(s)
            miss = m.score_min.isna().values
            # every row flagged at the lowest threshold must have been attacked
            assert not (miss & (s.score_clean.values >= lo)).any(), (label, S)
            s[S] = np.where(miss, s.score_clean, m.score_min)
        s['best'] = s[list(strategies)].min(axis=1)
        return s


def clean_metrics(y, score, t):
    from rse.analysis import clean_metrics as cm
    return cm(y, score, t)


def recall_after(d, score_test, rows, col, t, lo=35, hi=49):
    # task-8 definition (tools\task08\analyse.recall_after): success rate per step on the sampled flagged rows times
    # the flagged illicit test rows of the step; returns (recall before, recall after, success, attacked rows, recall
    # after on the sampled rows only)
    ill = d.y == 1
    steps = np.arange(lo, hi + 1)
    f = np.array([((score_test >= t) & ill & (d.step == s)).sum() for s in steps], dtype=float)
    i = np.array([(ill & (d.step == s)).sum() for s in steps], dtype=float)
    q = rows[(rows.step >= lo) & (rows.step <= hi)]
    r = q[q.score_clean >= t]
    ev = r[col] < t
    overall = float(ev.mean()) if len(r) else 0.0
    rate = ev.groupby(r.step).mean().reindex(steps).fillna(overall).values.astype(float)
    return (f.sum() / i.sum(), (f.sum() - (rate * f).sum()) / i.sum(), float(ev.mean()) if len(r) else np.nan, len(r),
            float(((q.score_clean >= t) & (q[col] >= t)).sum()) / len(q))

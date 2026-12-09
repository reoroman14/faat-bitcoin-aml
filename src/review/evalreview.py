# -*- coding: utf-8 -*-
# Task 10: scores, thresholds and attack results of the models of tasks 8-10 (extends src\final\evalcommon.Data).
import glob
import os

import numpy as np
import pandas as pd

from final.evalcommon import LEVELS, MAIN, Data, clean_metrics, recall_after, short  # noqa: F401
from review.common import ATTACKS, EVAL, FINAL, ROBUST, TARGETS  # noqa: F401

# label in the tables -> short name of the new models
NEW = {}
LEVEL_TXT = {'own': 'own', 'fpr0.005': '0.5%', 'fpr0.01': '1%', 'fpr0.02': '2%'}


class RData(Data):
    def __init__(self):
        super().__init__()
        for p in sorted(glob.glob(os.path.join(EVAL, 'thresholds_*.csv'))):
            th = pd.read_csv(p)
            z = np.load(p.replace('thresholds_', 'base_scores_').replace('.csv', '.npz'))
            assert (z['tree_index'] == self.tree_index).all()
            for r in th.itertuples():
                self.thr[(r.model, r.level)] = float(r.threshold)
                self.scores[r.model] = z[r.short]
                NEW[r.model] = r.short
        self.cl = {}

    def clean(self, label, lv):
        k = (label, lv)
        if k not in self.cl:
            self.cl[k] = clean_metrics(self.y, self.test_score(label), self.thr[k])
        return self.cl[k]

    def dir_of(self, label, S):
        # the main K=10, D1, task-8 sample run of a model
        if label in NEW:
            return os.path.join(ATTACKS, f'{NEW[label]}_{S}_K10')
        return self.run_dir(label, S)

    def rows_for(self, label, dirs, sample=None):
        # one row per sampled row: clean score, and per column name of dirs {column: run folder} the lowest max score; plus
        # 'best' = the lowest of them; also the fee / queries of every run
        s = (self.sample if sample is None else sample)[['step', 'address', 'tree_index']].reset_index(drop=True)
        s['score_clean'] = pd.Series(self.scores[label], index=self.tree_index).loc[s.tree_index.values].values
        lo = min(self.thr[(label, lv)] for lv in LEVELS)
        for c, p in dirs.items():
            a = pd.read_csv(os.path.join(p, 'attacks.csv'))
            m = s.merge(a[['step', 'address', 'score_min', 'extra_fee_sat', 'queries']], on=['step', 'address'], how='left')
            assert len(m) == len(s)
            miss = m.score_min.isna().values
            assert not (miss & (s.score_clean.values >= lo)).any(), (label, c, p)
            s[c] = np.where(miss, s.score_clean, m.score_min)
            s[f'fee_{c}'] = m.extra_fee_sat
            s[f'q_{c}'] = m.queries
        s['best'] = s[list(dirs)].min(axis=1)
        return s

    def line(self, label, rows, col, lv):
        # recall after, success and cost of one column at one level
        t = self.thr[(label, lv)]
        rb, ra, succ, n, ras = recall_after(self, self.test_score(label), rows, col, t)
        o = {'recall_before': rb, 'recall_after': ra, 'success': succ, 'attacked_rows': n, 'recall_after_sample': ras}
        if f'fee_{col}' in rows:
            q = rows[rows.score_clean >= t]
            ok = q[q[col] < t]
            o['mean_fee_BTC'] = ok[f'fee_{col}'].mean() / 1e8
            o['mean_queries'] = q[f'q_{col}'].mean()
        return o

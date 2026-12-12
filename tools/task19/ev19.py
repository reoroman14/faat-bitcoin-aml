# -*- coding: utf-8 -*-
# Task 19: shared evaluation helpers (scores of the labelled rows, attack targets, recall after the strongest of S1 and S2 with the
# cluster bootstrap of tasks 9 and 13: tools\task09\bootstrap_cluster.clusters and ClusterSampler, imported unchanged).
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task19')
sys.path.insert(1, r'D:\BitcoinAML_SGNN\tools\task09')
from t19 import ATTACKS19, LV, LVTXT, REG, TARGETS19, V19, load_model, refuse_if_exists, thresholds  # noqa: E402,F401

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

NB, SEED = 10000, 1
SCORES = os.path.join(V19, 'scores')
_BASE = {}


def base():
    if not _BASE:
        from rse.rows import base as b
        _BASE.update(b())
    return _BASE


def model_scores(key):
    # clean score of every labelled row (rse.rows.base order); saved once in data\v19\scores\<key>.npy
    f = os.path.join(SCORES, f'{key}.npy')
    if os.path.exists(f):
        return np.load(f)
    os.makedirs(SCORES, exist_ok=True)
    s = load_model(key, 16).score(base()['X']).astype(np.float64)
    np.save(f, s)
    return s


def make_targets(tag, key, mask):
    # every illicit row in `mask` that the model flags at the lowest of its three validation-FPR thresholds (task 13, part 1)
    out = os.path.join(TARGETS19, f'{tag}_{key}.csv')
    refuse_if_exists(out)
    os.makedirs(TARGETS19, exist_ok=True)
    c, s, th = base(), model_scores(key), thresholds(key)
    lo = min(th[lv] for lv in LV)
    m = mask & (c['y'] == 1) & (s >= lo)
    df = pd.DataFrame({'step': c['step'][m].astype('int64'), 'address': c['address'][m], 'tree_index': c['tree_index'][m],
                       'score_clean': s[m]})
    df.to_csv(out, index=False)
    df.iloc[np.sort(np.random.RandomState(1).choice(len(df), 10, replace=False))].to_csv(
        os.path.join(TARGETS19, f'pilot_{tag}_{key}.csv'), index=False)
    print(f'{tag} {REG[key][0]} ({key}): lowest validation-FPR threshold {lo:.6f}; {len(df)} of {int((mask & (c["y"] == 1)).sum())} illicit rows')
    return df


def load_run(run, tg):
    a = pd.read_csv(os.path.join(ATTACKS19, run, 'attacks.csv')).set_index('tree_index')
    assert a.index.is_unique and set(a.index) == set(tg.tree_index) and (a.K == 10).all(), run
    return a.loc[tg.tree_index.values]


def strongest(s1, s2):
    # per row: the run with the lower max score (tie: lower fee) - task 13
    use1 = (s1.score_min.values < s2.score_min.values) | ((s1.score_min.values == s2.score_min.values) &
                                                          (s1.extra_fee_sat.values < s2.extra_fee_sat.values))
    return pd.DataFrame({'score_clean': s2.score_initial.values, 'step': s2.step.values,
                         'score_min': np.where(use1, s1.score_min, s2.score_min),
                         'extra_fee_sat': np.where(use1, s1.extra_fee_sat, s2.extra_fee_sat),
                         'queries': s1.queries.values + s2.queries.values,
                         'n_new_tx': np.where(use1, s1.n_new_tx, s2.n_new_tx), 'from': np.where(use1, 'S1', 'S2')}, index=s2.index)


class Recall:
    # recall after attack on all illicit test rows of a split, with the cluster bootstrap (same resamples for every series)
    def __init__(self, step, addr, tree, y, cl=None):
        from bootstrap_cluster import ClusterSampler, clusters
        self.step, self.tree, self.y = step, tree, y
        self.ill = y == 1
        self.cl = clusters(step, addr) if cl is None else cl
        self.sam = ClusterSampler(step, self.cl)
        self.H, self.rows = {}, []
        self.n_ill = int(self.ill.sum())
        self.groups_ill = int(len(np.unique(self.cl[self.ill])))
        self.groups_all = int(len(np.unique(self.cl)))

    def add(self, key, R, score, thr, meta):
        # R: dict attack name -> frame indexed by tree_index (score_clean, score_min, extra_fee_sat, ...); score: clean test scores
        for lv in LV:
            t = thr[lv]
            flagged = self.ill & (score >= t)
            rb = flagged.sum() / self.n_ill
            for S, r in R.items():
                f = r.score_clean.values >= t
                assert f.sum() == flagged.sum(), (key, S, lv)
                ev = f & (r.score_min.values < t)
                fee = r.extra_fee_sat.values[ev] / 1e8
                self.rows.append({**meta, 'level': LVTXT[lv], 'threshold': t, 'attack': S, 'illicit_test_rows': self.n_ill,
                                  'attacked_rows': int(f.sum()), 'evaded_rows': int(ev.sum()), 'recall_before': rb,
                                  'recall_after': (f.sum() - ev.sum()) / self.n_ill, 'success': ev.sum() / max(f.sum(), 1),
                                  'mean_fee_BTC': fee.mean() if len(fee) else np.nan, 'mean_queries': r.queries.values[f].mean()})
            r = R['strongest']
            ok = r.index[(r.score_clean >= t) & (r.score_min >= t)]
            h = np.zeros(len(self.y))
            h[np.isin(self.tree, ok)] = 1.0
            h[~self.ill] = 0.0
            self.H[(key, lv)] = h

    def boot(self, pairs=()):
        keys = list(self.H)
        H = np.array([self.H[k][self.ill] for k in keys])
        rng = np.random.RandomState(SEED)
        D = np.empty((NB, len(keys)))
        for i in range(NB):
            w = self.sam.counts(rng)[self.ill]
            D[i] = (H @ w) / w.sum()
        iv = {}
        for j, k in enumerate(keys):
            iv[k] = (H[j].sum() / self.n_ill,) + tuple(np.percentile(D[:, j], [2.5, 97.5]))
        dif = {}
        for a, b in pairs:
            for lv in LV:
                if (a, lv) in self.H and (b, lv) in self.H:
                    i, j = keys.index((a, lv)), keys.index((b, lv))
                    x = D[:, i] - D[:, j]
                    dif[(a, b, lv)] = ((H[i].sum() - H[j].sum()) / self.n_ill,) + tuple(np.percentile(x, [2.5, 97.5])) + (
                        float((x <= 0).mean()),)
        return iv, dif

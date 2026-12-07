# -*- coding: utf-8 -*-
# Task 7: the address view V2, the transaction view V3, and the level-1 meta-learner of the Robust Social Ensemble.
#
# V2 (address view): cost-sensitive XGBoost on the 237 causal address features, exactly the task-5 model
#   (tools\task05\train_models.make_model 'CS-XGB': 400 trees, depth 4, learning rate 0.1, subsample 0.8,
#   colsample_bytree 0.8, hist, seed 1, scale_pos_weight = licit/illicit ratio of the clean P2 fit rows = 4.6935).
#   Its own decision threshold (used only when V2 is attacked on its own) is the validation-F1-optimal one
#   (tools\task05\train_models.best_threshold) on the clean P2 validation rows.
# V3 (transaction view): XGBoost on the 182 Elliptic transaction features (the csv-round-tripped matrix the attack
#   code uses, data\attacks\cache), trained on the labelled transactions of steps 1-30 (illicit 1 vs licit 2;
#   unknown excluded). An address row gets the maximum and the mean of the V3 scores of its distinct transactions in
#   that step; a new or changed transaction is scored on its D1 donor's features (src\attack2\rebuild2.tx_vector).
# Meta-learner (level 1): standardised logistic regression on [SGNN probability, 16 PCA components of the SGNN
#   embedding, V2 score, V3 max, V3 mean]; threshold = the validation-F1-optimal threshold of 5-fold out-of-fold
#   meta-predictions inside steps 31-34 (folds grouped by the original address so an attacked row never sits in a
#   different fold from its clean row); then refitted on all validation rows. Variant: a small XGBoost meta-learner.
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from rse.common import SEED

V2_PARAMS = dict(n_estimators=400, subsample=0.8, colsample_bytree=0.8, tree_method='hist', n_jobs=16,
                 random_state=SEED, eval_metric='logloss', max_depth=4, learning_rate=0.1)
V2_SPW = 4.693528235882059
FEATS_ALL = ['sgnn_prob'] + [f'pc{k}' for k in range(16)] + ['v2', 'v3_max', 'v3_mean']
VIEW_FEATS = {'V1': ['sgnn_prob'] + [f'pc{k}' for k in range(16)], 'V2': ['v2'], 'V3': ['v3_max', 'v3_mean']}


def best_threshold(y, prob):
    # identical to tools\task05\train_models.best_threshold (validation-F1-optimal threshold)
    precision, recall, thresholds = precision_recall_curve(y, prob)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    k = int(np.argmax(f1[:-1]))
    return float(thresholds[k]), float(f1[k])


class BoosterModel:
    # attack interface (src\attack\models.Model): score(X) -> illicit probability, threshold, name
    def __init__(self, name, booster, threshold):
        self.name, self.booster, self.threshold = name, booster, float(threshold)

    def score(self, X):
        return self.booster.inplace_predict(np.asarray(X, dtype=np.float64)).astype(np.float64)

    def flags(self, X):
        return self.score(X) >= self.threshold


def train_v2(X, y, n_jobs=16):
    m = xgb.XGBClassifier(**{**V2_PARAMS, 'n_jobs': n_jobs}, scale_pos_weight=V2_SPW)
    m.fit(X, y)
    return m


def load_booster(path, nthread=1):
    clf = xgb.XGBClassifier()
    clf.load_model(path)
    b = clf.get_booster()
    b.set_param({'nthread': nthread})
    return b


class V3Scorer:
    # V3 scores of transaction vectors, cached by the source txId tuple (own tx or donor ids)
    def __init__(self, booster, tx_scores, tx_pos):
        self.b = booster
        self.tx_scores = tx_scores          # V3 score of every Elliptic transaction (array aligned with tx_pos)
        self.tx_pos = tx_pos                # pandas Series txId -> row
        self.cache = {}

    def score_ids(self, ids, vec):
        # ids: tuple of source txIds whose (mean) vector is vec; one id = an original transaction's own vector
        if len(ids) == 1:
            return float(self.tx_scores[self.tx_pos[int(ids[0])]])
        s = self.cache.get(ids)
        if s is None:
            s = float(self.b.inplace_predict(np.asarray(vec, dtype=np.float64)[None, :])[0])
            self.cache[ids] = s
        return s


def v3_rows_for_state(G, v3, state, addrs):
    # (max, mean) of the V3 scores of each address's distinct step-t transactions in the state (the same
    # transaction set the 182-mean of src\attack2\rebuild2 uses)
    from attack2.rebuild2 import tx_vector
    t = state.t
    step_txs = [tx for tx in state.txs.values() if tx.step == t]
    out = np.empty((len(addrs), 2), dtype=np.float64)
    for k, a in enumerate(addrs):
        sc = []
        for tx in step_txs:
            if a in tx.ins or a in tx.outs:
                vec, ids, _, _ = tx_vector(G, state, tx)
                sc.append(v3.score_ids(tuple(int(i) for i in ids), vec))
        out[k] = (max(sc), float(np.mean(sc))) if sc else (np.nan, np.nan)
    return out


# ------------------------------------------------------------------------------------------- meta-learner
def make_lr():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, random_state=SEED))


def make_xgb_meta():
    return xgb.XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                             tree_method='hist', n_jobs=8, random_state=SEED, eval_metric='logloss')


def fit_meta(F, y, groups, kind='lr'):
    # 5-fold out-of-fold predictions inside the validation rows (grouped by original address, stratified, seed 1)
    # -> F1-optimal threshold; then the meta-learner is refitted on all rows. Returns (model, threshold, oof, f1)
    make = make_lr if kind == 'lr' else make_xgb_meta
    oof = np.zeros(len(y), dtype=np.float64)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for tr, te in cv.split(F, y, groups):
        m = make()
        m.fit(F[tr], y[tr])
        oof[te] = m.predict_proba(F[te])[:, 1]
    thr, f1 = best_threshold(y, oof)
    m = make()
    m.fit(F, y)
    return m, thr, oof, f1


def meta_frame(prob, emb, pca, v2, v3max, v3mean):
    # the 20 meta features as a DataFrame with columns FEATS_ALL
    pcs = pca.transform(np.asarray(emb, dtype=np.float64))
    d = {'sgnn_prob': np.asarray(prob, dtype=np.float64)}
    for k in range(pcs.shape[1]):
        d[f'pc{k}'] = pcs[:, k]
    d['v2'] = np.asarray(v2, dtype=np.float64)
    d['v3_max'] = np.asarray(v3max, dtype=np.float64)
    d['v3_mean'] = np.asarray(v3mean, dtype=np.float64)
    return pd.DataFrame(d)[FEATS_ALL]


def feats_without(views_dropped):
    drop = set()
    for v in views_dropped:
        drop |= set(VIEW_FEATS[v])
    return [f for f in FEATS_ALL if f not in drop]

# -*- coding: utf-8 -*-
# Task 7: the Robust Social Ensemble at scoring time, and the scorers the greedy attack queries.
#
# An RSE variant is saved as data\rse\models\<name>\ : spec.json (meta features used, meta-learner kind, decision
# threshold, V2 model file), meta.joblib (the fitted meta-learner) and the shared PCA (data\rse\models\pca.joblib,
# 16 components fitted on the SGNN embeddings of the clean P2 fit rows).
#
# Scorers (used by src\rse\search_rse): score(G, s0, states) returns, for every candidate state, the MARGIN of every
# attacker address (the attacked address and every new attacker address): margin = score - threshold, so a row is
# flagged iff margin >= 0 and an attack succeeds iff every margin < 0. For one model the greedy search then makes
# exactly the task-5 choices (a constant shift keeps the order). Each scorer also returns the per-target components
# (SGNN probability and embedding, the 237-feature row, V3 max/mean, model score) of every state.
#   RSEScorer  the RSE score (SGNN view through src\rse\sgnn_fast on the candidate's modified step graph, V2 on the
#              recomputed 237-feature rows, V3 on the address's transactions, meta-learner on top)
#   TreeScorer one booster on the 237-feature rows (V2 attacked on its own)
#   ORScorer   the OR rule: margin = max(SGNN prob - 0.5, RF score - 0.5, CS-XGB score - 0.8211...), i.e. flagged iff
#              any of SGNN, RF, cost-sensitive XGBoost flags the row with its own threshold
import json
import os

import joblib
import numpy as np
import pandas as pd

from rse.common import RSE_DATA, SGNN_THR
from rse.views import FEATS_ALL, VIEW_FEATS, BoosterModel, load_booster, v3_rows_for_state

MODELS = os.path.join(RSE_DATA, 'models')


class RSE:
    def __init__(self, name, feats, kind, threshold, meta, pca, v2_booster):
        self.name, self.feats, self.kind, self.threshold = name, list(feats), kind, float(threshold)
        self.meta, self.pca, self.v2 = meta, pca, v2_booster
        self.uses = {v for v, fs in VIEW_FEATS.items() if set(fs) & set(self.feats)}

    def frame(self, prob, emb, v2, v3max, v3mean):
        # meta features (all 20 columns; unused views may be None -> NaN)
        n = len(v2) if v2 is not None else len(prob) if prob is not None else len(v3max)
        d = {}
        if prob is not None:
            pcs = self.pca.transform(np.asarray(emb, dtype=np.float64))
            d['sgnn_prob'] = np.asarray(prob, dtype=np.float64)
            for k in range(pcs.shape[1]):
                d[f'pc{k}'] = pcs[:, k]
        d['v2'] = np.asarray(v2, dtype=np.float64) if v2 is not None else np.full(n, np.nan)
        d['v3_max'] = np.asarray(v3max, dtype=np.float64) if v3max is not None else np.full(n, np.nan)
        d['v3_mean'] = np.asarray(v3mean, dtype=np.float64) if v3mean is not None else np.full(n, np.nan)
        return pd.DataFrame(d).reindex(columns=FEATS_ALL)

    def predict(self, F):
        # F: DataFrame with (at least) the columns self.feats
        return self.meta.predict_proba(F[self.feats].values)[:, 1].astype(np.float64)

    def v2_score(self, X):
        return self.v2.inplace_predict(np.asarray(X, dtype=np.float64)).astype(np.float64)


def save_rse(name, feats, kind, threshold, meta, v2_file, extra=None):
    d = os.path.join(MODELS, name)
    os.makedirs(d)
    joblib.dump(meta, os.path.join(d, 'meta.joblib'))
    spec = {'name': name, 'feats': list(feats), 'kind': kind, 'threshold': float(threshold), 'v2_file': v2_file}
    spec.update(extra or {})
    with open(os.path.join(d, 'spec.json'), 'w', encoding='utf-8') as f:
        json.dump(spec, f, indent=1, default=float)


def load_rse(name, nthread=1):
    d = os.path.join(MODELS, name)
    with open(os.path.join(d, 'spec.json'), encoding='utf-8') as f:
        spec = json.load(f)
    meta = joblib.load(os.path.join(d, 'meta.joblib'))
    pca = joblib.load(os.path.join(MODELS, 'pca.joblib'))
    v2 = load_booster(os.path.join(MODELS, spec['v2_file']), nthread)
    return RSE(name, spec['feats'], spec['kind'], spec['threshold'], meta, pca, v2)


# --------------------------------------------------------------------------------------------- scorers
def _sgnn_for_states(G, sgnn, s0, states, X_by_state):
    from attack2.sgnn_search import _delta_for_state
    base = sgnn.step(s0.t)
    out = []
    for st, rows in zip(states, X_by_state):
        delta = _delta_for_state(G, base, s0, st, rows)
        out.append(sgnn.score_deltas(s0.t, [delta])[0])
    return out


def _split_rows(X, states):
    out, k = [], 0
    for st in states:
        n = len(st.attackers)
        out.append(X[k:k + n])
        k += n
    return out


class RSEScorer:
    def __init__(self, rse, sgnn, v3):
        self.rse, self.sgnn, self.v3 = rse, sgnn, v3
        self.name = rse.name
        self.threshold = rse.threshold

    def score(self, G, s0, states):
        from attack2.rebuild2 import rebuild_rows
        X = rebuild_rows(G, [(st, st.attackers) for st in states])
        Xs = _split_rows(X, states)
        v2 = self.rse.v2_score(X) if 'V2' in self.rse.uses else None
        sg = _sgnn_for_states(G, self.sgnn, s0, states, Xs) if 'V1' in self.rse.uses else None
        out = []
        k = 0
        for j, st in enumerate(states):
            n = len(st.attackers)
            v3 = v3_rows_for_state(G, self.v3, st, st.attackers)
            if sg is not None:
                prob = np.array([sg[j][a][0] for a in st.attackers])
                emb = np.vstack([sg[j][a][1] for a in st.attackers])
            else:
                prob = emb = None
            F = self.rse.frame(prob, emb, v2[k:k + n] if v2 is not None else None, v3[:, 0], v3[:, 1])
            s = self.rse.predict(F)
            det = {'rows': Xs[j], 'sgnn_prob': prob, 'emb': emb, 'v2': None if v2 is None else v2[k:k + n],
                   'v3': v3, 'score': s}
            out.append((dict(zip(st.attackers, (s - self.threshold).tolist())), det))
            k += n
        return out


class TreeScorer:
    def __init__(self, model):
        self.model = model
        self.name = model.name
        self.threshold = model.threshold

    def score(self, G, s0, states):
        from attack2.rebuild2 import rebuild_rows
        X = rebuild_rows(G, [(st, st.attackers) for st in states])
        s = self.model.score(X)
        out, k = [], 0
        for st in states:
            n = len(st.attackers)
            out.append((dict(zip(st.attackers, (s[k:k + n] - self.threshold).tolist())),
                        {'rows': X[k:k + n], 'score': s[k:k + n]}))
            k += n
        return out


class SGNNScorer:
    # SGNN alone (decision prob >= 0.5) on the correctly rebuilt step graph (src\rse\sgnn_fast); used to re-run the
    # task-6 direct attack on SGNN with the corrected edge handling, for comparison with RSE
    def __init__(self, sgnn):
        self.sgnn = sgnn
        self.name, self.threshold = 'SGNN', SGNN_THR

    def score(self, G, s0, states):
        from attack2.rebuild2 import rebuild_rows
        X = rebuild_rows(G, [(st, st.attackers) for st in states])
        Xs = _split_rows(X, states)
        sg = _sgnn_for_states(G, self.sgnn, s0, states, Xs)
        out = []
        for j, st in enumerate(states):
            p = np.array([sg[j][a][0] for a in st.attackers])
            out.append((dict(zip(st.attackers, (p - SGNN_THR).tolist())),
                        {'rows': Xs[j], 'sgnn_prob': p, 'emb': np.vstack([sg[j][a][1] for a in st.attackers]),
                         'score': p}))
        return out


class ORScorer:
    def __init__(self, sgnn, rf, cs):
        self.sgnn, self.rf, self.cs = sgnn, rf, cs
        self.name, self.threshold = 'OR', 0.0

    def score(self, G, s0, states):
        from attack2.rebuild2 import rebuild_rows
        X = rebuild_rows(G, [(st, st.attackers) for st in states])
        Xs = _split_rows(X, states)
        rf, cs = self.rf.score(X), self.cs.score(X)
        sg = _sgnn_for_states(G, self.sgnn, s0, states, Xs)
        out, k = [], 0
        for j, st in enumerate(states):
            n = len(st.attackers)
            p = np.array([sg[j][a][0] for a in st.attackers])
            m = np.maximum(np.maximum(p - SGNN_THR, rf[k:k + n] - self.rf.threshold), cs[k:k + n] - self.cs.threshold)
            out.append((dict(zip(st.attackers, m.tolist())),
                        {'rows': Xs[j], 'sgnn_prob': p, 'emb': np.vstack([sg[j][a][1] for a in st.attackers]),
                         'rf': rf[k:k + n], 'cs': cs[k:k + n], 'score': m}))
            k += n
        return out

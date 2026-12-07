# -*- coding: utf-8 -*-
# The three attacked models (saved by tools\task05\train_models.py in data\attacks\models\) behind one interface:
#   m.score(X) -> illicit probability per row (float64), m.threshold, m.flags(X) = score >= threshold.
# An attack succeeds when every scored row is strictly below the threshold.
import json
import os

import joblib
import numpy as np
import xgboost as xgb

MODEL_DIR = r'D:\BitcoinAML_SGNN\data\attacks\models'


class Model:
    def __init__(self, name, threshold, rf=None, booster=None):
        self.name, self.threshold, self.rf, self.booster = name, float(threshold), rf, booster

    def score(self, X):
        X = np.asarray(X, dtype=np.float64)
        if self.rf is not None:
            return self.rf.predict_proba(X)[:, 1]
        # binary:logistic -> inplace_predict returns the probability of class 1 (as predict_proba[:, 1])
        return self.booster.inplace_predict(X).astype(np.float64)

    def flags(self, X):
        return self.score(X) >= self.threshold


def load_models(names=('RF', 'XGB', 'CS-XGB'), n_jobs=1):
    with open(os.path.join(MODEL_DIR, 'models.json'), encoding='utf-8') as f:
        meta = json.load(f)['models']
    out = {}
    for n in names:
        m = meta[n]
        if n == 'RF':
            rf = joblib.load(os.path.join(MODEL_DIR, m['file']))
            rf.set_params(n_jobs=n_jobs)
            out[n] = Model(n, m['threshold'], rf=rf)
        else:
            clf = xgb.XGBClassifier()
            clf.load_model(os.path.join(MODEL_DIR, m['file']))
            b = clf.get_booster()
            b.set_param({'nthread': max(1, n_jobs)})
            out[n] = Model(n, m['threshold'], booster=b)
    return out

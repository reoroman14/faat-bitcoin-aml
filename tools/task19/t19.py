# -*- coding: utf-8 -*-
# Task 19 shared paths, model registry and settings. Constants and helpers of tasks 13 to 15 are imported, read only. CPU only.
import json
import os
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True
sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task15')
import t15  # noqa: E402,F401
from t15 import BUDGETS, LV, LVTXT, MIN_GB, MemWatch, ROOT, RSE, STORE, free_ram, refuse_if_exists  # noqa: E402,F401

sys.path.insert(0, os.path.join(ROOT, 'tools', 'task19'))
V19 = os.path.join(ROOT, 'data', 'v19')
MODELS19 = os.path.join(V19, 'models')
ATTACKS19 = os.path.join(V19, 'attacks')
WORK19 = os.path.join(V19, 'work')
TARGETS19 = os.path.join(V19, 'targets')
K, B_SAT = 10, BUDGETS[10]
MAX_WORKERS = 6
GUARD_GB = 9.5          # no new row below this much free RAM
P3 = {'fit': (1, 20), 'val': (21, 24), 'test': (25, 34)}
P2 = {'fit': (1, 30), 'val': (31, 34), 'test': (35, 49)}
ATTACK_MODELS = os.path.join(ROOT, 'data', 'attacks', 'models')

# key -> (paper name, kind, file, threshold source)
REG = {
    'v2r2': ('V2-FAAT', 'xgb', os.path.join(RSE, 'models', 'V2_r2.json'), 'v2:V2_r2.json'),
    'csxgb': ('CS-XGBoost', 'xgb', os.path.join(RSE, 'models', 'V2_r0.json'), 'v2:V2_r0.json'),
    'xgb': ('XGBoost', 'xgb', os.path.join(ATTACK_MODELS, 'XGB.json'), 'tree:XGB'),
    'rf': ('RF', 'rf', os.path.join(ATTACK_MODELS, 'RF.joblib'), 'tree:RF'),
    'xgb_p3': ('XGBoost', 'xgb', os.path.join(MODELS19, 'XGB_P3.json'), 'info'),
    'rf_p3': ('RF', 'rf', os.path.join(MODELS19, 'RF_P3.joblib'), 'info'),
    'csxgb_p3': ('CS-XGBoost', 'xgb', os.path.join(MODELS19, 'CSXGB_P3.json'), 'info'),
    'v2r1_p3': ('V2 round 1', 'xgb', os.path.join(MODELS19, 'V2_r1_P3.json'), 'info'),
    'v2r2_p3': ('V2-FAAT', 'xgb', os.path.join(MODELS19, 'V2_r2_P3.json'), 'info'),
}


def info_file(key):
    f = REG[key][2]
    return os.path.splitext(f)[0] + '_info.json'


def thresholds(key):
    # level -> threshold: own (the model's own decision rule) and the three validation-FPR levels
    src = REG[key][3]
    if src == 'info':
        with open(info_file(key), encoding='utf-8') as h:
            return {k: float(v) for k, v in json.load(h)['thresholds'].items()}
    from review.common import all_thresholds
    th = all_thresholds()
    q = th[th.spec == src]
    assert len(q) == 4, key
    return {r.level: float(r.threshold) for r in q.itertuples()}


class RFModel:
    # attack interface (score, threshold, name) of a random forest
    def __init__(self, name, rf, threshold):
        self.name, self.rf, self.threshold = name, rf, float(threshold)

    def score(self, X):
        import numpy as np
        return self.rf.predict_proba(np.asarray(X, dtype=np.float64))[:, 1]


def load_model(key, nthread=1, threshold=None):
    # object with score(X) -> illicit probability (float64), .threshold (own unless given) and .name
    name, kind, f, _ = REG[key]
    thr = thresholds(key)['own'] if threshold is None else threshold
    if kind == 'rf':
        import joblib
        rf = joblib.load(f)
        rf.set_params(n_jobs=nthread)
        return RFModel(f'{name}[{os.path.basename(f)}]', rf, thr)
    from rse.views import BoosterModel, load_booster
    return BoosterModel(f'{name}[{os.path.basename(f)}]', load_booster(f, nthread), thr)

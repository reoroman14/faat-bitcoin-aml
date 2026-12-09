# -*- coding: utf-8 -*-
# Task 15 shared paths and settings (constants and helpers of tasks 13 and 14 are imported, read only). CPU only.
import json
import os
import sys

sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task14')
import t14  # noqa: E402,F401
from t14 import B_SAT, K, LV, LVTXT, MIN_GB, MemWatch, RSE, ROBUST, ROOT, V14, V15, feature_names, free_ram, refuse_if_exists  # noqa: E402,F401
from review.common import BUDGETS  # noqa: E402,F401

sys.path.insert(0, os.path.join(ROOT, 'tools', 'task15'))
V16 = os.path.join(ROOT, 'data', 'v16')
MODELS16 = os.path.join(V16, 'models')
ATTACKS16 = os.path.join(V16, 'attacks')
WORK16 = os.path.join(V16, 'work')
TARGETS16 = os.path.join(V16, 'targets')
STORE = os.path.join(WORK16, 'store')
SUB_X4 = os.path.join(V16, 'subset_x4.csv')
SUB_R2 = os.path.join(V15, 'subset.csv')
# short name -> (label, model file)
MODELS = {'v2r2': ('V2_r2 alone', os.path.join(RSE, 'models', 'V2_r2.json')), 'csxgb': ('CS-XGB', os.path.join(RSE, 'models', 'V2_r0.json')),
          'v2x3': ('V2_x3', os.path.join(MODELS16, 'V2_x3.json')), 'v2x4': ('V2_x4', os.path.join(MODELS16, 'V2_x4.json'))}
N_ILL = 5023


def thresholds(short):
    # level -> threshold: own (validation F1) and the three validation-FPR levels
    lab, f = MODELS[short]
    if short in ('v2r2', 'csxgb'):
        return t14.thresholds(lab)
    with open(f.replace('.json', '_info.json'), encoding='utf-8') as h:
        return json.load(h)['thresholds']


def booster(short, nthread=1):
    from rse.views import load_booster
    return load_booster(MODELS[short][1], nthread)

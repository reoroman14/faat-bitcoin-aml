# -*- coding: utf-8 -*-
# Task 20 shared paths, model registry and settings. The task-19 registry (tools\task19\t19.py) is imported read only and extended in
# memory with the task-20 models (data\v20\models\*.json; thresholds from the model's _info.json). CPU only.
import json
import os
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True
sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task19')
import t19  # noqa: E402
from t19 import (B_SAT, GUARD_GB, K, LV, LVTXT, MAX_WORKERS, MemWatch, P2, P3, REG, ROOT, free_ram, load_model,  # noqa: E402,F401
                 refuse_if_exists, thresholds)

sys.path.insert(0, os.path.join(ROOT, 'tools', 'task20'))
V20 = os.path.join(ROOT, 'data', 'v20')
MODELS20 = os.path.join(V20, 'models')
ATTACKS20 = os.path.join(V20, 'attacks')
WORK20 = os.path.join(V20, 'work')
TARGETS20 = os.path.join(V20, 'targets')
AUG20 = os.path.join(V20, 'augment')
V19 = t19.V19
SEEDS = (1, 2, 3)

NAMES = {'solo': 'V2-FAAT-solo', 'bal': 'V2-FAAT-bal'}


def model_file(variant, r, seed, split='P2'):
    # variant solo | bal; round r (1 or 2); P3 only for bal, seed 1
    sfx = '_P3' if split == 'P3' else ''
    return os.path.join(MODELS20, f'V2_{variant}_r{r}_s{seed}{sfx}.json')


def key_of(variant, r, seed, split='P2'):
    return f'{variant}_r{r}_s{seed}' + ('_p3' if split == 'P3' else '')


def register():
    # every task-20 model in the task-19 registry (in memory); thresholds from its _info.json ('info')
    for split, seeds in (('P2', SEEDS), ('P3', (1,))):
        for v in ('solo', 'bal'):
            for r in (1, 2):
                for s in seeds:
                    name = NAMES[v] if r == 2 else f'{NAMES[v]} round 1'
                    REG[key_of(v, r, s, split)] = (name, 'xgb', model_file(v, r, s, split), 'info')


register()


def info(key):
    with open(t19.info_file(key), encoding='utf-8') as h:
        return json.load(h)

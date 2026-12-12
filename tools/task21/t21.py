# -*- coding: utf-8 -*-
# Task 21 shared paths, model registry and settings. The task-20 module (tools\task20\t20.py, which extends the task-19 registry) is
# imported read only; the task-21 models (FAAT with a licit ratio r = 0.10, 0.25, 0.50) are added to the same registry in memory.
# The score cache of tools\task19\ev19 is set to data\v21\scores, so nothing is written to data\v19 or data\v20. CPU only.
import json
import os
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True
sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task20')
import t20  # noqa: E402
from t20 import (AUG20, ATTACKS20, B_SAT, GUARD_GB, K, LV, LVTXT, MAX_WORKERS, MODELS20, MemWatch, P2, P3, REG, ROOT, SEEDS,  # noqa: E402,F401
                 TARGETS20, V19, V20, free_ram, key_of, load_model, refuse_if_exists, thresholds)

sys.path.insert(0, os.path.join(ROOT, 'tools', 'task21'))
V21 = os.path.join(ROOT, 'data', 'v21')
MODELS21 = os.path.join(V21, 'models')
ATTACKS21 = os.path.join(V21, 'attacks')
WORK21 = os.path.join(V21, 'work')
TARGETS21 = os.path.join(V21, 'targets')
AUG21 = os.path.join(V21, 'augment')

# variant -> (licit ratio as a fraction num / den, name in code, name in tables)
RATIOS = {'r010': ((1, 10), 'V2-FAAT-r0.10', 'FAAT, licit ratio 0.10'),
          'r025': ((1, 4), 'V2-FAAT-r0.25', 'FAAT, licit ratio 0.25'),
          'r050': ((1, 2), 'V2-FAAT-r0.50', 'FAAT, licit ratio 0.50')}
RATIO_VALUE = {'solo': 0.0, 'r010': 0.10, 'r025': 0.25, 'r050': 0.50, 'bal': 1.0}
VARIANT_OF = {v: k for k, v in RATIO_VALUE.items()}
TABLE_NAME = {'solo': 'V2-FAAT-solo (licit ratio 0)', 'r010': 'FAAT, licit ratio 0.10', 'r025': 'FAAT, licit ratio 0.25',
              'r050': 'FAAT, licit ratio 0.50', 'bal': 'V2-FAAT-bal (licit ratio 1)'}


def n_licit(variant, n_illicit):
    # number of licit rows of a round: floor(r x illicit rows added in that round), in exact integer arithmetic
    num, den = RATIOS[variant][0]
    return (n_illicit * num) // den


def model_file(variant, r, seed, split='P2'):
    if variant in ('solo', 'bal'):
        return t20.model_file(variant, r, seed, split)
    sfx = '_P3' if split == 'P3' else ''
    return os.path.join(MODELS21, f'V2_{variant}_r{r}_s{seed}{sfx}.json')


def register():
    # every task-21 model in the registry (in memory); thresholds from its _info.json ('info')
    for v, (_, code, _) in RATIOS.items():
        for split, seeds in (('P2', SEEDS), ('P3', (1,))):
            for r in (1, 2):
                for s in seeds:
                    REG[key_of(v, r, s, split)] = (code if r == 2 else f'{code} round 1', 'xgb', model_file(v, r, s, split), 'info')


register()


def info(key):
    import t19
    with open(t19.info_file(key), encoding='utf-8') as h:
        return json.load(h)

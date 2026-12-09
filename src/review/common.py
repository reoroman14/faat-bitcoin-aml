# -*- coding: utf-8 -*-
# Task 10 shared paths, constants and helpers (constants of tasks 7-9 are imported, read only).
import os
import sys

os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
os.environ.setdefault('SGNN_PROTOCOL', 'P2')
sys.dont_write_bytecode = True

ROOT = r'D:\BitcoinAML_SGNN'
SRC = os.path.join(ROOT, 'src')
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from rse.common import BUDGETS, FEE_TABLE, RSE_DATA, SGNN_THR, STEP_CACHE, TASK06  # noqa: E402,F401
from robust.common import FPR_LEVELS, MODEL_SPECS, SHORT  # noqa: E402,F401

REVIEW = os.path.join(ROOT, 'data', 'review')
ATTACKS = os.path.join(REVIEW, 'attacks')
TARGETS = os.path.join(REVIEW, 'targets')
MODELS = os.path.join(REVIEW, 'models')
EVAL = os.path.join(REVIEW, 'eval')
ROBUST = os.path.join(ROOT, 'data', 'robust')
FINAL = os.path.join(ROOT, 'data', 'final')
REPORTS = os.path.join(ROOT, 'reports')


def refuse_if_exists(*paths):
    # a script must not overwrite an existing output
    for p in paths:
        if os.path.exists(p):
            sys.exit(f'refusing to run: {p} exists')


def all_thresholds():
    # thresholds of every model of tasks 8, 9 and 10 (columns model, spec, level, threshold, ...)
    import glob
    import pandas as pd
    fs = [os.path.join(ROBUST, 'eval', 'thresholds.csv')]
    fs += sorted(glob.glob(os.path.join(FINAL, 'eval', 'thresholds_*.csv')))
    fs += sorted(glob.glob(os.path.join(EVAL, 'thresholds_*.csv')))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)

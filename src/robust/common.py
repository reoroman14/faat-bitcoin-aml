# -*- coding: utf-8 -*-
# Task 8 shared paths, constants and helpers (task-7 constants are imported from src\rse\common, read only).
import os
import sys

os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
os.environ.setdefault('SGNN_PROTOCOL', 'P2')

ROOT = r'D:\BitcoinAML_SGNN'
SRC = os.path.join(ROOT, 'src')
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from rse.common import BUDGETS, FEE_TABLE, RSE_DATA, SEED, SGNN_THR  # noqa: E402,F401

ROBUST = os.path.join(ROOT, 'data', 'robust')
ATTACKS = os.path.join(ROBUST, 'attacks')
TARGETS = os.path.join(ROBUST, 'targets')
MODELS = os.path.join(ROBUST, 'models')
EVAL = os.path.join(ROBUST, 'eval')
REPORTS = os.path.join(ROOT, 'reports')

# the seven compared models: label -> scorer spec (all read only; the weighted RSE models of step 4 use rsew:<name>)
MODEL_SPECS = {
    'RSE main': 'rse:RSE_r2',
    'RSE clean': 'rse:RSE_clean',
    'V2_r2 alone': 'v2:V2_r2.json',
    'SGNN': 'sgnn',
    'CS-XGB': 'v2:V2_r0.json',
    'XGBoost': 'tree:XGB',
    'RF': 'tree:RF',
}
SHORT = {'RSE main': 'rse_main', 'RSE clean': 'rse_clean', 'V2_r2 alone': 'v2r2', 'SGNN': 'sgnn',
         'CS-XGB': 'csxgb', 'XGBoost': 'xgb', 'RF': 'rf'}
FPR_LEVELS = (0.005, 0.01, 0.02)
STRATEGIES = ('S1', 'S2', 'S3')
BEAM_WIDTH = 8
N_RESTARTS = 5


def refuse_if_exists(*paths):
    # a script must not overwrite an existing output
    for p in paths:
        if os.path.exists(p):
            sys.exit(f'refusing to run: {p} exists')

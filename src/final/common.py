# -*- coding: utf-8 -*-
# Task 9 shared paths, constants and helpers (task-7 and task-8 constants are imported, read only).
import os
import sys

os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
os.environ.setdefault('SGNN_PROTOCOL', 'P2')

ROOT = r'D:\BitcoinAML_SGNN'
SRC = os.path.join(ROOT, 'src')
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from rse.common import BUDGETS, FEE_TABLE, RSE_DATA, SGNN_THR, STEP_CACHE  # noqa: E402,F401
from robust.common import FPR_LEVELS, MODEL_SPECS, SHORT  # noqa: E402,F401

FINAL = os.path.join(ROOT, 'data', 'final')
ATTACKS = os.path.join(FINAL, 'attacks')
TARGETS = os.path.join(FINAL, 'targets')
MODELS = os.path.join(FINAL, 'models')
EVAL = os.path.join(FINAL, 'eval')
SAGE = os.path.join(FINAL, 'sage')
ROBUST = os.path.join(ROOT, 'data', 'robust')
REPORTS = os.path.join(ROOT, 'reports')
SEEDS = (1, 2, 3)


def refuse_if_exists(*paths):
    # a script must not overwrite an existing output
    for p in paths:
        if os.path.exists(p):
            sys.exit(f'refusing to run: {p} exists')

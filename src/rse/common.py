# -*- coding: utf-8 -*-
# Task 7 shared paths, constants and helpers.
import os
import sys

os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
os.environ.setdefault('SGNN_PROTOCOL', 'P2')

ROOT = r'D:\BitcoinAML_SGNN'
SRC = os.path.join(ROOT, 'src')
if SRC not in sys.path:
    sys.path.insert(0, SRC)

RSE_DATA = os.path.join(ROOT, 'data', 'rse')
STEP_CACHE = os.path.join(RSE_DATA, 'cache', 'sgnn_steps')
FEE_TABLE = os.path.join(ROOT, 'data', 'attacks', 'fee_table.csv')
TREE_SCORES = os.path.join(ROOT, 'data', 'attacks', 'models', 'p2_scores.csv')
TASK06 = os.path.join(ROOT, 'data', 'attacks_task06')
SGNN_PRED_DIR = os.path.join(ROOT, 'baseline', 'SGNN_causal', 'results', 'addr', 'SGNN_addr_att', 'results',
                             '128128_128128_128128_128_12864_t3549_sTrue5.0_f1r1_P2tr1-30v31-34_val_loss')
SGNN_PRED = os.path.join(SGNN_PRED_DIR, 'd0.3b1_t1000_112819262641st_0edge_cw0.50.5l0.0010.2e100_pred_val_loss_e10_{}.csv')

# the three budgets: (K new transactions, B satoshi of extra fees paid)
BUDGETS = {2: 50_000, 5: 200_000, 10: 1_000_000}
SEED = 1
SGNN_THR = 0.5
TRAIN_STEPS = range(1, 31)
VAL_STEPS = range(31, 35)
TEST_STEPS = range(35, 50)


def refuse_if_exists(*paths):
    # a script must not overwrite an existing output
    for p in paths:
        if os.path.exists(p):
            sys.exit(f'refusing to run: {p} exists')

# -*- coding: utf-8 -*-
# Task 15: the surrogates at attack time (tools\task14\sur14.Surrogate, imported unchanged). V2_r2 alone and CS-XGB use the task-14
# weights (data\v15\work), V2_x4 the weights of tools\task15\surrogate15.py (data\v16\work).
import os

import sur14
from t15 import WORK16

FILE15 = os.path.join(WORK16, 'surrogate_{}.npz')


def load(short):
    if short in ('v2r2', 'csxgb'):
        return sur14.Surrogate(short)
    old = sur14.FILE
    sur14.FILE = FILE15
    try:
        return sur14.Surrogate(short)
    finally:
        sur14.FILE = old

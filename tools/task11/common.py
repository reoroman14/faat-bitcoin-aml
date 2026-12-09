# -*- coding: utf-8 -*-
# Task 11 shared paths and helpers. Everything outside data\v13 is only read.
import os
import sys

sys.dont_write_bytecode = True
ROOT = r'D:\BitcoinAML_SGNN'
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.join(ROOT, 'tools', 'task09'))
from review.common import ATTACKS as REVIEW_ATTACKS, EVAL as REVIEW_EVAL, ROBUST, FINAL, RSE_DATA, refuse_if_exists  # noqa: E402,F401

OUT = os.path.join(ROOT, 'data', 'v13')
LOGS = os.path.join(ROOT, 'logs')
MODELS = ['SGNN', 'RF', 'XGBoost', 'CS-XGB', 'GraphSAGE', 'RSE clean', 'V2_r2 alone', 'RSE main']
LV = {'fpr0.005': '0.5%', 'fpr0.01': '1%', 'fpr0.02': '2%'}
NA = 'not available'


def out(name):
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, name)
    refuse_if_exists(p)
    return p

# -*- coding: utf-8 -*-
# Task 13 shared paths, settings and the memory guard (constants of tasks 7-10 are imported, read only). CPU only.
import os
import sys
import threading
import time

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True
sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from review.common import BUDGETS, FINAL, REVIEW, ROBUST, ROOT, all_thresholds, refuse_if_exists  # noqa: E402,F401

V14 = os.path.join(ROOT, 'data', 'v14')
ATTACKS = os.path.join(V14, 'attacks')
TARGETS = os.path.join(V14, 'targets')
K, B_SAT = 10, BUDGETS[10]
# label -> (short name, spec); the same as src\robust\common
MODELS = {'V2_r2 alone': ('v2r2', 'v2:V2_r2.json'), 'CS-XGB': ('csxgb', 'v2:V2_r0.json')}
LV = ('fpr0.005', 'fpr0.01', 'fpr0.02')
LVTXT = {'fpr0.005': '0.5%', 'fpr0.01': '1%', 'fpr0.02': '2%'}
MIN_GB = 8.0


def free_ram():
    from review.memguard import free_gb
    return free_gb()[0]


class MemWatch(threading.Thread):
    # samples free RAM every 2 s; .min = lowest value seen
    def __init__(self):
        super().__init__(daemon=True)
        self.start_gb = self.min = free_ram()
        self.start()

    def run(self):
        while True:
            self.min = min(self.min, free_ram())
            time.sleep(2)

    def txt(self):
        return f'free RAM {free_ram():.1f} GB (start {self.start_gb:.1f}, lowest {self.min:.1f})'

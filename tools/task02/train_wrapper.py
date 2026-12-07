# -*- coding: utf-8 -*-
# Task 2, step 5: run train/train_address.py unchanged (as __main__, cwd = SGNN_work\train,
# PYTHONPATH = SGNN_work) and afterwards report wall time and peak GPU memory of this process.
import os
import runpy
import sys
import time

SGNN_WORK = r'D:\BitcoinAML_SGNN\baseline\SGNN_work'
os.chdir(os.path.join(SGNN_WORK, 'train'))
if SGNN_WORK not in sys.path:
    sys.path.insert(0, SGNN_WORK)
print(f'[train_wrapper] cwd = {os.getcwd()}, PYTHONPATH = {os.environ.get("PYTHONPATH")}', flush=True)

t0 = time.time()
runpy.run_path(os.path.join(SGNN_WORK, 'train', 'train_address.py'), run_name='__main__')
elapsed = time.time() - t0

import torch
print(f'[train_wrapper] total wall time (data loading + training): {elapsed:.1f} s', flush=True)
print(f'[train_wrapper] gpu: {torch.cuda.get_device_name(0)}', flush=True)
print(f'[train_wrapper] torch.cuda.max_memory_allocated: {torch.cuda.max_memory_allocated() / 1024 ** 2:.1f} MiB', flush=True)
print(f'[train_wrapper] torch.cuda.max_memory_reserved: {torch.cuda.max_memory_reserved() / 1024 ** 2:.1f} MiB', flush=True)

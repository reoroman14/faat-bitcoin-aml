# -*- coding: utf-8 -*-
# Task 3, step 3: run train/train_address.py of SGNN_temporal as __main__ (cwd = SGNN_temporal\train,
# SGNN_temporal on sys.path) and afterwards report wall time and peak GPU memory of this process.
# The protocol comes from SGNN_temporal\config\dataset.conf (protocol = P2) unless SGNN_PROTOCOL is set.
import os
import runpy
import sys
import time

SGNN_TEMPORAL = r'D:\BitcoinAML_SGNN\baseline\SGNN_temporal'
os.chdir(os.path.join(SGNN_TEMPORAL, 'train'))
if SGNN_TEMPORAL not in sys.path:
    sys.path.insert(0, SGNN_TEMPORAL)
print(f'[train_wrapper] cwd = {os.getcwd()}, SGNN_PROTOCOL = {os.environ.get("SGNN_PROTOCOL")}', flush=True)

t0 = time.time()
runpy.run_path(os.path.join(SGNN_TEMPORAL, 'train', 'train_address.py'), run_name='__main__')
elapsed = time.time() - t0

import torch
print(f'[train_wrapper] total wall time (data loading + training): {elapsed:.1f} s', flush=True)
print(f'[train_wrapper] gpu: {torch.cuda.get_device_name(0)}', flush=True)
print(f'[train_wrapper] torch.cuda.max_memory_allocated: {torch.cuda.max_memory_allocated() / 1024 ** 2:.1f} MiB', flush=True)
print(f'[train_wrapper] torch.cuda.max_memory_reserved: {torch.cuda.max_memory_reserved() / 1024 ** 2:.1f} MiB', flush=True)

# -*- coding: utf-8 -*-
# Task 4, step 6: run train/train_address.py of SGNN_causal as __main__ (cwd = SGNN_causal\train, SGNN_causal on
# sys.path), protocol P2 from SGNN_causal\config\dataset.conf, address features from
# data\causal_features\addr_feature_np_list.npz (SGNN_causal\config\path.conf). Afterwards report wall time and peak
# GPU memory of this process. Copy of tools\task03\train_wrapper.py with the folder changed and the guards below.
import configparser
import os
import runpy
import sys
import time

SGNN_CAUSAL = r'D:\BitcoinAML_SGNN\baseline\SGNN_causal'
CAUSAL_NPZ = r'D:\BitcoinAML_SGNN\data\causal_features\addr_feature_np_list.npz'
# guard 1: the causal npz must exist; otherwise SGNN's get_all_np_list() would regenerate every npz through the data
# junction, i.e. inside SGNN_work\data
assert os.path.exists(CAUSAL_NPZ), CAUSAL_NPZ
# guard 2: path.conf of SGNN_causal must point to the causal npz, and every other npz it reads must exist
cfg = configparser.ConfigParser()
cfg.read(os.path.join(SGNN_CAUSAL, 'config', 'path.conf'), encoding='utf-8')
assert os.path.normcase(os.path.normpath(cfg['addr0_tx_mean']['addr_feature_np_list'])) == os.path.normcase(CAUSAL_NPZ)
for k in ['addr_class_np_list', 'tx_np_list', 'hyperedge_np_list', 'addr_edge_np_list', 'idx_np_list']:
    assert os.path.exists(os.path.join(SGNN_CAUSAL, cfg['addr0_tx_mean'][k])), k
# guard 3: no protocol override from the environment; P2 comes from dataset.conf
assert os.environ.get('SGNN_PROTOCOL') in (None, 'P2')

os.chdir(os.path.join(SGNN_CAUSAL, 'train'))
if SGNN_CAUSAL not in sys.path:
    sys.path.insert(0, SGNN_CAUSAL)
print(f'[train_wrapper] cwd = {os.getcwd()}, SGNN_PROTOCOL = {os.environ.get("SGNN_PROTOCOL")}', flush=True)
print(f'[train_wrapper] address features: {CAUSAL_NPZ}', flush=True)

t0 = time.time()
runpy.run_path(os.path.join(SGNN_CAUSAL, 'train', 'train_address.py'), run_name='__main__')
elapsed = time.time() - t0

import torch
print(f'[train_wrapper] total wall time (data loading + training): {elapsed:.1f} s', flush=True)
print(f'[train_wrapper] gpu: {torch.cuda.get_device_name(0)}', flush=True)
print(f'[train_wrapper] torch.cuda.max_memory_allocated: {torch.cuda.max_memory_allocated() / 1024 ** 2:.1f} MiB', flush=True)
print(f'[train_wrapper] torch.cuda.max_memory_reserved: {torch.cuda.max_memory_reserved() / 1024 ** 2:.1f} MiB', flush=True)

# -*- coding: utf-8 -*-
# Task 9, step 2: train the causal SGNN on P2 with another seed (baseline\SGNN_seeds, released hyperparameters, 100
# epochs, model selection by the minimum validation loss, as in task 4). Copy of tools\task04\train_wrapper.py with the
# folder changed, the seed given on the command line (environment variable SGNN_SEED, read by
# SGNN_seeds\utils\config_utils.py) and a guard that refuses to run if this seed's result folder exists.
# Usage: python -B train_sgnn_seed.py <seed>
import configparser
import os
import runpy
import sys
import time

SEED = int(sys.argv[1])
SGNN = r'D:\BitcoinAML_SGNN\baseline\SGNN_seeds'
CAUSAL_NPZ = r'D:\BitcoinAML_SGNN\data\causal_features\addr_feature_np_list.npz'
SUB = f'128128_128128_128128_128_12864_t3549_sTrue5.0_f1r1_P2tr1-30v31-34_val_loss_seed{SEED}'
# guards of task 4: if an npz were missing, SGNN would rebuild all of them through the data junction
assert os.path.exists(CAUSAL_NPZ), CAUSAL_NPZ
cfg = configparser.ConfigParser()
cfg.read(os.path.join(SGNN, 'config', 'path.conf'), encoding='utf-8')
assert os.path.normcase(os.path.normpath(cfg['addr0_tx_mean']['addr_feature_np_list'])) == os.path.normcase(CAUSAL_NPZ)
for k in ['addr_class_np_list', 'tx_np_list', 'hyperedge_np_list', 'addr_edge_np_list', 'idx_np_list']:
    assert os.path.exists(os.path.join(SGNN, cfg['addr0_tx_mean'][k])), k
assert os.environ.get('SGNN_PROTOCOL') in (None, 'P2')
for d in ('results', 'paras', 'logs'):
    p = os.path.join(SGNN, 'results', 'addr', 'SGNN_addr_att', d, SUB)
    if os.path.exists(p):
        sys.exit(f'refusing to run: {p} exists')
os.environ['SGNN_SEED'] = str(SEED)
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True

os.chdir(os.path.join(SGNN, 'train'))
sys.path.insert(0, SGNN)
print(f'[train_sgnn_seed] seed {SEED}, cwd = {os.getcwd()}', flush=True)
t0 = time.time()
ns = runpy.run_path(os.path.join(SGNN, 'train', 'train_address.py'), run_name='__main__')
elapsed = time.time() - t0

import torch  # noqa: E402

print(f'[train_sgnn_seed] seed used by train_config: {ns["seed"]}; result folder {ns["model_subfolder"]}', flush=True)
assert int(ns['seed']) == SEED
print(f'[train_sgnn_seed] wall time: {elapsed:.1f} s', flush=True)
print(f'[train_sgnn_seed] torch.cuda.max_memory_allocated: {torch.cuda.max_memory_allocated() / 1024 ** 2:.1f} MiB',
      flush=True)

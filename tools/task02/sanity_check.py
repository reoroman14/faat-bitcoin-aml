# -*- coding: utf-8 -*-
# Task 2, step 4: compare the generated npz data with the sanity numbers of the task 1 report
# (shipped results/addr/SGNN_addr_att/paras/now/SGNN/addr_analysis_{train,test}.csv).
# It builds the train/test masks with the repo's own dataloader (seed from model.conf, rs_NP_ratio
# from dataset.conf) exactly as train_address.py does, but does not train anything.
# Run with cwd = SGNN_work\train and PYTHONPATH = SGNN_work.
import os
import sys

SGNN_WORK = r'D:\BitcoinAML_SGNN\baseline\SGNN_work'
sys.path.insert(0, SGNN_WORK)

import numpy as np
import pandas as pd

from utils.config_utils import get_config
from dataloader.hetero_loader import get_hetero_train_test_loader

SHIPPED = r'D:\BitcoinAML_SGNN\baseline\SGNN_original\results\addr\SGNN_addr_att\paras\now\SGNN'
NP_DIR = os.path.join(SGNN_WORK, 'data', 'np', 'addr0_tx_mean')

# 1. Shapes of the npz arrays
print('== npz contents')
per_step = {}
for name in ['addr_feature_np_list', 'addr_class_np_list', 'tx_np_list', 'hyperedge_np_list',
             'addr_edge_np_list', 'idx_np_list']:
    data = np.load(os.path.join(NP_DIR, name + '.npz'), allow_pickle=True)
    for key in data.files:
        arr = data[key]
        shapes = [tuple(x.shape) for x in arr]
        rows = [s[0] for s in shapes]
        per_step[key] = rows
        print(f'{name}.npz [{key}]: outer {arr.shape} {arr.dtype}; element 0 shape {shapes[0]}; '
              f'element dtype {arr[0].dtype}; rows min {min(rows)} max {max(rows)} total {sum(rows)}')

addr_rows = per_step['addr_features_train_list'] + per_step['addr_features_test_list']
print(f'address rows per step: n_steps {len(addr_rows)}, min {min(addr_rows)}, max {max(addr_rows)}, '
      f'mean {np.mean(addr_rows):.0f}, total {sum(addr_rows)}  (task 1 expectation: 4,940-34,853, mean 18,789, total 920,691)')
tx_rows = per_step['txs_features_list']
print(f'transaction rows per step: min {min(tx_rows)}, max {max(tx_rows)}, mean {np.mean(tx_rows):.0f}, '
      f'total {sum(tx_rows)}  (task 1 expectation: 1,077-7,844, mean 4,138, total 202,804)')
addr_feat = np.load(os.path.join(NP_DIR, 'addr_feature_np_list.npz'), allow_pickle=True)['addr_features_train_list'][0]
tx_feat = np.load(os.path.join(NP_DIR, 'tx_np_list.npz'), allow_pickle=True)['txs_features_list'][0]
print(f'address feature columns used by the model ([:, 2:]): {addr_feat[:, 2:].shape[1]} (model.conf expects 237)')
print(f'transaction feature columns used by the model ([:, 5:]): {tx_feat[:, 5:].shape[1]} (model.conf expects 182)')
print(f'first address row columns 0-3: {addr_feat[0, :4]}')
print(f'first transaction row columns 0-5: {tx_feat[0, :6]}')

# 2. Masks built by the repo dataloader
rs_NP_ratio = int(get_config('dataset')['Elliptic++']['rs_NP_ratio'])
train_loader, test_loader = get_hetero_train_test_loader(rs_NP_ratio)
rows = []
for i, data in enumerate(train_loader):
    y = data['address'].y.numpy()
    tr = data['address'].train_mask.numpy()
    te = test_loader[i]['address'].test_mask.numpy()
    rows.append({'Time step': i + 1, 'n_addr': len(y),
                 'train_rows': int(tr.sum()), 'train_illicit': int((y[tr] == 1).sum()),
                 'test_rows': int(te.sum()), 'test_illicit': int((y[te] == 1).sum())})
ours = pd.DataFrame(rows)

# 3. Shipped per-step counts
ship_train = pd.read_csv(os.path.join(SHIPPED, 'addr_analysis_train.csv'))
ship_test = pd.read_csv(os.path.join(SHIPPED, 'addr_analysis_test.csv'))
ours['shipped_train_rows'] = ship_train.groupby('Time step').size().reindex(ours['Time step']).to_numpy()
ours['shipped_train_illicit'] = ship_train[ship_train['class'] == 1].groupby('Time step').size().reindex(ours['Time step']).fillna(0).astype(int).to_numpy()
ours['shipped_test_rows'] = ship_test.groupby('Time step').size().reindex(ours['Time step']).to_numpy()
ours['shipped_test_illicit'] = ship_test[ship_test['class'] == 1].groupby('Time step').size().reindex(ours['Time step']).fillna(0).astype(int).to_numpy()
ours['diff_train'] = ours['train_rows'] - ours['shipped_train_rows']
ours['diff_test'] = ours['test_rows'] - ours['shipped_test_rows']
pd.set_option('display.width', 250)
pd.set_option('display.max_rows', 100)
print('== per time step: ours vs shipped')
print(ours.to_string(index=False))
print('== totals')
for col in ['train_rows', 'train_illicit', 'test_rows', 'test_illicit']:
    print(f'{col}: ours {int(ours[col].sum())}, shipped {int(ours["shipped_" + col].sum())}, '
          f'difference {int(ours[col].sum() - ours["shipped_" + col].sum())}')
print(f'time steps with different train rows: {int((ours["diff_train"] != 0).sum())}, '
      f'with different test rows: {int((ours["diff_test"] != 0).sum())}')
ours.to_csv(r'D:\BitcoinAML_SGNN\logs\task02_step4_per_step_counts.csv', index=False)

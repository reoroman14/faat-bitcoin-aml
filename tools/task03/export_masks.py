# -*- coding: utf-8 -*-
# Task 3: build the per-time-step node masks with the loader of one SGNN copy, the same way train_address.py
# does it (seed from model.conf, rs_NP_ratio = 5.0 as parsed by train_config.py), and save them.
# Usage: python -B export_masks.py <repo_root> <protocol: released|P1|P2> <out_npz>
#   released = the unchanged loader of SGNN_work (get_hetero_train_test_loader)
#   P1 / P2  = the task 3 loader of SGNN_temporal (get_hetero_train_val_test_loader), SGNN_PROTOCOL set accordingly
# Run with -B so that no byte-code is written into the repo folder.
import os
import sys
import time

repo, protocol, out = os.path.abspath(sys.argv[1]), sys.argv[2], os.path.abspath(sys.argv[3])
if protocol in ('P1', 'P2'):
    os.environ['SGNN_PROTOCOL'] = protocol
sys.path.insert(0, repo)
os.chdir(os.path.join(repo, 'train'))

import numpy as np

t0 = time.time()
# importing the loader runs setup_seed(seed) exactly as in train_address.py
if protocol == 'released':
    from dataloader.hetero_loader import get_hetero_train_test_loader
    train_loader, test_loader = get_hetero_train_test_loader(5.0)
    # under the released protocol the train and test loaders are the same 49 graphs
    assert len(train_loader) == len(test_loader) == 49
    graphs = train_loader
    period_names = ['all'] * 49
else:
    from dataloader.hetero_loader import get_hetero_train_val_test_loader
    from dataloader.protocol import get_periods
    train_loader, val_loader, test_loader = get_hetero_train_val_test_loader(5.0)
    if protocol == 'P1':
        assert len(val_loader) == 0 and len(train_loader) == len(test_loader) == 49
        graphs = train_loader
        period_names = ['all'] * 49
    else:
        graphs = list(train_loader) + list(val_loader) + list(test_loader)
        assert len(graphs) == 49
        periods = get_periods()
        period_names = []
        for step in range(1, 50):
            name = [k for k, v in periods.items() if v is not None and v[0] <= step <= v[1]]
            period_names.append(name[0])
print(f'loader built in {time.time() - t0:.1f} s', flush=True)

arrays = {'period': np.array(period_names)}
for node in ['address', 'transaction']:
    sizes = []
    for mask_name in ['train_mask', 'val_mask', 'test_mask']:
        parts = []
        for g in graphs:
            store = g[node]
            if mask_name in store:
                parts.append(store[mask_name].numpy())
            else:
                parts.append(np.zeros(store.y.shape[0], dtype=bool))
        arrays[f'{node}_{mask_name}'] = np.concatenate(parts)
    arrays[f'{node}_y'] = np.concatenate([g[node].y.numpy() for g in graphs])
    arrays[f'{node}_step'] = np.concatenate([np.full(g[node].y.shape[0], s + 1) for s, g in enumerate(graphs)])
np.savez_compressed(out, **arrays)
for node in ['address', 'transaction']:
    y = arrays[f'{node}_y']
    for mask_name in ['train_mask', 'val_mask', 'test_mask']:
        m = arrays[f'{node}_{mask_name}']
        print(f'{node} {mask_name}: rows {int(m.sum())}, illicit {int((y[m] == 1).sum())}, licit {int((y[m] == 0).sum())}')
print(f'saved {out} after {time.time() - t0:.1f} s')

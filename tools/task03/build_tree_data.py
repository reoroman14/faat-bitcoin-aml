# -*- coding: utf-8 -*-
# Task 3, step 4 (data): extract the address rows and the 237 address features that SGNN uses
# (columns [:, 2:] of the per-time-step arrays in addr_feature_np_list.npz, unscaled) for the tree baselines.
# Saves (in tools\task03\out):
#   tree_data.npz      labelled address rows only (class 0/1): step, row (index inside the step graph), address, y, X
#   address_steps.npz  every address row of every step (step, address), used to find "new" test addresses
#   feature_names.txt  the 237 feature names (header of wallets_features_with_tx_features_mean.csv, columns 2..238)
# Reads SGNN_work\data only; nothing is written there.
import os
import time

import numpy as np

NP_DIR = r'D:\BitcoinAML_SGNN\baseline\SGNN_work\data\np\addr0_tx_mean'
MEAN_CSV = r'D:\BitcoinAML_SGNN\baseline\SGNN_work\data\wallets_features_with_tx_features_mean.csv'
OUT = r'D:\BitcoinAML_SGNN\tools\task03\out'

t0 = time.time()
feat = np.load(os.path.join(NP_DIR, 'addr_feature_np_list.npz'), allow_pickle=True)
classes = np.load(os.path.join(NP_DIR, 'addr_class_np_list.npz'), allow_pickle=True)['addr_classes_list']
assert len(classes) == 49


def step_arrays():
    # yields (step index, feature array); the two npz keys are loaded one after the other to limit peak RAM
    i = 0
    for key in ['addr_features_train_list', 'addr_features_test_list']:
        part = feat[key]
        print(f'loaded {key} ({len(part)} steps) after {time.time() - t0:.1f} s', flush=True)
        for k in range(len(part)):
            yield i, part[k]
            part[k] = None
            i += 1
        del part
    assert i == 49


steps, rows, addrs, ys, Xs = [], [], [], [], []
all_steps, all_addrs = [], []
for i, a in step_arrays():
    c = classes[i]
    # the feature rows and the class rows must describe the same addresses in the same order
    assert a.shape[0] == c.shape[0] and (a[:, 0] == c[:, 0]).all(), f'row order differs in step {i + 1}'
    # column 1 of the feature array is the time step
    assert (a[:, 1].astype(int) == i + 1).all(), f'time step column differs in step {i + 1}'
    y = c[:, 1].astype(int)
    lab = np.where(y != 3)[0]
    steps.append(np.full(len(lab), i + 1, dtype=np.int16))
    rows.append(lab.astype(np.int32))
    addrs.append(a[lab, 0].astype(str))
    ys.append(y[lab].astype(np.int8))
    Xs.append(a[lab, 2:].astype(np.float64))
    all_steps.append(np.full(a.shape[0], i + 1, dtype=np.int16))
    all_addrs.append(a[:, 0].astype(str))
X = np.concatenate(Xs)
assert X.shape[1] == 237 and np.isfinite(X).all()
np.savez(os.path.join(OUT, 'tree_data.npz'), step=np.concatenate(steps), row=np.concatenate(rows),
         address=np.concatenate(addrs), y=np.concatenate(ys), X=X)
np.savez(os.path.join(OUT, 'address_steps.npz'), step=np.concatenate(all_steps), address=np.concatenate(all_addrs))
with open(MEAN_CSV, 'r', encoding='utf-8') as f:
    header = f.readline().strip().split(',')
names = header[2:]
assert len(names) == 237, len(names)
with open(os.path.join(OUT, 'feature_names.txt'), 'w', encoding='utf-8') as f:
    f.write('\n'.join(names) + '\n')
y_all = np.concatenate(ys)
print(f'labelled address rows {len(y_all)} (illicit {int((y_all == 1).sum())}, licit {int((y_all == 0).sum())}); '
      f'all address rows {sum(len(s) for s in all_steps)}; X {X.shape}; {time.time() - t0:.1f} s')

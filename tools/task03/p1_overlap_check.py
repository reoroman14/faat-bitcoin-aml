# -*- coding: utf-8 -*-
# Task 3: overlap between P1 train and test address rows (same row in both masks, or same address in any step),
# and the same counts for P2 (train/validation vs test), to explain the gap between P1 and P2.
import numpy as np

OUT = r'D:\BitcoinAML_SGNN\tools\task03\out'
steps = np.load(OUT + r'\address_steps.npz')
addr = steps['address']
for protocol in ['P1', 'P2']:
    m = np.load(OUT + rf'\masks_SGNN_temporal_{protocol}.npz')
    tr, te = m['address_train_mask'], m['address_test_mask']
    va = m['address_val_mask']
    seen = set(addr[tr | va].tolist())
    same_row = int((tr & te).sum())
    in_train = np.array([a in seen for a in addr[te]])
    y = m['address_y'][te]
    print(f'{protocol}: test rows {int(te.sum())}; rows that are also train rows (same step) {same_row}; '
          f'test rows whose address is also a train/validation row in some step {int(in_train.sum())} '
          f'({in_train.mean():.1%}); illicit test rows {int((y == 1).sum())}, of which address also in train/val '
          f'{int(in_train[y == 1].sum())} ({in_train[y == 1].mean():.1%})')

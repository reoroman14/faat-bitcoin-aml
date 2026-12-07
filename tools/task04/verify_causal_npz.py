# -*- coding: utf-8 -*-
# Task 4, step 4 (identity check after saving): reload data\causal_features\addr_feature_np_list.npz and compare it
# step by step with the original SGNN_work npz: same keys, same number of steps, same shapes, identical address and
# time-step columns, identical 182 transaction-mean columns (2+55 .. 238), wallet columns equal to
# causal_wallet_features.npz. Also checks the label file rows (addr_class_np_list.npz) against the address column.
import time

import numpy as np

ORIG = r'D:\BitcoinAML_SGNN\baseline\SGNN_work\data\np\addr0_tx_mean\addr_feature_np_list.npz'
CLS = r'D:\BitcoinAML_SGNN\baseline\SGNN_work\data\np\addr0_tx_mean\addr_class_np_list.npz'
NEW = r'D:\BitcoinAML_SGNN\data\causal_features\addr_feature_np_list.npz'
CW = r'D:\BitcoinAML_SGNN\data\causal_features\causal_wallet_features.npz'

t0 = time.time()
o = np.load(ORIG, allow_pickle=True)
n = np.load(NEW, allow_pickle=True)
cw = np.load(CW, allow_pickle=False)
classes = np.load(CLS, allow_pickle=True)['addr_classes_list']
assert sorted(o.files) == sorted(n.files) == ['addr_features_test_list', 'addr_features_train_list']
step = 0
off = 0
n_changed = 0
for key in ['addr_features_train_list', 'addr_features_test_list']:
    po, pn = o[key], n[key]
    assert len(po) == len(pn) == {'addr_features_train_list': 34, 'addr_features_test_list': 15}[key]
    for k in range(len(po)):
        step += 1
        a, b = po[k], pn[k]
        assert a.shape == b.shape and a.shape[1] == 239, step
        assert (a[:, 0] == b[:, 0]).all(), f'address column differs in step {step}'
        assert (a[:, 1] == b[:, 1]).all() and (b[:, 1].astype(int) == step).all(), f'time step differs in step {step}'
        assert (a[:, 57:].astype(np.float64) == b[:, 57:].astype(np.float64)).all(), f'tx-mean columns differ, step {step}'
        assert (classes[step - 1][:, 0] == b[:, 0]).all(), f'label rows differ in step {step}'
        m = len(a)
        assert (cw['step'][off:off + m] == step).all() and (cw['address'][off:off + m] == b[:, 0].astype(str)).all()
        assert (cw['X'][off:off + m] == b[:, 2:57].astype(np.float64)).all(), f'wallet columns differ, step {step}'
        n_changed += int((~np.isclose(a[:, 2:57].astype(np.float64), b[:, 2:57].astype(np.float64),
                                      rtol=1e-6, atol=1e-12)).any(axis=1).sum())
        off += m
        po[k] = None
        pn[k] = None
assert step == 49 and off == len(cw['step']) == 920691
print(f'OK: 49 steps, {off:,} rows; addresses, time steps, label rows and the 182 transaction-mean columns identical '
      f'to the original; rows whose 55 wallet values differ from Elliptic++: {n_changed:,}; {time.time() - t0:.0f} s')

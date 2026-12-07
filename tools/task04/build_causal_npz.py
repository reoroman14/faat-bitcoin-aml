# -*- coding: utf-8 -*-
# Task 4, step 4: causal address features.
# For every time step t = 1..49 and every address row of SGNN's step-t address array, compute the 55 wallet features
# with build_address_features(edges, cutoff=t) (only edges in time steps <= t). Then rebuild SGNN's
# addr_feature_np_list.npz: same keys, same per-step arrays, same rows and order, same columns
# (0 address, 1 time step, 2..56 the 55 wallet features, 57..238 the 182 per-step transaction-mean features);
# only columns 2..56 are replaced by the causal values.
# Identity checks per step: address column and time-step column identical to the original, the 182 transaction-mean
# columns identical (the same objects), shapes identical, no missing causal value.
# Reads (read only): SGNN_work\data\np\addr0_tx_mean\addr_feature_np_list.npz and the raw edges.
# Writes (new files only): data\causal_features\addr_feature_np_list.npz, causal_wallet_features.npz,
#                          causal_build_per_step.csv
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from features.address_features import FEATURE_NAMES, build_address_features
from features.raw_edges import load_elliptic_edges

SRC = r'D:\BitcoinAML_SGNN\baseline\SGNN_work\data\np\addr0_tx_mean\addr_feature_np_list.npz'
OUT_DIR = r'D:\BitcoinAML_SGNN\data\causal_features'
OUT_NPZ = os.path.join(OUT_DIR, 'addr_feature_np_list.npz')
FULL = r'D:\BitcoinAML_SGNN\tools\task04\out\built_full_history.pkl'
W0, W1 = 2, 2 + 55
for p in [OUT_NPZ, os.path.join(OUT_DIR, 'causal_wallet_features.npz')]:
    assert not os.path.exists(p), f'{p} exists; this script does not overwrite anything'

t0 = time.time()
edges = load_elliptic_edges()
last_step = edges.groupby('address')['time_step'].max()
full = pd.read_pickle(FULL)
print(f'edges {len(edges):,}; full-history features {full.shape} ({time.time() - t0:.1f} s)', flush=True)
src = np.load(SRC, allow_pickle=True)
keys = ['addr_features_train_list', 'addr_features_test_list']
parts = {}
stats = []
c_steps, c_rows, c_addr, c_X = [], [], [], []
step = 0
for key in keys:
    part = src[key]
    print(f'loaded {key}: {len(part)} steps ({time.time() - t0:.1f} s)', flush=True)
    new_part = np.empty(len(part), dtype=object)
    for k in range(len(part)):
        step += 1
        a = part[k]
        ts = time.time()
        addrs = a[:, 0].astype(str)
        assert (a[:, 1].astype(int) == step).all(), f'time step column differs in step {step}'
        assert len(set(addrs)) == len(addrs), f'duplicate address rows in step {step}'
        causal = build_address_features(edges, cutoff=step, cutoff_on='time_step', addresses=addrs)
        assert list(causal.index) == list(addrs), f'row order differs in step {step}'
        assert list(causal.columns) == FEATURE_NAMES
        cv = causal.values
        assert np.isfinite(cv).all(), f'missing causal value in step {step} (address without edges up to step)'
        new = a.copy()
        new[:, W0:W1] = cv
        # identity checks against the original array
        assert new.shape == a.shape
        assert (new[:, 0] == a[:, 0]).all() and (new[:, 1] == a[:, 1]).all()
        assert all(new[i, j] is a[i, j] for i in (0, len(a) - 1) for j in range(W1, a.shape[1]))
        assert (new[:, W1:] == a[:, W1:]).all(), f'transaction-mean columns changed in step {step}'
        orig_w = a[:, W0:W1].astype(np.float64)
        same_as_elliptic = np.all(np.abs(cv - orig_w) <= 1e-6 * np.abs(orig_w) + 1e-12, axis=1)
        f_full = full.loc[addrs].values
        same_as_full = np.all(np.abs(cv - f_full) <= 1e-6 * np.abs(f_full) + 1e-12, axis=1)
        no_later = last_step.loc[addrs].values <= step
        # an address without activity after step t must get exactly its full-history builder features
        assert (np.abs(cv[no_later] - f_full[no_later]) <= 1e-9 * np.abs(f_full[no_later]) + 1e-12).all(), \
            f'causal != full history for an address without later activity in step {step}'
        stats.append({'time_step': step, 'rows': len(a), 'rows_with_later_activity': int((~no_later).sum()),
                      'rows_equal_full_history_builder': int(same_as_full.sum()),
                      'rows_equal_elliptic_wallet_features': int(same_as_elliptic.sum()),
                      'seconds': round(time.time() - ts, 2)})
        print(stats[-1], flush=True)
        c_steps.append(np.full(len(a), step, dtype=np.int16))
        c_rows.append(np.arange(len(a), dtype=np.int32))
        c_addr.append(addrs)
        c_X.append(cv)
        new_part[k] = new
        part[k] = None
    parts[key] = new_part
    del part
assert step == 49
os.makedirs(OUT_DIR, exist_ok=True)
pd.DataFrame(stats).to_csv(os.path.join(OUT_DIR, 'causal_build_per_step.csv'), index=False)
np.savez(os.path.join(OUT_DIR, 'causal_wallet_features.npz'), step=np.concatenate(c_steps), row=np.concatenate(c_rows),
         address=np.concatenate(c_addr), X=np.concatenate(c_X), feature_names=np.array(FEATURE_NAMES))
print(f'saved causal_wallet_features.npz ({time.time() - t0:.1f} s)', flush=True)
np.savez(OUT_NPZ, **parts)
print(f'saved {OUT_NPZ} ({os.path.getsize(OUT_NPZ):,} bytes, {time.time() - t0:.1f} s)', flush=True)
s = pd.DataFrame(stats)
print(f"rows {s.rows.sum():,}; with later activity {s.rows_with_later_activity.sum():,}; "
      f"equal to full-history builder {s.rows_equal_full_history_builder.sum():,}; "
      f"equal to Elliptic++ wallet features {s.rows_equal_elliptic_wallet_features.sum():,}")
print(f'done {time.time() - t0:.1f} s')

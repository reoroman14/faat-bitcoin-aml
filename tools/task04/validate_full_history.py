# -*- coding: utf-8 -*-
# Task 4, step 3: run build_address_features() with no cutoff on all Elliptic++ edges and compare every feature with
# wallets_features.csv (one row per address; the features are identical in all time steps of an address).
# Per feature: share of exact matches, share within tolerance, Pearson correlation, maximum absolute difference and
# 5 example mismatches. Tolerance: |built - elliptic| <= 1e-6 * |elliptic| + 1e-12 (the 1e-12 absolute term only
# absorbs float rounding around zero; it is 1e-4 satoshi for BTC features and far below 1 for counts and blocks).
# Outputs: tools\task04\out\validation_table.csv, validation_examples.csv, built_full_history.pkl
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from features.address_features import FEATURE_NAMES, build_address_features
from features.raw_edges import DEFAULT_DATA_DIR, load_elliptic_edges

OUT = r'D:\BitcoinAML_SGNN\tools\task04\out'
os.makedirs(OUT, exist_ok=True)
RTOL, ATOL = 1e-6, 1e-12

t0 = time.time()
edges = load_elliptic_edges()
print(f'edges {len(edges):,}, value NaN {int(edges.value_btc.isna().sum())} ({time.time() - t0:.1f} s)', flush=True)
wf = pd.read_csv(os.path.join(DEFAULT_DATA_DIR, 'wallets_features.csv'))
assert list(wf.columns[2:]) == FEATURE_NAMES, 'feature order differs from wallets_features.csv'
wf = wf.drop_duplicates('address').set_index('address')[FEATURE_NAMES]
print(f'wallet addresses {len(wf):,} ({time.time() - t0:.1f} s)', flush=True)
t1 = time.time()
built = build_address_features(edges)
build_s = time.time() - t1
print(f'built {built.shape} in {build_s:.1f} s', flush=True)
built.to_pickle(os.path.join(OUT, 'built_full_history.pkl'))
print('addresses only in built:', len(built.index.difference(wf.index)), 'only in Elliptic++:', len(wf.index.difference(built.index)))
b = built.reindex(wf.index)
rows, examples = [], []
for col in FEATURE_NAMES:
    x = b[col].values.astype(float)
    y = wf[col].values.astype(float)
    exact = x == y
    tol = np.abs(x - y) <= RTOL * np.abs(y) + ATOL
    finite = np.isfinite(x) & np.isfinite(y)
    r = np.corrcoef(x[finite], y[finite])[0, 1] if np.std(x[finite]) > 0 and np.std(y[finite]) > 0 else np.nan
    d = np.abs(x - y)
    rows.append({'feature': col, 'addresses': len(y), 'computed': int(np.isfinite(x).sum()), 'exact_share': exact.mean(),
                 'within_tol_share': tol.mean(), 'mismatches': int((~tol).sum()), 'pearson': r,
                 'max_abs_diff': np.nanmax(d), 'elliptic_max_abs': np.nanmax(np.abs(y))})
    bad = np.where(~tol)[0]
    # 5 example mismatches: the largest absolute differences
    for i in bad[np.argsort(-d[bad])][:5]:
        examples.append({'feature': col, 'address': wf.index[i], 'built': x[i], 'elliptic': y[i], 'abs_diff': d[i]})
tab = pd.DataFrame(rows)
tab.to_csv(os.path.join(OUT, 'validation_table.csv'), index=False)
pd.DataFrame(examples).to_csv(os.path.join(OUT, 'validation_examples.csv'), index=False)
pd.set_option('display.width', 250)
print(tab.to_string(index=False, float_format=lambda v: f'{v:.6g}'))
print(f'features with within-tolerance share >= 0.95: {(tab.within_tol_share >= 0.95).sum()} of {len(tab)}')
allok = np.ones(len(wf), dtype=bool)
for col in FEATURE_NAMES:
    x = b[col].values.astype(float)
    y = wf[col].values.astype(float)
    allok &= np.abs(x - y) <= RTOL * np.abs(y) + ATOL
print(f'addresses with all 55 features within tolerance: {allok.sum():,} ({allok.mean():.6f})')
print(f'done {time.time() - t0:.1f} s')

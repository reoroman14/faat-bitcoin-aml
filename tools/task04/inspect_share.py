# -*- coding: utf-8 -*-
# Task 4, step 3 (investigation): characterise the addresses whose fees_as_share_* (and btc_* / gap) features do not
# match wallets_features.csv after validation round 1. Reads tools\task04\out\built_full_history.pkl.
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from features.address_features import FEATURE_NAMES
from features.raw_edges import DEFAULT_DATA_DIR, load_elliptic_edges

pd.set_option('display.width', 250)
pd.set_option('display.max_columns', 20)
OUT = r'D:\BitcoinAML_SGNN\tools\task04\out'
which = sys.argv[1] if len(sys.argv) > 1 else 'fees_as_share_total'
e = load_elliptic_edges()
wf = pd.read_csv(os.path.join(DEFAULT_DATA_DIR, 'wallets_features.csv')).drop_duplicates('address').set_index('address')
b = pd.read_pickle(os.path.join(OUT, 'built_full_history.pkl')).reindex(wf.index)
x, y = b[which].values, wf[which].values
bad = np.abs(x - y) > 1e-6 * np.abs(y) + 1e-12
print(which, 'mismatches', bad.sum())
ba = wf.index[bad]
# properties of the transactions of mismatching vs matching addresses
txa = e.groupby('address').agg(n_tx=('txId', 'nunique'), max_n_in=('tx_n_in', 'max'), max_n_out=('tx_n_out', 'max'),
                              min_out_other=('tx_out_other_btc', 'min'), max_out_other=('tx_out_other_btc', 'max'))
txa['has_other_out'] = txa.max_out_other.abs() > 1e-12
print('mismatching addresses:\n', txa.reindex(ba).describe().to_string())
print('share with outputs outside Elliptic++ in one of its txs: mismatch', txa.reindex(ba).has_other_out.mean(),
      'all', txa.has_other_out.mean())
ratio = pd.Series(x[bad] / y[bad], index=ba)
print('built / elliptic ratio quantiles', ratio.quantile([0, .1, .25, .5, .75, .9, 1]).to_dict())
for a in ba[:4]:
    print('\n#####', a, 'built', b.at[a, which], 'elliptic', wf.at[a, which])
    print(e[e.address == a].to_string())
    print(wf.loc[a, [c for c in FEATURE_NAMES if c.startswith('fees')]].to_string())

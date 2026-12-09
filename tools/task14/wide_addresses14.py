# -*- coding: utf-8 -*-
# Task 14, additional numbers: new addresses of the successful earlier attacks (saved attack files that have them), on the subset. Log only.
import glob, json, sys
sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task14')
from t14 import SUBSET
import pandas as pd
s = pd.read_csv(SUBSET)
S = set(s.tree_index)
for f in glob.glob(r'D:\BitcoinAML_SGNN\data\v14\**\attacks.csv', recursive=True):
    a = pd.read_csv(f)
    if 'score_min' not in a or 'new_addresses' not in a: continue
    a = a[a.tree_index.isin(S)]
    a['na'] = a.new_addresses.map(lambda x: len(json.loads(x)))
    for c, t in (('0.5%', .7534503936767579), ('1%', .6198194026947023), ('2%', .4079724550247193)):
        fl = set(s.tree_index[s[f'flagged_{c}']])
        e = a[(a.score_min < t) & a.tree_index.isin(fl)]
        print(f, c, 'rows', len(a), 'evaded', len(e), 'with at most 10 new addresses', int((e.na <= 10).sum()), 'mean', e.na.mean(), 'median', e.na.median(), '| queries mean', a[a.tree_index.isin(fl)].get('queries', pd.Series(dtype=float)).mean())

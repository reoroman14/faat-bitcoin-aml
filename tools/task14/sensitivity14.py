# -*- coding: utf-8 -*-
# Task 14, additional numbers for the report (no new attack): (1) recall after attack if only new-attack successes with at most 10 new
# addresses in total count (the strict reading of "numbers of new addresses (within K)"; the saved lowest-score states only, so a lower
# limit for such attacks); (2) flagged illicit test rows and sampled rows per step; (3) queries of the wide beam (task 13) on the subset.
# (4) the number of new addresses of the earlier wide-beam successes. Output: log only (logs\task14_sensitivity.log).
import json
import os
import sys
sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task14')
from t14 import LV, LVTXT, SUBSET, TARGET, V14, V15  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from final.evalcommon import Data, recall_after  # noqa: E402

d = Data()
s = pd.read_csv(SUBSET).set_index('tree_index', drop=False)
s.index.name = None
R = pd.read_csv(os.path.join(V15, 'adaptive_attacks_rows.csv'))
v = R[R.model == TARGET]
OLD = ('S1', 'S2', 'S3', 'S4 Q=1000', 'S4 Q=5000', 'wide beam')


def rec(ev, t):
    x = s[['step', 'address', 'tree_index']].copy()
    x['score_clean'] = s.score_clean
    x['c'] = np.where(x.tree_index.isin(ev), -np.inf, np.inf)
    return recall_after(d, d.test_score(TARGET), x, 'c', t)[1]


for lv in LV:
    c, t = LVTXT[lv], d.thr[(TARGET, lv)]
    old = set().union(*[set(s.index[s[f'{o}_{c}']]) for o in OLD])
    e = v[v[f'evaded_{c}']]
    few = e[e.new_addresses <= 10]
    print(c, 'successes with at most 10 new addresses:', few.groupby('attack').size().to_dict(), 'of', e.groupby('attack').size().to_dict())
    for n in (None, *v.attack.unique()):
        x = few if n is None else few[few.attack == n]
        new = set(x.tree_index)
        print('   ', n or 'all new', len(new), 'alone recall', round(rec(new, t), 4), '| with the earlier attacks', len(old | new), round(rec(old | new, t), 4))
    print('    part 2 + earlier', round(rec(old | set(e[e.attack.str.startswith("part 2")].tree_index), t), 4),
          'part 1 + earlier', round(rec(old | set(e[e.attack.str.startswith("part 1")].tree_index), t), 4))
t = d.thr[(TARGET, [x for x in LV if LVTXT[x] == '1%'][0])]
ill = d.y == 1
fl = (d.test_score(TARGET) >= t) & ill
ev = set(v[v['evaded_1%']].tree_index) | set().union(*[set(s.index[s[f'{o}_1%']]) for o in OLD])
q = s[s['flagged_1%']]
out = pd.DataFrame({'illicit': pd.Series(d.step[ill]).value_counts(), 'flagged_1%': pd.Series(d.step[fl]).value_counts(),
                    'sampled': q.step.value_counts(), 'evaded': q[q.index.isin(ev)].step.value_counts()}).sort_index().fillna(0)
out['part_of_recall_before'] = out['flagged_1%'] / ill.sum()
ov = out.evaded.sum() / out.sampled.sum()
out['part_of_recall_after'] = out.part_of_recall_before * (1 - np.where(out.sampled > 0, out.evaded / out.sampled.replace(0, np.nan), ov))
print(out.round(4).to_string())
print(out.sum().round(4).to_string())
w = pd.read_csv(os.path.join(V14, 'strong_attacks_rows.csv'))
print(w.columns.tolist())
w = w[(w.model == TARGET) & w.tree_index.isin(s.index)]
print(w.head(3).to_string())
for k in ('attack',):
    num = [x for x in ('queries', 'queries_or_decisions', 'n_queries') if x in w]
    print(w.groupby(k)[num].mean() if num else 'no query column')

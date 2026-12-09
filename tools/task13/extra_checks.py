# -*- coding: utf-8 -*-
# Task 13: (a) the cluster bootstrap of part 1 written again without the task-9 code (group totals per step, another random stream);
# (b) stop reasons and depths of the wide beam; (c) how the evaded rows spread over the groups of linked addresses; (d) the S4 curve.
import json
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task13')
sys.path.insert(1, r'D:\BitcoinAML_SGNN\tools\task09')
from t13 import ATTACKS, LV, MODELS, ROBUST, V14  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from bootstrap_cluster import clusters  # noqa: E402
from final.evalcommon import Data  # noqa: E402

d = Data()
z = np.load(os.path.join(ROBUST, 'eval', 'base_scores.npz'), allow_pickle=True)
tree = d.tree_index[d.test]
cl = clusters(d.step, z['address'][d.test])
ill = d.y == 1
fp = pd.read_csv(os.path.join(V14, 'full_population_attacks.csv'))
base = pd.DataFrame({'step': d.step, 'cl': cl, 'ill': ill.astype(int), 'tree_index': tree})
for lv in LV:
    for lab in MODELS:
        t = d.thr[(lab, lv)]
        q = fp[fp.label == lab].groupby('tree_index').agg(c=('score_clean', 'first'), m=('score_min', 'min'))
        base[lab] = base.tree_index.isin(q.index[(q.c >= t) & (q.m >= t)]).astype(int)
        base['ev_' + lab] = base.tree_index.isin(q.index[(q.c >= t) & (q.m < t)]).astype(int)
    g = base.groupby(['step', 'cl']).agg(i=('ill', 'sum'), a=('V2_r2 alone', 'sum'), b=('CS-XGB', 'sum')).reset_index()
    rng = np.random.default_rng(7)
    tot = np.zeros((10000, 3))
    for s, h in g.groupby('step'):
        tot += rng.multinomial(len(h), np.full(len(h), 1 / len(h)), size=10000) @ h[['i', 'a', 'b']].values
    a, b = tot[:, 1] / tot[:, 0], tot[:, 2] / tot[:, 0]
    print('(a)', lv, 'V2_r2', np.percentile(a, [2.5, 97.5]).round(3), 'CS-XGB', np.percentile(b, [2.5, 97.5]).round(3), 'difference',
          np.percentile(a - b, [2.5, 97.5]).round(3))
    e = base[base['ev_V2_r2 alone'] == 1].groupby('cl').size().sort_values(ascending=False)
    f = base[(base['ev_V2_r2 alone'] == 1) | (base['V2_r2 alone'] == 1)].groupby('cl').size()
    print('(c)', lv, 'V2_r2 evaded rows', e.sum(), 'in', len(e), 'groups; largest groups', e.head(5).tolist(), '; flagged rows in', len(f),
          'groups; largest', f.sort_values(ascending=False).head(5).tolist())
for lab, (sh, _) in MODELS.items():
    for run in (f'full_{sh}_S2', f'wide_{sh}'):
        a = pd.read_csv(os.path.join(ATTACKS, run, 'attacks.csv'))
        dep = [len(json.loads(x)['history']) for x in open(os.path.join(ATTACKS, run, 'history.jsonl'), encoding='utf-8')]
        print('(b)', run, a.stop.value_counts().to_dict(), 'depths searched: mean', round(np.mean(dep), 1), 'max', max(dep), '; params',
              a.search_params.unique().tolist())
s = pd.read_csv(os.path.join(ATTACKS, 's4_v2r2_K10', 'attacks.csv'))
for lv in LV:
    x = s[(s.level == lv) & s.success]
    print('(d)', lv, {Q: int((x.queries <= Q).sum()) for Q in (200, 500, 1000, 2000, 3000, 4000, 5000)})

# -*- coding: utf-8 -*-
# Task 10, step 2: tree-to-tree transfer of the saved greedy attacks (no new attack).
# Sources: every successful attack on RF, XGBoost and CS-XGB at K = 2, 5, 10 with D1 donors (task 6,
#   data\attacks_task06\trees_D1) and, for comparison, with the label-aware donors D0 (task 5, data\attacks\main_all).
# Targets: the two other tree models, V2_r2 alone and, for D1, RSE main (its scores of the same attacks were saved in task 7,
#   data\rse\transfer\per_attack.csv: every attack alone on its rebuilt step graph, corrected SGNN scorer).
# The tree scores use the saved final rows of the attacked address and of every new attacker address (rows.npz, role >= 0);
# an attack evades a target at threshold t if the highest of these scores is below t. Thresholds: the target's own one and
# its 1% validation FPR level (0.5% and 2% are written too).
#   share_evade          share of all successful source attacks that evade the target
#   share_evade_flagged  the same among the attacks whose clean row the target flags at t
#   recall_after         target recall on all illicit P2 test rows after removing the flagged rows that are evaded
# Output: data\review\eval\step2_transfer.csv (refuses to overwrite).
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from review.common import EVAL, ROOT, RSE_DATA, TASK06, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RUNS = {'D1': os.path.join(TASK06, 'trees_D1'), 'D0': os.path.join(ROOT, 'data', 'attacks', 'main_all')}
NAME = {'RF': 'RF', 'XGB': 'XGBoost', 'CS-XGB': 'CS-XGB'}


def main():
    out = os.path.join(EVAL, 'step2_transfer.csv')
    refuse_if_exists(out)
    from attack.models import load_models
    from final.evalcommon import LEVELS, Data
    from rse.views import load_booster
    d = Data()
    tm = load_models(n_jobs=16)
    b = load_booster(os.path.join(RSE_DATA, 'models', 'V2_r2.json'), 16)
    score = {'RF': tm['RF'].score, 'XGBoost': tm['XGB'].score, 'CS-XGB': tm['CS-XGB'].score,
             'V2_r2 alone': lambda X: b.inplace_predict(np.asarray(X, dtype=np.float64)).astype(np.float64)}
    clean = {m: pd.Series(d.scores[m], index=d.tree_index) for m in list(score) + ['RSE main']}
    n_ill = int((d.y == 1).sum())
    per = pd.read_csv(os.path.join(RSE_DATA, 'transfer', 'per_attack.csv'))
    per = per[per.source_run == 'trees_D1'].set_index('attack_id')
    rows = []
    for donor, run in RUNS.items():
        a = pd.read_csv(os.path.join(run, 'attacks.csv'))
        a = a[a.success].set_index('attack_id')
        z = np.load(os.path.join(run, 'rows.npz'))
        m = (z['role'] >= 0) & np.isin(z['attack_id'], a.index.values)
        ids, X = z['attack_id'][m], z['X'][m]
        mx = pd.DataFrame({t: score[t](X) for t in score}).groupby(ids).max()
        # check: the source model's own decision is reproduced on the saved rows
        for src, g in a.groupby('model'):
            x = mx.loc[g.index, NAME[src]]
            assert (x < g.threshold).all(), src
            assert np.allclose(x, g.score_final_max, atol=1e-6)
        if donor == 'D1':
            mx['RSE main'] = per.RSE_r2_max.reindex(mx.index)
            assert mx['RSE main'].notna().all()
        print(donor, len(a), 'successful attacks; source decisions reproduced', flush=True)
        for (src, K), g in a.groupby(['model', 'K']):
            for t in mx.columns:
                if t == NAME[src]:
                    continue
                s, c = mx.loc[g.index, t], clean[t].loc[g.tree_index.values].values
                for lv in LEVELS:
                    th = d.thr[(t, lv)]
                    ev, fl = (s < th).values, c >= th
                    rec = int(((d.test_score(t) >= th) & (d.y == 1)).sum())
                    rows.append({'donor': donor, 'source': NAME[src], 'K': K, 'target': t, 'level': lv, 'threshold': th,
                                 'replayed': len(g), 'evade': int(ev.sum()), 'share_evade': ev.mean(),
                                 'flagged_clean': int(fl.sum()),
                                 'share_evade_flagged': ev[fl].mean() if fl.any() else np.nan,
                                 'recall_before': rec / n_ill, 'recall_after': (rec - (ev & fl).sum()) / n_ill})
    r = pd.DataFrame(rows)
    r.to_csv(out, index=False)
    q = r[r.level.isin(['own', 'fpr0.01'])]
    print(q.pivot_table(index=['donor', 'K', 'source'], columns=['level', 'target'], values='share_evade').round(4).to_string())


if __name__ == '__main__':
    main()

# -*- coding: utf-8 -*-
# Task 15, step 7: every successful task-14 attack on V2_r2 alone (parts 1-3, data\v15\adaptive_attacks_rows.csv) rebuilt from its saved
# operation list (starting state from the store, ops14.apply_op), feature rows recomputed, scored by V2_x4. "Still evades" at a level: the
# attacked address and every new address are below V2_x4's threshold of that level. The rows must equal the saved rows of the attack.
# Output: data\v16\transfer.csv, transfer_rows.csv. Refuses to overwrite.
import json
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task15')
from t15 import LV, LVTXT, V15, V16, booster, refuse_if_exists, thresholds  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def main():
    outs = [os.path.join(V16, 'transfer.csv'), os.path.join(V16, 'transfer_rows.csv')]
    refuse_if_exists(*outs)
    import store
    from attack2.rebuild2 import rebuild_rows
    from ops14 import apply_op
    G = store.load()
    R = pd.read_csv(os.path.join(V15, 'adaptive_attacks_rows.csv'))
    R = R[(R.model == 'V2_r2 alone') & R.operation_list.notna()]
    b4, b2 = booster('v2x4', 4), booster('v2r2', 4)
    th = thresholds('v2x4')
    Z = {r: np.load(os.path.join(V15, 'attacks', r, 'rows.npz')) for r in R.run.unique()}
    rec = []
    for r in R.itertuples():
        s0 = st = store.state(r.tree_index, G)
        for o in json.loads(r.operation_list):
            st = apply_op(st, G.fees, o)
        X = rebuild_rows(G, [(st, st.attackers)])
        z = Z[r.run]
        saved = z['X'][(z['attack_id'] == r.attack_id) & (z['role'] >= 0)]
        assert X.shape == saved.shape and np.allclose(X, saved, rtol=1e-9, atol=1e-9)
        assert abs(b2.inplace_predict(X).astype(float).max() - r.score_min) < 1e-6
        x0 = rebuild_rows(G, [(s0, [s0.a])])
        s = b4.inplace_predict(X).astype(np.float64)
        k = {'attack': r.attack, 'tree_index': r.tree_index, 'step': r.step, 'group': r.group, 'score_min_v2r2': r.score_min,
             'clean_score_v2x4': float(b4.inplace_predict(x0)[0]), 'score_after_v2x4': float(s.max()), 'score_attacked_address_v2x4': float(s[0])}
        for lv in LV:
            c = LVTXT[lv]
            k[f'evaded_v2r2_{c}'] = bool(R.loc[r.Index, f'evaded_{c}'])
            k[f'flagged_clean_v2x4_{c}'] = k['clean_score_v2x4'] >= th[lv]
            k[f'evades_v2x4_{c}'] = k['score_after_v2x4'] < th[lv]
        rec.append(k)
    d = pd.DataFrame(rec)
    out = []
    for n, g in list(d.groupby('attack')) + [('all three', d)]:
        for lv in LV:
            c = LVTXT[lv]
            q = g[g[f'evaded_v2r2_{c}']]
            f = q[q[f'flagged_clean_v2x4_{c}']]
            out.append({'attack': n, 'level': c, 'successful_on_V2_r2': len(q), 'still_evade_V2_x4': int(q[f'evades_v2x4_{c}'].sum()),
                        'share_still_evading': q[f'evades_v2x4_{c}'].mean(), 'clean_row_flagged_by_V2_x4': len(f),
                        'of_these_still_evading': int(f[f'evades_v2x4_{c}'].sum()), 'share_of_these': f[f'evades_v2x4_{c}'].mean(),
                        'distinct_rows': q.tree_index.nunique(), 'distinct_rows_still_evading': q[q[f'evades_v2x4_{c}']].tree_index.nunique()})
    d.to_csv(outs[1], index=False)
    pd.DataFrame(out).to_csv(outs[0], index=False)
    pd.set_option('display.width', 250, 'display.max_columns', 40)
    print(len(d), 'attacks rebuilt; all feature rows equal the saved ones')
    print(pd.DataFrame(out).round(4).to_string())


if __name__ == '__main__':
    main()

# -*- coding: utf-8 -*-
# Task 20, diagnostic for parts B and D: clean recall of every model on the illicit test rows (P2 steps 35-49, P3 steps 25-34) and on the
# illicit validation rows (P2 31-34, P3 21-24), split by the four row groups of task 19 part 3 (tools\task19\p3.natural_groups, imported:
# all rows, two transactions only, one transaction with 3+ outputs, at least one output to a new address). It shows which illicit patterns
# balanced FAAT stops flagging. Thresholds: validation FPR 0.5%, 1%, 2%.
# Output: data\v20\diag_recall_groups.csv. Refuses to overwrite.
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task20')
from ev20 import P2_MODELS, P3_MODELS, base, model_scores  # noqa: E402
from t20 import LV, LVTXT, ROOT, V20, refuse_if_exists, thresholds  # noqa: E402

sys.path.insert(1, os.path.join(ROOT, 'tools', 'task19'))
import pandas as pd  # noqa: E402


def main():
    out = os.path.join(V20, 'diag_recall_groups.csv')
    refuse_if_exists(out)
    from p3 import natural_groups
    c = base()
    rec = []
    for split, models, rows in (('P2', P2_MODELS, {'validation': (31, 34), 'test': (35, 49)}),
                                ('P3', P3_MODELS, {'validation': (21, 24), 'test': (25, 34)})):
        for part, (lo, hi) in rows.items():
            m = (c['step'] >= lo) & (c['step'] <= hi) & (c['y'] == 1)
            G = natural_groups(c, m)
            for k in models:
                if split == 'P2' and k not in ('csxgb', 'v2r2', 'solo_r2_s1', 'bal_r2_s1'):
                    continue
                s = model_scores(k)[m]
                th = thresholds(k)
                for g, gm in G.items():
                    for lv in LV:
                        rec.append({'split': split, 'rows': part, 'group': g, 'model': models[k][0], 'model_key': k, 'level': LVTXT[lv],
                                    'illicit_rows': int(gm.sum()), 'recall': float((s[gm] >= th[lv]).mean()) if gm.any() else float('nan')})
    d = pd.DataFrame(rec)
    d.to_csv(out, index=False)
    pd.set_option('display.width', 250)
    print(d[d.level == '1%'].pivot_table(index=['split', 'rows', 'group', 'illicit_rows'], columns='model_key', values='recall').round(3).to_string())


if __name__ == '__main__':
    main()

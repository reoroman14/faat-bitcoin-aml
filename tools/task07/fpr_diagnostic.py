# -*- coding: utf-8 -*-
# Task 7: diagnostic of the clean false positives (P2 test, licit rows only, no fitting or tuning): false-positive rate
# of RSE (main), the clean RSE, V2 after round 2, V2 clean (= CS-XGB) and SGNN, split by the address's activity -
# total_txs (causal feature 5) and num_timesteps_appeared_in (causal feature 8) - and the share of each model's false
# positives that fall in the low-activity groups. Augmentation labels every new attacker address (1-2 transactions,
# one time step) illicit; this shows whether the clean cost lands on licit look-alikes.
# Output: data\rse\eval\fpr_by_activity.csv (refuses to overwrite).
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from rse.common import RSE_DATA, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = os.path.join(RSE_DATA, 'eval', 'fpr_by_activity.csv')


def main():
    main_name = sys.argv[1]
    refuse_if_exists(OUT)
    from rse.rows import base, score_rows
    c = base()
    lic = (c['split'] == 'test') & (c['y'] == 0)
    X = c['X']
    tx = X[:, 5]
    ts = X[:, 8]
    groups = {'all licit': np.ones(len(tx), bool),
              'total_txs = 1': tx == 1, 'total_txs = 2': tx == 2, 'total_txs 3-5': (tx >= 3) & (tx <= 5),
              'total_txs > 5': tx > 5,
              'one time step': ts == 1, 'several time steps': ts > 1}
    rows = []
    for label, spec in (('RSE (main)', f'rse:{main_name}'), ('RSE clean (no augmentation)', 'rse:RSE_clean'),
                        ('V2 after round 2', 'v2:V2_r2.json'), ('V2 clean (= CS-XGB)', 'v2:V2_r0.json'),
                        ('SGNN', 'sgnn')):
        s, thr = score_rows(spec, c)
        fp = lic & (s >= thr)
        for g, m in groups.items():
            n = int((lic & m).sum())
            rows.append({'model': label, 'group': g, 'licit_rows': n, 'false_positives': int((fp & m).sum()),
                         'FPR': float((fp & m).sum() / n) if n else np.nan,
                         'share_of_model_FP': float((fp & m).sum() / max(fp.sum(), 1))})
    d = pd.DataFrame(rows)
    d.to_csv(OUT, index=False)
    pd.set_option('display.width', 200)
    print(d.to_string(index=False))


if __name__ == '__main__':
    main()

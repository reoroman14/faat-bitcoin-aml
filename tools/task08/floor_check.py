# Task 8: check that the floor stop of S2 / S3 does not change any decision.
# For the 12 tree runs that were first run with full score minimisation (moved to data\robust\attacks_fullmin) and then
# re-run with the floor stop (data\robust\attacks), compare per row the decision "lowest max score < t" at the model's
# own threshold and at the three equal-FPR thresholds, and report the lowest score and the fee of successful attacks
# in both versions.
# Output: data\robust\eval\floor_check.csv (refuses to run if it exists).
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
from robust.common import EVAL, ROBUST, SHORT, refuse_if_exists  # noqa: E402

OUT = os.path.join(EVAL, 'floor_check.csv')


def main():
    refuse_if_exists(OUT)
    thr = pd.read_csv(os.path.join(EVAL, 'thresholds.csv'))
    inv = {v: k for k, v in SHORT.items()}
    full_dir = os.path.join(ROBUST, 'attacks_fullmin')
    rows = []
    for run in sorted(os.listdir(full_dir)):
        short, strategy, k = run.split('_')
        model = inv[short]
        a = pd.read_csv(os.path.join(full_dir, run, 'attacks.csv'))
        b = pd.read_csv(os.path.join(ROBUST, 'attacks', run, 'attacks.csv'))
        m = a.merge(b, on=['step', 'address'], suffixes=('_full', '_floor'))
        t_model = thr[thr.model == model].set_index('level').threshold
        rec = {'run': run, 'model': model, 'strategy': strategy, 'K': int(k[1:]), 'rows': len(m),
               'rows_matched': len(m) == len(a) == len(b)}
        diffs = 0
        for level, t in t_model.items():
            d = int(((m.score_min_full < t) != (m.score_min_floor < t)).sum())
            rec[f'decision_diff_{level}'] = d
            diffs += d
        rec['decision_diff_total'] = diffs
        own = t_model['own']
        rec['success_own_full'] = float((m.score_min_full < own).mean())
        rec['success_own_floor'] = float((m.score_min_floor < own).mean())
        rec['median_lowest_full'] = float(m.score_min_full.median())
        rec['median_lowest_floor'] = float(m.score_min_floor.median())
        s = m[(m.score_min_full < own) & (m.score_min_floor < own)]
        rec['mean_fee_success_full_sat'] = float(s.extra_fee_sat_full.mean()) if len(s) else np.nan
        rec['mean_fee_success_floor_sat'] = float(s.extra_fee_sat_floor.mean()) if len(s) else np.nan
        rec['mean_new_tx_success_full'] = float(s.n_new_tx_full.mean()) if len(s) else np.nan
        rec['mean_new_tx_success_floor'] = float(s.n_new_tx_floor.mean()) if len(s) else np.nan
        rows.append(rec)
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    pd.set_option('display.width', 250)
    print(out.to_string(index=False))
    print('total decision differences:', int(out.decision_diff_total.sum()))


if __name__ == '__main__':
    main()

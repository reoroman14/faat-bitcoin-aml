# Task 8, step 2 supplement: operation usage of successful attacks (own threshold) per step group (all, 35-42,
# 43-49), with the same definition as op_usage.csv of analyse.py (share of successful attacks whose applied changes
# include the operation; in brackets in the report: share of all attacks). Rows flagged at the own threshold only.
# Output: data\robust\eval\op_usage_groups.csv (refuses to run if it exists).
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
from robust.common import ATTACKS, EVAL, SHORT, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = os.path.join(EVAL, 'op_usage_groups.csv')
GROUPS = {'all': (35, 49), 'steps_35_42': (35, 42), 'steps_43_49': (43, 49)}
PLAN = {10: list(SHORT), 5: ['RSE main', 'V2_r2 alone', 'SGNN', 'CS-XGB']}
OPS = ('A1', 'A2', 'A3', 'A4', 'A5', 'A6')


def main():
    refuse_if_exists(OUT)
    out = []
    for K, models in PLAN.items():
        for label in models:
            for S in ('S1', 'S2', 'S3'):
                a = pd.read_csv(os.path.join(ATTACKS, f'{SHORT[label]}_{S}_K{K}', 'attacks.csv'))
                a = a[a.flag_own]
                used = a.ops.map(lambda v: {o['op'] for o in json.loads(v)})
                for g, (lo, hi) in GROUPS.items():
                    m = (a.step >= lo) & (a.step <= hi)
                    ok = m & a.success
                    rec = {'model': label, 'K': K, 'strategy': S, 'group': g, 'attacked': int(m.sum()),
                           'n_success': int(ok.sum())}
                    for op in OPS:
                        has = used.map(lambda x, op=op: op in x)
                        rec[op] = float(has[ok].mean()) if ok.any() else np.nan
                        rec[op + '_all_attacks'] = float(has[m].mean()) if m.any() else np.nan
                    out.append(rec)
    df = pd.DataFrame(out)
    df.to_csv(OUT, index=False)
    pd.set_option('display.width', 250)
    print(df[df.strategy == 'S2'][['model', 'K', 'group', 'attacked', 'n_success'] + list(OPS)].round(2)
          .to_string(index=False))


if __name__ == '__main__':
    main()

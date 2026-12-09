# -*- coding: utf-8 -*-
# Task 10: own and equal-FPR thresholds (validation only, rule of tools\task08\thresholds.fpr_threshold, imported) and scores
# of every labelled P2 row of new models.
# Usage: python thresholds.py <part> <label=short=spec> [<label=short=spec> ...]
# Outputs: data\review\eval\thresholds_<part>.csv, base_scores_<part>.npz (refuses to overwrite).
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from review.common import EVAL, FPR_LEVELS, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import importlib.util  # noqa: E402

_s = importlib.util.spec_from_file_location("t8thr", r"D:\BitcoinAML_SGNN\tools\task08\thresholds.py")
_m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(_m)
fpr_threshold = _m.fpr_threshold


def main():
    part = sys.argv[1]
    csv, npz = os.path.join(EVAL, f'thresholds_{part}.csv'), os.path.join(EVAL, f'base_scores_{part}.npz')
    refuse_if_exists(csv, npz)
    from review.models import score_rows
    from rse.rows import base
    c = base()
    val, test = c['split'] == 'val', c['split'] == 'test'
    y = c['y'].astype(int)
    rows, scores = [], {}
    for x in sys.argv[2:]:
        label, short, spec = x.split('=')
        sc, thr = score_rows(spec, c)
        scores[short] = sc
        lic = sc[val & (y == 0)]
        for name, t in [('own', float(thr))] + [(f'fpr{lv}', fpr_threshold(lic, lv)) for lv in FPR_LEVELS]:
            rows.append({'model': label, 'short': short, 'spec': spec, 'level': name, 'threshold': t,
                         'val_FPR': float((lic >= t).mean()), 'val_recall': float((sc[val & (y == 1)] >= t).mean()),
                         'test_FPR': float((sc[test & (y == 0)] >= t).mean()),
                         'test_recall': float((sc[test & (y == 1)] >= t).mean())})
    d = pd.DataFrame(rows)
    d.to_csv(csv, index=False)
    np.savez_compressed(npz, tree_index=c['tree_index'], **scores)
    print(d.to_string(index=False))


if __name__ == '__main__':
    main()

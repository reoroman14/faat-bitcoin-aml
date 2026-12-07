# -*- coding: utf-8 -*-
# Task 8, step 3 (thresholds, validation only): for each compared model, its own threshold and three thresholds
# chosen on the CLEAN validation rows (P2 steps 31-34) that give a licit false-positive rate of 0.5%, 1% and 2% on
# validation. Rule: t = the smallest threshold whose validation licit FPR (share of licit validation rows with
# score >= t) is <= the target level; i.e. the next float above the (k+1)-th largest licit validation score,
# k = floor(level x licit rows). No test row is used to choose anything.
# Also saves the scores of every labelled P2 row for every model (used by the later steps).
# Outputs: data\robust\eval\thresholds.csv, data\robust\eval\base_scores.npz (refuses to overwrite).
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from robust.common import EVAL, FPR_LEVELS, MODEL_SPECS, SHORT, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def fpr_threshold(licit_scores, level):
    s = np.sort(np.asarray(licit_scores, dtype=np.float64))[::-1]
    k = int(np.floor(level * len(s)))
    return float(np.nextafter(s[k], np.inf))


def main():
    out_csv = os.path.join(EVAL, 'thresholds.csv')
    out_npz = os.path.join(EVAL, 'base_scores.npz')
    refuse_if_exists(out_csv, out_npz)
    os.makedirs(EVAL, exist_ok=True)
    from rse.rows import base
    from robust.models import score_rows
    c = base()
    val, test = c['split'] == 'val', c['split'] == 'test'
    y = c['y'].astype(int)
    rows, scores = [], {}
    for label, spec in MODEL_SPECS.items():
        sc, thr = score_rows(spec, c)
        scores[SHORT[label]] = sc
        lic_v = sc[val & (y == 0)]
        lv = [('own', float(thr))] + [(f'fpr{lvl}', fpr_threshold(lic_v, lvl)) for lvl in FPR_LEVELS]
        for name, t in lv:
            rows.append({'model': label, 'spec': spec, 'level': name, 'threshold': t,
                         'val_FPR': float((lic_v >= t).mean()),
                         'val_recall': float((sc[val & (y == 1)] >= t).mean()),
                         'test_FPR': float((sc[test & (y == 0)] >= t).mean()),
                         'test_recall': float((sc[test & (y == 1)] >= t).mean())})
        print(pd.DataFrame(rows[-4:]).to_string(index=False), flush=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    np.savez_compressed(out_npz, step=c['step'], address=c['address'], split=c['split'], y=c['y'],
                        tree_index=c['tree_index'], **scores)


if __name__ == '__main__':
    main()

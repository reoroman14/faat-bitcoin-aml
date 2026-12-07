# -*- coding: utf-8 -*-
# Task 7, step 3 (and the clean part of step 6): clean evaluation on the P2 test rows (steps 35-49): illicit
# precision, recall, F1, AUPRC and the false-positive rate on licit test rows, for all test rows and for steps 35-42
# and 43-49, at every model's own threshold (all thresholds were set on validation data only).
# Models: RSE (main) and its XGBoost-meta variant, the round-1 RSE, the clean RSE (no augmentation) and its XGBoost-
# meta variant, the ablations without V1 / V2 / V3, the OR rule, SGNN, RF, XGBoost, cost-sensitive XGBoost, and the
# single views V2 (clean and augmented) for reference.
# Usage: python eval_clean.py <main RSE name, e.g. RSE_r2>; output data\rse\eval\clean_metrics.csv (refuses to
# overwrite).
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from rse.common import RSE_DATA, refuse_if_exists  # noqa: E402

import pandas as pd  # noqa: E402

OUT = os.path.join(RSE_DATA, 'eval', 'clean_metrics.csv')


def main():
    main_name = sys.argv[1]
    r = main_name.split('_r')[-1]
    refuse_if_exists(OUT)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    from rse.rows import base, score_rows
    from rse.analysis import clean_metrics, GROUPS
    c = base()
    test = c['split'] == 'test'
    specs = [('RSE (main)', f'rse:{main_name}'), ('RSE (main), XGBoost meta', f'rse:{main_name}_xgbmeta'),
             ('RSE after round 1', 'rse:RSE_r1'), ('RSE clean (no augmentation)', 'rse:RSE_clean'),
             ('RSE clean, XGBoost meta', 'rse:RSE_clean_xgbmeta'),
             ('RSE without V1', f'rse:{main_name}_noV1'), ('RSE without V2', f'rse:{main_name}_noV2'),
             ('RSE without V3', f'rse:{main_name}_noV3'), ('OR rule (SGNN | RF | CS-XGB)', 'or'),
             ('SGNN', 'sgnn'), ('RF', 'RF'), ('XGBoost', 'XGB'), ('cost-sensitive XGBoost', 'CS-XGB'),
             ('V2 alone, clean (= CS-XGB)', 'v2:V2_r0.json'), (f'V2 alone, augmented round {r}', f'v2:V2_r{r}.json')]
    rows = []
    for label, spec in specs:
        s, thr = score_rows(spec, c)
        for g, (lo, hi) in GROUPS.items():
            m = test & (c['step'] >= lo) & (c['step'] <= hi)
            rec = {'model': label, 'spec': spec, 'threshold': thr, 'group': g}
            rec.update(clean_metrics(c['y'][m], s[m], thr))
            rows.append(rec)
        print(f'{label}: F1 {rows[-3]["F1"]:.4f} AUPRC {rows[-3]["AUPRC"]:.4f} FPR {rows[-3]["FPR_licit"]:.5f}',
              flush=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)


if __name__ == '__main__':
    main()

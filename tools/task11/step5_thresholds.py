# -*- coding: utf-8 -*-
# Task 11, step 5: recall before / after the strongest of S1-S3 and test FPR at the four saved thresholds, copied from
# data\review\eval\step5.csv (task 10). Output: data\v13\threshold_sensitivity.csv.
import os

from common import FINAL, MODELS, REVIEW_EVAL, ROBUST, out

import pandas as pd

path = out('threshold_sensitivity.csv')
s = pd.read_csv(os.path.join(REVIEW_EVAL, 'step5.csv'))
s = s[s.setting == 'best']
th = pd.concat([pd.read_csv(os.path.join(ROBUST, 'eval', 'thresholds.csv')),
                pd.read_csv(os.path.join(FINAL, 'eval', 'thresholds_sage.csv'))])[['model', 'level', 'val_FPR']]
s = s.merge(th, on=['model', 'level'], how='left', validate='1:1')
s['model'] = pd.Categorical(s.model, MODELS)
s['level'] = pd.Categorical(s.level, ['own', 'fpr0.005', 'fpr0.01', 'fpr0.02'])
s = s.sort_values(['model', 'level'])
s['recall_lost'] = s.recall_before - s.recall_after
s = s[['model', 'level', 'threshold', 'val_FPR', 'test_FPR', 'recall_before', 'recall_after', 'recall_lost', 'clean_F1',
       'attacked_rows']]
s['level'] = s.level.astype(str).replace({'fpr0.005': '0.5%', 'fpr0.01': '1%', 'fpr0.02': '2%'})
assert len(s) == 32 and s.notna().all().all()
s.to_csv(path, index=False)
print(s.round(4).to_string(index=False))

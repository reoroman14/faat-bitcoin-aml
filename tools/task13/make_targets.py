# -*- coding: utf-8 -*-
# Task 13: target files (data\v14\targets).
#   full_<short>.csv   part 1: every illicit P2 test row that the model flags at the lowest of its three equal-FPR thresholds
#   samp_<short>.csv   part 2: the rows of the task-8 sample of 500 that the model flags at that threshold (checked to be the
#                      saved task-8 target file)
#   pilot_full_<short>.csv, pilot_samp_<short>.csv   10 rows of each, RandomState(1); pilot_s4.csv: 10 rows of the 500-row sample
#                      that at least one of the two models flags
# Refuses to overwrite.
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task13')
from t13 import LV, MODELS, ROBUST, TARGETS, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from final.evalcommon import Data  # noqa: E402


def main():
    refuse_if_exists(TARGETS)
    os.makedirs(TARGETS)
    d = Data()
    z = np.load(os.path.join(ROBUST, 'eval', 'base_scores.npz'), allow_pickle=True)
    m = d.test & (d.y_all == 1)
    ill = pd.DataFrame({'step': z['step'][m].astype('int64'), 'address': z['address'][m], 'split': 'test',
                        'tree_index': z['tree_index'][m]})
    assert len(ill) == 5023 and not ill.duplicated(['step', 'address']).any() and ill.step.between(35, 49).all()

    def pick(df):
        return df.iloc[np.sort(np.random.RandomState(1).choice(len(df), 10, replace=False))]

    flagged = set()
    for lab, (sh, _) in MODELS.items():
        lo = min(d.thr[(lab, lv)] for lv in LV)
        sc = pd.Series(d.scores[lab], index=d.tree_index)
        f = ill.copy()
        f['score_clean'] = sc.loc[f.tree_index.values].values
        f = f[f.score_clean >= lo]
        f.to_csv(os.path.join(TARGETS, f'full_{sh}.csv'), index=False)
        pick(f).to_csv(os.path.join(TARGETS, f'pilot_full_{sh}.csv'), index=False)
        s = d.sample.copy()
        s['score_clean'] = sc.loc[s.tree_index.values].values
        s = s[s.score_clean >= lo]
        old = pd.read_csv(os.path.join(ROBUST, 'targets', f's_{lab.replace(" ", "_")}.csv'))
        assert list(old.tree_index) == list(s.tree_index)
        assert set(s.tree_index) <= set(f.tree_index)
        s.to_csv(os.path.join(TARGETS, f'samp_{sh}.csv'), index=False)
        pick(s).to_csv(os.path.join(TARGETS, f'pilot_samp_{sh}.csv'), index=False)
        flagged |= set(s.tree_index)
        print(f'{lab}: lowest threshold {lo:.6f}; {len(f)} of {len(ill)} illicit test rows; {len(s)} of the 500-row sample')
    q = d.sample[d.sample.tree_index.isin(flagged)]
    q.to_csv(os.path.join(TARGETS, 'samp_s4.csv'), index=False)
    pick(q).to_csv(os.path.join(TARGETS, 'pilot_s4.csv'), index=False)
    print(len(q), 'sampled rows flagged by at least one model (S4)')


if __name__ == '__main__':
    main()

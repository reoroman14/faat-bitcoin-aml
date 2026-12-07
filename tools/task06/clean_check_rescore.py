# -*- coding: utf-8 -*-
# Task 6, step 3/4: clean check of the per-step rescorer (src\attack2\sgnn_rescore). For each P2 test step it rebuilds
# the step's SGNN inputs from the cached per-step arrays (address order = SGNN order) and scores the step on its own,
# then compares prob_illicit of the labelled (test_mask) rows with the saved task-4 predictions
# (..._pred_val_loss_e10_test.csv) by (time_step, row). Also times the per-step rescore.
# Output: prints a summary; writes tools\task06\out\clean_check_rescore.csv (refuses to overwrite).
import os
import sys
import time

os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
os.environ.setdefault('SGNN_PROTOCOL', 'P2')
sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')

import numpy as np
import pandas as pd

from attack2.sgnn_rescore import load_model, score_base, SGNN_CAUSAL, SUB, STEM

OUT = r'D:\BitcoinAML_SGNN\tools\task06\out'
os.makedirs(OUT, exist_ok=True)
OUT_CSV = os.path.join(OUT, 'clean_check_rescore.csv')
if os.path.exists(OUT_CSV):
    sys.exit(f'refusing to run: {OUT_CSV} exists')
PRED = os.path.join(SGNN_CAUSAL, 'results', 'addr', 'SGNN_addr_att', 'results', SUB,
                    f'{STEM}_pred_val_loss_e10_test.csv')

model, device = load_model()
print(f'device {device}; loaded epoch-10 model', flush=True)
ref = pd.read_csv(PRED)
rows = []
times = []
for t in range(35, 50):
    t0 = time.time()
    b, prob = score_base(model, device, t)
    times.append(time.time() - t0)
    rrows = np.where(b.y != 3)[0]  # labelled = test_mask under P2 for a test step
    rows.append(pd.DataFrame({'time_step': t, 'row': rrows, 'y': (b.y[rrows] == 1).astype(int),
                              'prob_illicit': prob[rrows], 'pred': (prob[rrows] >= 0.5).astype(int)}))
mine = pd.concat(rows, ignore_index=True)
m = mine.merge(ref, on=['time_step', 'row'], suffixes=('_mine', '_ref'))
assert len(m) == len(ref) == len(mine), f'row mismatch: mine {len(mine)}, ref {len(ref)}, merged {len(m)}'
dprob = np.abs(m['prob_illicit_mine'].values - m['prob_illicit_ref'].values)
dpred = int((m['pred_mine'].values != m['pred_ref'].values).sum())
dy = int((m['y_mine'].values != m['y_ref'].values).sum())
print(f'rows compared {len(m)}')
print(f'max |prob diff| {dprob.max():.3e}, mean {dprob.mean():.3e}; rows>1e-6 {int((dprob>1e-6).sum())}')
print(f'prediction mismatches {dpred}; label mismatches {dy}')
print(f'per-step rescore time: mean {np.mean(times)*1000:.1f} ms, max {np.max(times)*1000:.1f} ms '
      f'(includes building the two graphs and one forward)')
m.to_csv(OUT_CSV, index=False)
ok = dprob.max() < 2e-6 and dpred == 0 and dy == 0
print(f'CLEAN CHECK (rescore from step inputs): {"PASS" if ok else "FAIL"} '
      f'(max {dprob.max():.2e}, decisions identical: {dpred == 0})', flush=True)

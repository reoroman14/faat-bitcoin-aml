# -*- coding: utf-8 -*-
# Task 3, step 1: prove that the P1 masks of SGNN_temporal are identical to the masks of the unchanged SGNN_work
# loader (all 49 time steps, address and transaction masks, labels), and compare the per-step counts with task 2.
import numpy as np
import pandas as pd

OUT = r'D:\BitcoinAML_SGNN\tools\task03\out'
work = np.load(OUT + r'\masks_SGNN_work_released.npz')
temp = np.load(OUT + r'\masks_SGNN_temporal_P1.npz')
ok = True
for key in sorted(work.files):
    same = work[key].shape == temp[key].shape and np.array_equal(work[key], temp[key])
    ok &= same
    print(f'{key:28s} shape {work[key].shape}  identical: {same}')
rows = []
for s in range(1, 50):
    w = work['address_step'] == s
    t = temp['address_step'] == s
    rows.append({'Time step': s,
                 'work_train': int(work['address_train_mask'][w].sum()), 'temporal_train': int(temp['address_train_mask'][t].sum()),
                 'work_test': int(work['address_test_mask'][w].sum()), 'temporal_test': int(temp['address_test_mask'][t].sum())})
df = pd.DataFrame(rows)
t2 = pd.read_csv(r'D:\BitcoinAML_SGNN\logs\task02_step4_per_step_counts.csv')
df['task2_train'] = t2['train_rows'].to_numpy()
df['task2_test'] = t2['test_rows'].to_numpy()
diff_steps = int(((df['work_train'] != df['temporal_train']) | (df['work_test'] != df['temporal_test'])
                  | (df['temporal_train'] != df['task2_train']) | (df['temporal_test'] != df['task2_test'])).sum())
print(df.to_string(index=False))
print(f'totals: SGNN_work train {df.work_train.sum()} test {df.work_test.sum()}; SGNN_temporal P1 train '
      f'{df.temporal_train.sum()} test {df.temporal_test.sum()}; task 2 train {df.task2_train.sum()} test {df.task2_test.sum()}')
print(f'time steps with any count difference: {diff_steps}')
print('ALL P1 MASKS IDENTICAL' if ok and diff_steps == 0 else 'P1 MASKS DIFFER')

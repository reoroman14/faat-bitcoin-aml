# -*- coding: utf-8 -*-
# Task 8, step 1: check of the score-minimising greedy (S1) against the saved threshold-stopping greedy runs of
# tasks 6/7, on 100 rows per model (stratified by step, numpy RandomState(1), from the K=10 attacks of the saved run).
#   python check_s1.py targets          -> data\robust\targets\check_<model>.csv
#   python check_s1.py compare          -> data\robust\eval\s1_check.csv, s1_check_rows.csv
# (after running tools\task08\run_attacks.py check_<model> <spec> S1 <targets> 10 <workers> for each model).
# Compared at the model's own threshold: success of S1 (lowest max score < threshold) vs the saved success; S1 must
# give the same or higher success. Also: for attacks the saved run stopped without success, S1 follows the same path
# and must end with the same max score (identical decisions expected up to ~1e-6 GPU noise in SGNN).
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from robust.common import ATTACKS, EVAL, ROOT, TARGETS, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SAVED = {
    # label: (saved run folder, model name in its attacks.csv, task-8 spec)
    'RSE main': (os.path.join(ROOT, 'data', 'rse', 'attacks', 'test_rse_main'), 'RSE_r2', 'rse:RSE_r2'),
    'RSE clean': (os.path.join(ROOT, 'data', 'rse', 'attacks', 'abl_clean'), 'RSE_clean', 'rse:RSE_clean'),
    'SGNN': (os.path.join(ROOT, 'data', 'rse', 'attacks', 'test_sgnn_fixed'), 'SGNN', 'sgnn'),
    'CS-XGB': (os.path.join(ROOT, 'data', 'attacks_task06', 'trees_D1'), 'CS-XGB', 'v2:V2_r0.json'),
    'XGBoost': (os.path.join(ROOT, 'data', 'attacks_task06', 'trees_D1'), 'XGB', 'tree:XGB'),
    'RF': (os.path.join(ROOT, 'data', 'attacks_task06', 'trees_D1'), 'RF', 'tree:RF'),
}


def short(label):
    return label.replace(' ', '_')


def saved_k10(label):
    d, name, _ = SAVED[label]
    a = pd.read_csv(os.path.join(d, 'attacks.csv'))
    return a[(a.model == name) & (a.K == 10)]


def main():
    mode = sys.argv[1]
    from rse.rows import stratified
    if mode == 'targets':
        for label in SAVED:
            out = os.path.join(TARGETS, f'check_{short(label)}.csv')
            refuse_if_exists(out)
            a = saved_k10(label)
            s = stratified(a[['step', 'address', 'attack_id']].rename(columns={'attack_id': 'saved_attack_id'}),
                           100, 1)
            s.to_csv(out, index=False)
            print(f'{label}: {len(s)} rows of {len(a)} saved K=10 attacks -> {out}')
        return
    out = os.path.join(EVAL, 's1_check.csv')
    out_rows = os.path.join(EVAL, 's1_check_rows.csv')
    refuse_if_exists(out, out_rows)
    recs, allrows = [], []
    for label in SAVED:
        new = pd.read_csv(os.path.join(ATTACKS, f'check_{short(label)}', 'attacks.csv'))
        old = saved_k10(label).set_index('attack_id')
        m = new.merge(old[['success', 'score_final_max', 'stop', 'iterations', 'threshold']].rename(
            columns=lambda c: 'saved_' + c), left_on='saved_attack_id', right_index=True)
        assert len(m) == len(new)
        thr = m.threshold.iloc[0]
        assert np.allclose(m.saved_threshold, thr)
        not_succ = ~m.saved_success
        same_path = not_succ & m.saved_stop.isin(['no improvement', 'no feasible candidate'])
        diff = (m.score_min - m.saved_score_final_max).abs()
        recs.append({'model': label, 'rows': len(m), 'threshold': thr,
                     'saved_success': float(m.saved_success.mean()), 'S1_success': float(m.success.mean()),
                     'rows_saved_success_but_not_S1': int((m.saved_success & ~m.success).sum()),
                     'rows_S1_success_but_not_saved': int((m.success & ~m.saved_success).sum()),
                     'S1_score_le_saved': int((m.score_min <= m.saved_score_final_max + 1e-6).sum()),
                     'saved_failures_same_stop_path': int(same_path.sum()),
                     'max_abs_score_diff_on_those': float(diff[same_path].max()) if same_path.any() else np.nan,
                     'mean_S1_iterations': float(m.iterations.mean()),
                     'mean_saved_iterations': float(m.saved_iterations.mean()),
                     'S1_median_lowest_score': float(m.score_min.median())})
        m['model_label'] = label
        allrows.append(m)
        print(recs[-1], flush=True)
    pd.DataFrame(recs).to_csv(out, index=False)
    pd.concat(allrows).to_csv(out_rows, index=False)


if __name__ == '__main__':
    main()

# -*- coding: utf-8 -*-
# Task 7, steps 5-6: tables of the direct attacks.
#  - RSE (main): data\rse\attacks\test_rse_main (every RSE-flagged illicit P2 test row, or a sample; K = 2, 5, 10);
#  - next to it, recomputed with the same code from the saved runs: SGNN's task-6 direct attack
#    (data\attacks_task06\direct_K*, 1,499-row sample, scored on the task-6 graph), SGNN's direct attack re-run in
#    task 7 on the correctly rebuilt graph (data\rse\attacks\test_sgnn_fixed, same 1,499 rows), and the trees' task-6
#    D1 attacks (data\attacks_task06\trees_D1, all flagged rows);
#  - ablations at K = 10 on a stratified sample of illicit test rows (data\rse\attacks\abl_*): every variant attacks
#    the sampled rows it flags; recall before/after over the sampled illicit rows.
# Columns as the task-5 main table (src\rse\analysis.attack_table), for all rows, steps 35-42 and 43-49, plus the
# operation usage. Output: data\rse\eval\direct_*.csv (refuses to overwrite).
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from rse.common import RSE_DATA, TASK06, refuse_if_exists  # noqa: E402

import pandas as pd  # noqa: E402

EV = os.path.join(RSE_DATA, 'eval')
ATT = os.path.join(RSE_DATA, 'attacks')


def main():
    main_name = sys.argv[1]
    outs = [os.path.join(EV, f) for f in ('direct_table.csv', 'direct_op_usage.csv', 'ablation_table.csv')]
    refuse_if_exists(*outs)
    from rse.rows import base, score_rows
    from rse.analysis import attack_table, op_usage
    c = base()
    ill = (c['split'] == 'test') & (c['y'] == 1)
    ill_steps = pd.Series(c['step'][ill]).value_counts().sort_index()

    def flagged_steps(spec, mask=None):
        s, thr = score_rows(spec, c)
        m = ill & (s >= thr) if mask is None else ill & (s >= thr) & mask
        return pd.Series(c['step'][m]).value_counts().reindex(ill_steps.index, fill_value=0)

    tabs, ops = [], []
    # RSE main
    a = pd.read_csv(os.path.join(ATT, 'test_rse_main', 'attacks.csv'))
    tabs.append(attack_table(a, flagged_steps(f'rse:{main_name}'), ill_steps, 'RSE (main)'))
    ops.append(op_usage(a, 'RSE (main)'))
    # SGNN: task 6 (task-6 graph) and task-7 re-run (correct graph), same 1,499-row sample
    fl_sgnn = flagged_steps('sgnn')
    a6 = pd.concat([pd.read_csv(os.path.join(TASK06, f'direct_K{k}', 'attacks.csv')) for k in (2, 5, 10)])
    tabs.append(attack_table(a6, fl_sgnn, ill_steps, 'SGNN (task 6 direct, task-6 graph)'))
    ops.append(op_usage(a6, 'SGNN (task 6 direct, task-6 graph)'))
    p = os.path.join(ATT, 'test_sgnn_fixed', 'attacks.csv')
    if os.path.exists(p):
        a7 = pd.read_csv(p)
        tabs.append(attack_table(a7, fl_sgnn, ill_steps, 'SGNN (direct, corrected graph, task 7)'))
        ops.append(op_usage(a7, 'SGNN (direct, corrected graph, task 7)'))
    # trees, task 6 D1
    tr = pd.read_csv(os.path.join(TASK06, 'trees_D1', 'attacks.csv'))
    for m, label in (('RF', 'RF'), ('XGB', 'XGBoost'), ('CS-XGB', 'cost-sensitive XGBoost')):
        tabs.append(attack_table(tr[tr.model == m], flagged_steps(m), ill_steps, f'{label} (task 6, D1)'))
        ops.append(op_usage(tr[tr.model == m], f'{label} (task 6, D1)'))
    pd.concat(tabs).to_csv(outs[0], index=False)
    pd.concat(ops).to_csv(outs[1], index=False)
    # ablations at K = 10 on the sample (data\rse\targets\abl_sample.csv = sampled illicit test rows)
    smp = pd.read_csv(os.path.join(RSE_DATA, 'targets', 'abl_sample.csv'))
    key = pd.Series(range(len(c['step'])), index=pd.MultiIndex.from_arrays([c['step'], c['address']]))
    in_s = pd.Series(False, index=range(len(c['step'])))
    in_s.iloc[key.loc[list(zip(smp.step, smp.address))].values] = True
    in_s = in_s.values
    ill_s = pd.Series(c['step'][ill & in_s]).value_counts().reindex(ill_steps.index, fill_value=0)
    rows = []
    # RSE (main) on the sample = its K=10 attacks of the full test run restricted to the sampled rows
    am = pd.read_csv(os.path.join(ATT, 'test_rse_main', 'attacks.csv'))
    sk = set(zip(smp.step.astype(int), smp.address))
    am = am[(am.K == 10) & [(int(s), x) in sk for s, x in zip(am.step, am.address)]]
    rows.append(attack_table(am, flagged_steps(f'rse:{main_name}', in_s), ill_s, 'RSE (main)'))
    for label, run, spec in (('RSE without V1', 'abl_noV1', f'rse:{main_name}_noV1'),
                             ('RSE without V2', 'abl_noV2', f'rse:{main_name}_noV2'),
                             ('RSE without V3', 'abl_noV3', f'rse:{main_name}_noV3'),
                             ('RSE without augmentation (clean RSE)', 'abl_clean', 'rse:RSE_clean'),
                             ('OR rule (SGNN | RF | CS-XGB)', 'abl_or', 'or')):
        p = os.path.join(ATT, run, 'attacks.csv')
        if not os.path.exists(p):
            continue
        a = pd.read_csv(p)
        t = attack_table(a, flagged_steps(spec, in_s), ill_s, label)
        rows.append(t)
    pd.concat(rows).to_csv(outs[2], index=False)
    pd.set_option('display.width', 250)
    print(pd.concat(tabs).query("group == 'all'").to_string(index=False))
    print(pd.concat(rows).query("group == 'all'").to_string(index=False))


if __name__ == '__main__':
    main()

# -*- coding: utf-8 -*-
# Task 3, steps 3-7: metrics of SGNN (P1 from the task 2 model, P2 from the task 3 run) and of the tree baselines
# for every report group, the summary table, per-step F1 curves, P2 node counts and the feature-leak count.
# Usage: python analyse_task03.py <sgnn_p2_results_dir> <model_result_filename>
# Writes: reports\task_03_summary.csv, reports\task_03_f1_per_step.csv, reports\task_03_f1_per_step.png,
#         tools\task03\out\summary_long.csv, tools\task03\out\sgnn_groups.csv, tools\task03\out\p2_counts.csv
import glob
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score, recall_score,
                             roc_auc_score)

OUT = r'D:\BitcoinAML_SGNN\tools\task03\out'
REPORTS = r'D:\BitcoinAML_SGNN\reports'
res_dir, base = sys.argv[1], sys.argv[2]


def metrics(y, prob, pred):
    # same definitions as tree_baselines.py
    out = {'rows': len(y), 'illicit': int((y == 1).sum()),
           'precision': precision_score(y, pred, zero_division=0), 'recall': recall_score(y, pred, zero_division=0),
           'F1': f1_score(y, pred, zero_division=0), 'accuracy': accuracy_score(y, pred)}
    out['AUPRC'] = average_precision_score(y, prob) if out['illicit'] > 0 else np.nan
    out['AUC_hard'] = roc_auc_score(y, pred) if 0 < out['illicit'] < len(y) else np.nan
    return out


# address of every (time step, row) pair
steps_all = np.load(os.path.join(OUT, 'address_steps.npz'))
step_sizes = np.bincount(steps_all['step'], minlength=50)[1:]
offsets = np.concatenate([[0], np.cumsum(step_sizes)[:-1]])
addresses = steps_all['address']
seen_1_34 = set(addresses[steps_all['step'] <= 34].tolist())


def add_address(preds):
    preds = preds.copy()
    preds['address'] = addresses[offsets[preds['time_step'].to_numpy() - 1] + preds['row'].to_numpy()]
    preds['new'] = ~preds['address'].isin(seen_1_34)
    return preds


GROUPS = {'test_all': lambda p: np.ones(len(p), dtype=bool), 'test_new': lambda p: p['new'].to_numpy(),
          'steps_35_42': lambda p: p['time_step'].between(35, 42).to_numpy(),
          'steps_43_49': lambda p: p['time_step'].between(43, 49).to_numpy()}

# ---- SGNN
sgnn_rows, sgnn_steps = [], []
p1 = pd.read_csv(os.path.join(OUT, 'sgnn_p1_test_predictions.csv'))
m = metrics(p1['y'].to_numpy(), p1['prob_illicit'].to_numpy(), p1['pred'].to_numpy())
m.update({'protocol': 'P1', 'model': 'SGNN', 'rule': 'test_loss (released)', 'epoch': 47, 'group': 'test_all'})
sgnn_rows.append(m)
for rule in ['val_loss', 'test_loss']:
    files = glob.glob(os.path.join(res_dir, f'{base}_pred_{rule}_e*_test.csv'))
    assert len(files) == 1, files
    epoch = int(files[0].split('_e')[-1].split('_')[0])
    p2 = add_address(pd.read_csv(files[0]))
    for gname, gfun in GROUPS.items():
        g = gfun(p2)
        m = metrics(p2['y'].to_numpy()[g], p2['prob_illicit'].to_numpy()[g], p2['pred'].to_numpy()[g])
        m.update({'protocol': 'P2', 'model': 'SGNN', 'rule': rule, 'epoch': epoch, 'group': gname})
        sgnn_rows.append(m)
    for step in range(35, 50):
        g = (p2['time_step'] == step).to_numpy()
        m = metrics(p2['y'].to_numpy()[g], p2['prob_illicit'].to_numpy()[g], p2['pred'].to_numpy()[g])
        m.update({'model': 'SGNN', 'rule': rule, 'time_step': step})
        sgnn_steps.append(m)
    if rule == 'val_loss':
        p2_official = p2
sgnn = pd.DataFrame(sgnn_rows)
sgnn.to_csv(os.path.join(OUT, 'sgnn_groups.csv'), index=False)
sgnn_steps = pd.DataFrame(sgnn_steps)
print(sgnn.to_string(index=False))

# ---- trees
tree = pd.read_csv(os.path.join(OUT, 'tree_metrics.csv'))
# the "new address" flag of the trees must use the same definition; check the group sizes agree with SGNN
for gname in GROUPS:
    t_rows = tree[(tree['protocol'] == 'P2') & (tree['group'] == gname)]['rows'].unique()
    s_rows = sgnn[(sgnn['protocol'] == 'P2') & (sgnn['rule'] == 'val_loss') & (sgnn['group'] == gname)]['rows'].unique()
    assert len(t_rows) == 1 and t_rows[0] == s_rows[0], (gname, t_rows, s_rows)
assert tree[(tree['protocol'] == 'P1')]['rows'].unique()[0] == len(p1)

METRICS = ['precision', 'recall', 'F1', 'accuracy', 'AUPRC', 'AUC_hard']
long_rows = []
for _, r in sgnn[(sgnn['rule'] != 'test_loss') | (sgnn['protocol'] == 'P1')].iterrows():
    for k in METRICS:
        long_rows.append({'model': 'SGNN', 'protocol': r['protocol'], 'group': r['group'], 'metric': k,
                          'mean': r[k], 'std': np.nan, 'n_runs': 1, 'rows': r['rows'], 'illicit': r['illicit']})
names = {'RF': 'RF', 'XGB': 'XGBoost', 'CS-XGB': 'cost-sensitive XGBoost'}
for (protocol, model, group), g in tree.groupby(['protocol', 'model', 'group']):
    for k in METRICS:
        long_rows.append({'model': names[model], 'protocol': protocol, 'group': group, 'metric': k,
                          'mean': g[k].mean(), 'std': g[k].std(ddof=1), 'n_runs': len(g),
                          'rows': g['rows'].iloc[0], 'illicit': g['illicit'].iloc[0]})
long = pd.DataFrame(long_rows)
long.to_csv(os.path.join(OUT, 'summary_long.csv'), index=False)

COLS = [('P1', 'test_all', 'P1 test'), ('P2', 'test_all', 'P2 test (all)'), ('P2', 'test_new', 'P2 test (new addresses)'),
        ('P2', 'steps_35_42', 'P2 steps 35-42'), ('P2', 'steps_43_49', 'P2 steps 43-49')]
table = []
for model in ['SGNN', 'RF', 'XGBoost', 'cost-sensitive XGBoost']:
    row = {'model': model}
    for protocol, group, label in COLS:
        for k in ['precision', 'recall', 'F1', 'AUPRC']:
            x = long[(long['model'] == model) & (long['protocol'] == protocol) & (long['group'] == group)
                     & (long['metric'] == k)].iloc[0]
            row[f'{label} {k}'] = f'{x["mean"]:.4f}' if np.isnan(x['std']) else f'{x["mean"]:.4f} ± {x["std"]:.4f}'
    table.append(row)
table = pd.DataFrame(table)
table.to_csv(os.path.join(REPORTS, 'task_03_summary.csv'), index=False, encoding='utf-8-sig')
print(table.T.to_string())

# ---- per-step F1 (P2): SGNN (validation-selected) and cost-sensitive XGBoost (mean and std over 5 seeds)
tps = pd.read_csv(os.path.join(OUT, 'tree_per_step.csv'))
cs = tps[tps['model'] == 'CS-XGB'].groupby('time_step')
per_step = pd.DataFrame({'time_step': range(35, 50)})
s = sgnn_steps[sgnn_steps['rule'] == 'val_loss'].set_index('time_step')
per_step['test_rows'] = s.loc[per_step['time_step'], 'rows'].to_numpy()
per_step['test_illicit'] = s.loc[per_step['time_step'], 'illicit'].to_numpy()
per_step['SGNN_F1'] = s.loc[per_step['time_step'], 'F1'].to_numpy()
per_step['SGNN_precision'] = s.loc[per_step['time_step'], 'precision'].to_numpy()
per_step['SGNN_recall'] = s.loc[per_step['time_step'], 'recall'].to_numpy()
per_step['CS_XGB_F1_mean'] = cs['F1'].mean().loc[per_step['time_step']].to_numpy()
per_step['CS_XGB_F1_std'] = cs['F1'].std(ddof=1).loc[per_step['time_step']].to_numpy()
per_step['CS_XGB_precision_mean'] = cs['precision'].mean().loc[per_step['time_step']].to_numpy()
per_step['CS_XGB_recall_mean'] = cs['recall'].mean().loc[per_step['time_step']].to_numpy()
per_step.to_csv(os.path.join(REPORTS, 'task_03_f1_per_step.csv'), index=False)
print(per_step.to_string(index=False))

fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
ax.plot(per_step['time_step'], per_step['SGNN_F1'], marker='o', color='#1f6fb4', label='SGNN (validation-selected, seed 1)')
ax.errorbar(per_step['time_step'], per_step['CS_XGB_F1_mean'], yerr=per_step['CS_XGB_F1_std'], marker='s', capsize=3,
            color='#d9822b', label='cost-sensitive XGBoost (mean ± sd, 5 seeds)')
ax.axvline(42.5, color='grey', linestyle='--', linewidth=1)
ax.text(42.4, 0.98, 'dark-market shutdown (~step 43)', fontsize=8, color='grey', va='top', ha='right', rotation=90)
ax.set_xlabel('time step (P2 test period)')
ax.set_ylabel('illicit F1')
ax.set_ylim(0, 1)
ax.set_xticks(range(35, 50))
ax.grid(alpha=0.3)
ax.legend(loc='lower left', fontsize=8, frameon=False)
ax.set_title('Per-time-step illicit F1 under P2 (train 1-30, validation 31-34)')
fig.tight_layout()
fig.savefig(os.path.join(REPORTS, 'task_03_f1_per_step.png'))

# ---- P2 node counts per period
masks = np.load(os.path.join(OUT, 'masks_SGNN_temporal_P2.npz'))
data = np.load(os.path.join(OUT, 'tree_data.npz'))
counts = []
labelled_step = data['step']
for period, (a, b) in {'train': (1, 30), 'validation': (31, 34), 'test': (35, 49)}.items():
    in_p = (steps_all['step'] >= a) & (steps_all['step'] <= b)
    lab = (labelled_step >= a) & (labelled_step <= b)
    key = {'train': 'train', 'validation': 'val', 'test': 'test'}[period]
    am, ay = masks[f'address_{key}_mask'], masks['address_y']
    tm, ty, tstep = masks[f'transaction_{key}_mask'], masks['transaction_y'], masks['transaction_step']
    t_in = (tstep >= a) & (tstep <= b)
    addr_in_period = set(addresses[in_p].tolist())
    prev = set(addresses[steps_all['step'] < a].tolist())
    lab_addr = data['address'][lab]
    counts.append({'period': period, 'time steps': f'{a}-{b}',
                   'address rows (all nodes)': int(in_p.sum()),
                   'labelled address rows': int(lab.sum()),
                   'labelled illicit rows': int((data['y'][lab] == 1).sum()),
                   'mask rows (after down-sampling for train)': int(am.sum()),
                   'mask illicit rows': int((ay[am] == 1).sum()),
                   'mask licit rows': int((ay[am] == 0).sum()),
                   'unique labelled addresses': len(set(lab_addr.tolist())),
                   'labelled rows whose address is not in any earlier step': int(np.sum([x not in prev for x in lab_addr])),
                   'transaction rows (all nodes)': int(t_in.sum()),
                   'labelled transactions in mask': int(tm.sum()),
                   'illicit transactions in mask': int((ty[tm] == 1).sum())})
counts = pd.DataFrame(counts)
new_rows = p2_official['new'].sum()
counts.to_csv(os.path.join(OUT, 'p2_counts.csv'), index=False)
print(counts.T.to_string())
print(f'P2 test rows {len(p2_official)}, new-address rows {int(new_rows)} '
      f'(illicit {int(p2_official.loc[p2_official["new"], "y"].sum())}), '
      f'unique test addresses {p2_official["address"].nunique()}, unique new addresses '
      f'{p2_official.loc[p2_official["new"], "address"].nunique()}')
# ---- limitation: whole-history address features
multi = pd.Series(addresses).value_counts()
test_addr = p2_official['address']
print(f'limitation: all {len(p2_official)} P2 test address rows ({test_addr.nunique()} unique addresses) carry the '
      f'Elliptic++ whole-history address features; {int((test_addr.map(multi) > 1).sum())} of these rows belong to '
      f'addresses that appear in more than one time step')

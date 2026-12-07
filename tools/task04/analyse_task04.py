# -*- coding: utf-8 -*-
# Task 4, steps 5-7: P2 metrics of SGNN and the tree baselines with causal address features, next to the task 3
# (whole-history) numbers. Same metric definitions and report groups as tools\task03\analyse_task03.py.
# Usage: python analyse_task04.py <sgnn_causal_results_dir> <model_result_filename>
# Writes: reports\task_04_summary.csv, tools\task04\out\summary_long_task04.csv, tools\task04\out\sgnn_groups_causal.csv,
#         tools\task04\out\per_step_task04.csv, tools\task04\out\affected_rows.csv
import glob
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score, recall_score,
                             roc_auc_score)

T3 = r'D:\BitcoinAML_SGNN\tools\task03\out'
OUT = r'D:\BitcoinAML_SGNN\tools\task04\out'
REPORTS = r'D:\BitcoinAML_SGNN\reports'
res_dir, base = sys.argv[1], sys.argv[2]


def metrics(y, prob, pred):
    # same definitions as tools\task03\tree_baselines.py and analyse_task03.py
    out = {'rows': len(y), 'illicit': int((y == 1).sum()),
           'precision': precision_score(y, pred, zero_division=0), 'recall': recall_score(y, pred, zero_division=0),
           'F1': f1_score(y, pred, zero_division=0), 'accuracy': accuracy_score(y, pred)}
    out['AUPRC'] = average_precision_score(y, prob) if out['illicit'] > 0 else np.nan
    out['AUC_hard'] = roc_auc_score(y, pred) if 0 < out['illicit'] < len(y) else np.nan
    return out


steps_all = np.load(os.path.join(T3, 'address_steps.npz'))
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

# ---- SGNN with causal features (both selection rules of the same run; only val_loss counts)
rows, step_rows = [], []
for rule in ['val_loss', 'test_loss']:
    for split in ['val', 'test']:
        files = glob.glob(os.path.join(res_dir, f'{base}_pred_{rule}_e*_{split}.csv'))
        assert len(files) == 1, files
        epoch = int(files[0].split('_e')[-1].split('_')[0])
        p = add_address(pd.read_csv(files[0]))
        groups = GROUPS if split == 'test' else {'validation': lambda q: np.ones(len(q), dtype=bool)}
        for gname, gfun in groups.items():
            g = gfun(p)
            m = metrics(p['y'].to_numpy()[g], p['prob_illicit'].to_numpy()[g], p['pred'].to_numpy()[g])
            m.update({'model': 'SGNN', 'rule': rule, 'epoch': epoch, 'group': gname})
            rows.append(m)
        if split == 'test':
            for step in range(35, 50):
                g = (p['time_step'] == step).to_numpy()
                m = metrics(p['y'].to_numpy()[g], p['prob_illicit'].to_numpy()[g], p['pred'].to_numpy()[g])
                m.update({'model': 'SGNN', 'rule': rule, 'time_step': step})
                step_rows.append(m)
            if rule == 'val_loss':
                p_official = p
sgnn_c = pd.DataFrame(rows)
sgnn_c.to_csv(os.path.join(OUT, 'sgnn_groups_causal.csv'), index=False)
print(sgnn_c.to_string(index=False))

# ---- long table: task 3 (whole history) and task 4 (causal) for every model and group
sgnn_w = pd.read_csv(os.path.join(T3, 'sgnn_groups.csv'))
sgnn_w = sgnn_w[(sgnn_w['protocol'] == 'P2') & (sgnn_w['rule'] == 'val_loss')]
tree_w = pd.read_csv(os.path.join(T3, 'tree_metrics.csv'))
tree_w = tree_w[tree_w['protocol'] == 'P2']
tree_c = pd.read_csv(os.path.join(OUT, 'tree_metrics_causal.csv'))
assert len(tree_c) == 3 * 5 * 4, len(tree_c)
METRICS = ['precision', 'recall', 'F1', 'accuracy', 'AUPRC', 'AUC_hard']
names = {'RF': 'RF', 'XGB': 'XGBoost', 'CS-XGB': 'cost-sensitive XGBoost'}
long_rows = []
for feats, s in [('whole-history (task 3)', sgnn_w), ('causal (task 4)', sgnn_c[sgnn_c['rule'] == 'val_loss'])]:
    for _, r in s[s['group'].isin(list(GROUPS))].iterrows():
        for k in METRICS:
            long_rows.append({'model': 'SGNN', 'features': feats, 'group': r['group'], 'metric': k, 'mean': r[k],
                              'std': np.nan, 'n_runs': 1, 'rows': r['rows'], 'illicit': r['illicit']})
for feats, t in [('whole-history (task 3)', tree_w), ('causal (task 4)', tree_c)]:
    for (model, group), g in t.groupby(['model', 'group']):
        for k in METRICS:
            long_rows.append({'model': names[model], 'features': feats, 'group': group, 'metric': k,
                              'mean': g[k].mean(), 'std': g[k].std(ddof=1), 'n_runs': len(g),
                              'rows': g['rows'].iloc[0], 'illicit': g['illicit'].iloc[0]})
long = pd.DataFrame(long_rows)
# the report groups must contain the same rows for every model and both feature sets
for group in GROUPS:
    assert long.loc[long['group'] == group, 'rows'].nunique() == 1, group
long.to_csv(os.path.join(OUT, 'summary_long_task04.csv'), index=False)

COLS = [('test_all', 'P2 test (all)'), ('steps_35_42', 'P2 steps 35-42'), ('steps_43_49', 'P2 steps 43-49')]
table = []
for model in ['SGNN', 'RF', 'XGBoost', 'cost-sensitive XGBoost']:
    row = {'model': model}
    for group, label in COLS:
        for k in ['precision', 'recall', 'F1', 'AUPRC']:
            for feats, tag in [('whole-history (task 3)', 'task 3 whole-history'), ('causal (task 4)', 'task 4 causal')]:
                x = long[(long['model'] == model) & (long['features'] == feats) & (long['group'] == group)
                         & (long['metric'] == k)].iloc[0]
                row[f'{label} {k} ({tag})'] = (f'{x["mean"]:.4f}' if np.isnan(x['std'])
                                                else f'{x["mean"]:.4f} ± {x["std"]:.4f}')
    table.append(row)
table = pd.DataFrame(table)
table.to_csv(os.path.join(REPORTS, 'task_04_summary.csv'), index=False, encoding='utf-8-sig')
print(table.T.to_string())

# ---- per-step F1 under P2 (SGNN validation-selected; trees mean over 5 seeds), whole-history vs causal
tps_w = pd.read_csv(os.path.join(T3, 'tree_per_step.csv'))
tps_w = tps_w[tps_w['protocol'] == 'P2']
tps_c = pd.read_csv(os.path.join(OUT, 'tree_per_step_causal.csv'))
s3 = pd.read_csv(os.path.join(REPORTS, 'task_03_f1_per_step.csv')).set_index('time_step')
s4 = pd.DataFrame(step_rows)
s4 = s4[s4['rule'] == 'val_loss'].set_index('time_step')
ps = pd.DataFrame({'time_step': range(35, 50)}).set_index('time_step')
ps['test_rows'] = s4['rows']
ps['test_illicit'] = s4['illicit']
ps['SGNN_F1_whole'] = s3['SGNN_F1']
ps['SGNN_F1_causal'] = s4['F1']
for m in ['RF', 'XGB', 'CS-XGB']:
    ps[f'{m}_F1_whole_mean'] = tps_w[tps_w['model'] == m].groupby('time_step')['F1'].mean()
    ps[f'{m}_F1_causal_mean'] = tps_c[tps_c['model'] == m].groupby('time_step')['F1'].mean()
ps.reset_index().to_csv(os.path.join(OUT, 'per_step_task04.csv'), index=False)
print(ps.round(4).to_string())

# ---- how many rows actually change between whole-history and causal features, per P2 period
cw = np.load(r'D:\BitcoinAML_SGNN\data\causal_features\causal_wallet_features.npz', allow_pickle=False)
td = np.load(os.path.join(T3, 'tree_data.npz'))
tc = np.load(os.path.join(OUT, 'tree_data_causal.npz'))
changed = ~np.all(np.isclose(tc['X'][:, :55], td['X'][:, :55], rtol=1e-6, atol=1e-12), axis=1)
masks = np.load(os.path.join(T3, 'masks_SGNN_temporal_P2.npz'))
gidx = offsets[td['step'] - 1] + td['row']
aff = []
for period, key in [('train (mask)', 'train'), ('validation', 'val'), ('test', 'test')]:
    m = masks[f'address_{key}_mask'][gidx]
    aff.append({'period': period, 'labelled rows': int(m.sum()), 'rows whose wallet features change': int(changed[m].sum()),
                'share': changed[m].mean(), 'illicit rows': int((td['y'][m] == 1).sum()),
                'illicit rows that change': int(changed[m & (td['y'] == 1)].sum())})
aff = pd.DataFrame(aff)
aff.to_csv(os.path.join(OUT, 'affected_rows.csv'), index=False)
print(aff.to_string(index=False))

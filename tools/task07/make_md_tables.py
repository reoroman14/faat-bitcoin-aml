# -*- coding: utf-8 -*-
# Task 7, step 8: markdown versions of the result tables (for reports\task_07_report.md), from data\rse\eval\*.csv,
# data\rse\transfer\*.csv, data\rse\augment\*.csv and data\rse\replay_check\*.csv. Writes data\rse\eval\tables.md
# (refuses to overwrite).
import json
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from rse.common import RSE_DATA, refuse_if_exists  # noqa: E402

import pandas as pd  # noqa: E402

EV = os.path.join(RSE_DATA, 'eval')
OUT = os.path.join(EV, 'tables.md')


def md(df, fmt=None):
    fmt = fmt or {}
    cols = list(df.columns)
    out = ['| ' + ' | '.join(cols) + ' |', '|' + '|'.join(['---'] * len(cols)) + '|']
    for r in df.itertuples(index=False):
        cells = []
        for c, v in zip(cols, r):
            f = fmt.get(c)
            if isinstance(v, float):
                cells.append('' if pd.isna(v) else (f.format(v) if f else f'{v:.4f}'))
            else:
                cells.append(str(v))
        out.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(out)


def main():
    refuse_if_exists(OUT)
    parts = []
    cl = pd.read_csv(os.path.join(EV, 'clean_metrics.csv'))
    for g in ('all', 'steps_35_42', 'steps_43_49'):
        d = cl[cl.group == g][['model', 'threshold', 'precision', 'recall', 'F1', 'AUPRC', 'FPR_licit', 'TP', 'FP']]
        parts.append(f'### Clean, {g}\n\n' + md(d, {'FPR_licit': '{:.5f}'}))
    tr = pd.read_csv(os.path.join(RSE_DATA, 'transfer', 'transfer.csv'))
    keep = ['source', 'K', 'replayed'] + [c for c in tr.columns if c.startswith(('RSE_r', 'RSE_clean'))
                                          and 'xgbmeta' not in c]
    parts.append('### Transfer (LR meta)\n\n' + md(tr[keep]))
    keepx = ['source', 'K', 'replayed'] + [c for c in tr.columns if 'xgbmeta' in c and ('share_evade' in c)]
    parts.append('### Transfer (XGBoost meta variants)\n\n' + md(tr[keepx]))
    bug = pd.read_csv(os.path.join(RSE_DATA, 'transfer', 'sgnn_edge_bug_effect.csv'))
    parts.append('### Task-6 SGNN edge bug effect\n\n' + md(bug))
    dt = pd.read_csv(os.path.join(EV, 'direct_table.csv'))
    cols = ['model', 'K', 'B_BTC', 'attacked_rows', 'flagged_rows', 'attack_success', 'recall_before', 'recall_after',
            'mean_fee_BTC', 'median_fee_BTC', 'mean_new_txs', 'mean_new_addr', 'mean_queries']
    f6 = {'mean_fee_BTC': '{:.6f}', 'median_fee_BTC': '{:.6f}', 'B_BTC': '{:.4f}', 'mean_new_txs': '{:.2f}',
          'mean_new_addr': '{:.2f}', 'mean_queries': '{:.1f}'}
    for g in ('all', 'steps_35_42', 'steps_43_49'):
        parts.append(f'### Direct attack, {g}\n\n' + md(dt[dt.group == g][cols], f6))
    ou = pd.read_csv(os.path.join(EV, 'direct_op_usage.csv'))
    parts.append('### Operation usage\n\n' + md(ou))
    ab = pd.read_csv(os.path.join(EV, 'ablation_table.csv'))
    for g in ('all', 'steps_35_42', 'steps_43_49'):
        parts.append(f'### Ablation K=10, {g}\n\n' + md(ab[ab.group == g][cols], f6))
    aug = [pd.read_csv(os.path.join(RSE_DATA, 'augment', f'round{r}_counts.csv')) for r in (1, 2)]
    parts.append('### Augmentation counts (round 2 file lists rounds 1-2)\n\n' + md(aug[1]))
    for r in (1, 2):
        with open(os.path.join(RSE_DATA, 'augment', f'round{r}_info.json'), encoding='utf-8') as f:
            info = json.load(f)
        parts.append(f'### Round {r} info\n\n```\n{json.dumps(info, indent=1)[:4000]}\n```')
    rc = os.path.join(RSE_DATA, 'replay_check')
    for f in sorted(os.listdir(rc)):
        d = pd.read_csv(os.path.join(rc, f))
        s = d.groupby('run').agg(attacks=('attack_id', 'size'), rows=('n_rows', 'sum'),
                                 rows_differing=('rows_equal', lambda x: int((~x).sum())),
                                 decisions_differing=('decision_equal', lambda x: int((~x).sum())),
                                 max_score_diff=('score_abs_diff', 'max')).reset_index()
        parts.append(f'### Replay check {f}\n\n' + md(s, {'max_score_diff': '{:.2e}'}))
    with open(OUT, 'w', encoding='utf-8') as f:
        f.write('\n\n'.join(parts) + '\n')
    print(f'written {OUT}')


if __name__ == '__main__':
    main()

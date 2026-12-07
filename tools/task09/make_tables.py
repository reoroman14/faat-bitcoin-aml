# -*- coding: utf-8 -*-
# Task 9, step 6: markdown tables for the report (data\final\eval\tables.md) and reports\task_09_summary.csv, from the
# csv files of analyse.py and bootstrap.py and the task-4 tree metrics. Also the GraphSAGE sensitivity table
# (data\final\sage\sensitivity_S*.csv). Refuses to overwrite.
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from final.common import EVAL, REPORTS, SAGE, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from final.evalcommon import Data, GROUPS, LEVELS, LEVEL_LABEL, MAIN, recall_after  # noqa: E402

N_ILL = {'all': 5023, 'steps_35_42': 2848, 'steps_43_49': 2175}
N_ROWS = {'all': 97756, 'steps_35_42': 49391, 'steps_43_49': 48365}
OUT = []


def w(s=''):
    OUT.append(s)


def table(head, rows):
    w('| ' + ' | '.join(head) + ' |')
    w('|' + '---|' * len(head))
    for r in rows:
        w('| ' + ' | '.join(str(x) for x in r) + ' |')
    w()


def f4(x):
    return f'{x:.4f}'


def pm(a):
    return f'{np.mean(a):.4f} ± {np.std(a, ddof=1):.4f}'


def trees():
    t = pd.read_csv(r'D:\BitcoinAML_SGNN\tools\task04\out\tree_metrics_causal.csv')
    t = t[(t.protocol == 'P2') & t.group.isin(['test_all', 'steps_35_42', 'steps_43_49'])].copy()
    t['group'] = t.group.replace('test_all', 'all')
    # licit false-positive rate from precision and recall: FP = TP (1 / precision - 1)
    ill = t.group.map(N_ILL)
    tp = t.recall * ill
    t['FPR_licit'] = tp * (1 / t.precision - 1) / (t.group.map(N_ROWS) - ill)
    return t


def ci(b, m, lv, met):
    r = b[(b.model == m) & (b.level == lv) & (b.metric == met)].iloc[0]
    return r.estimate, r.ci_low, r.ci_high


def cis(b, m, lv, met):
    e, lo, hi = ci(b, m, lv, met)
    return f'{e:.4f} [{lo:.4f}, {hi:.4f}]'


def main():
    outs = [os.path.join(EVAL, 'tables.md'), os.path.join(REPORTS, 'task_09_summary.csv')]
    refuse_if_exists(*outs)
    sc = pd.read_csv(os.path.join(EVAL, 'seed_clean.csv'))
    sa = pd.read_csv(os.path.join(EVAL, 'seed_attack.csv'))
    b = pd.read_csv(os.path.join(EVAL, 'bootstrap_ci.csv'), keep_default_na=False, na_values=['nan'])
    df = pd.read_csv(os.path.join(EVAL, 'bootstrap_diff.csv'), keep_default_na=False)
    tr = trees()
    met = ['precision', 'recall', 'F1', 'AUPRC', 'FPR_licit']
    fams = ['GraphSAGE', 'SGNN', 'V2_r2 alone', 'RSE main']
    for g in GROUPS:
        w(f'### T1 clean, own threshold, {g}')
        rows = []
        for fam in fams:
            q = sc[(sc.family == fam) & (sc.level == 'own') & (sc.group == g)]
            for r in q.itertuples():
                rows.append([fam, r.seed, f'{r.threshold:.4f}'] + [f4(getattr(r, m)) for m in met])
            rows.append([f'**{fam}**', '**mean ± sd**', ''] + [f'**{pm(q[m])}**' for m in met])
        for m4, n in (('RF', 'RF'), ('XGB', 'XGBoost'), ('CS-XGB', 'CS-XGB')):
            q = tr[tr.model.isin([m4, n]) & (tr.group == g)]
            assert len(q) == 5, (m4, len(q), tr.model.unique())
            rows.append([f'{n} (task 4)', '5 seeds, mean ± sd', ''] + [pm(q[m]) for m in met])
        table(['model', 'seed', 'threshold', 'precision', 'recall', 'F1', 'AUPRC', 'licit FPR'], rows)
    w('### T2 clean at the validation FPR levels, all test rows')
    rows = []
    for fam in fams:
        for lv in LEVELS[1:]:
            q = sc[(sc.family == fam) & (sc.level == lv) & (sc.group == 'all')].sort_values('seed')
            rows.append([fam, LEVEL_LABEL[lv]] + [' / '.join(f'{x:.3f}' for x in q.F1), pm(q.F1), pm(q.recall),
                                                  pm(q.FPR_licit)])
    table(['model', 'level', 'F1 seeds 1 / 2 / 3', 'F1', 'recall', 'test FPR'], rows)
    w('### T3 extra-seed attacks (S2, K=10)')
    rows = []
    for fam in ['SGNN', 'V2_r2 alone', 'RSE main']:
        for s in (1, 2, 3):
            for g in ('all',):
                q = sa[(sa.family == fam) & (sa.seed == s) & (sa.group == g)].set_index('level')
                o = q.loc['own']
                rows.append([fam, s, int(o.sample_rows), f'{int(o.evaded)} / {int(o.attacked_rows)}', f4(o.success),
                             f'{o.recall_before_test:.3f} → {o.recall_after_test:.3f}'] +
                            [f'{q.loc[lv].recall_before_test:.3f} → {q.loc[lv].recall_after_test:.3f}'
                             for lv in LEVELS[1:]])
        q = sa[(sa.family == fam) & (sa.group == 'all')]
        rows.append([f'**{fam}**', '**mean ± sd**', '', '', f'**{pm(q[q.level == "own"].success)}**',
                     f'**{pm(q[q.level == "own"].recall_after_test)}**'] +
                    [f'**{pm(q[q.level == lv].recall_after_test)}**' for lv in LEVELS[1:]])
    table(['model', 'seed', 'rows', 'evaded / attacked (own)', 'success (own)', 'recall, own', 'recall, 0.5%',
           'recall, 1%', 'recall, 2%'], rows)
    w('### T3b the same, share of the sampled rows still caught (no extrapolation)')
    rows = []
    for fam in ['SGNN', 'V2_r2 alone', 'RSE main']:
        for s in (1, 2, 3):
            q = sa[(sa.family == fam) & (sa.seed == s) & (sa.group == 'all')].set_index('level')
            rows.append([fam, s] + [f'{q.loc[lv].recall_before_sample:.3f} → {q.loc[lv].recall_after_sample:.3f}'
                                    for lv in LEVELS])
    table(['model', 'seed', 'own', '0.5%', '1%', '2%'], rows)
    w('### T3c success at the own threshold by step group')
    rows = []
    for fam in ['SGNN', 'V2_r2 alone', 'RSE main']:
        for s in (1, 2, 3):
            q = sa[(sa.family == fam) & (sa.seed == s) & (sa.level == 'own')].set_index('group')
            rows.append([fam, s] + [f'{int(q.loc[g].evaded)} / {int(q.loc[g].attacked_rows)} = {q.loc[g].success:.3f}'
                                    for g in ('steps_35_42', 'steps_43_49')])
    table(['model', 'seed', 'steps 35–42', 'steps 43–49'], rows)
    # ---------------------------------------------------------------------------------------- bootstrap
    for lv in LEVELS:
        w(f'### T4 bootstrap, {LEVEL_LABEL[lv]}')
        rows = [[m, cis(b, m, lv, 'F1'), cis(b, m, lv, 'FPR'), cis(b, m, lv, 'recall_after'),
                 cis(b, m, lv, 'recall_after_sample')] for m in MAIN]
        table(['model', 'clean F1', 'licit FPR', 'recall after strongest attack', 'sample only'], rows)
    w('### T4 AUPRC')
    table(['model', 'AUPRC'], [[m, cis(b, m, '', 'AUPRC')] for m in MAIN])
    for met_, nm in (('F1', 'clean F1'), ('recall_after', 'recall after the strongest attack')):
        w(f'### T5 differences RSE main - other, {nm}')
        rows = []
        for m in MAIN[1:]:
            r = [m]
            for lv in LEVELS:
                q = df[(df.other == m) & (df.level == lv) & (df.metric == met_)].iloc[0]
                ex = str(q.excludes_0) == 'True'
                r.append(f'{float(q.difference):+.4f} [{float(q.ci_low):+.4f}, {float(q.ci_high):+.4f}] '
                         f'{"**yes**" if ex else "no"}')
            rows.append(r)
        table(['other model'] + [LEVEL_LABEL[lv] for lv in LEVELS], rows)
    w('### T5 differences, AUPRC')
    table(['other model', 'difference'], [[m, (lambda q: f'{float(q.difference):+.4f} [{float(q.ci_low):+.4f}, '
          f'{float(q.ci_high):+.4f}] {q.excludes_0}')(df[(df.other == m) & (df.metric == 'AUPRC')].iloc[0])]
          for m in MAIN[1:]])
    # ---------------------------------------------------------------------------------------- GraphSAGE sensitivity
    d = Data()
    pr = d.attack_scores('GraphSAGE')
    q = pr.copy()
    for S in ('S1', 'S2', 'S3'):
        s = pd.read_csv(os.path.join(SAGE, f'sensitivity_{S}.csv'))
        m = q.merge(s[['address', 'step', 'score_full_recompute']], on=['address', 'step'], how='left')
        q[S] = np.where(m.score_full_recompute.isna(), q[S], m.score_full_recompute)
    q['best'] = q[['S1', 'S2', 'S3']].min(axis=1)
    w('### T6 GraphSAGE, counterpart rows recomputed')
    rows = []
    for lv in LEVELS:
        t = d.thr[('GraphSAGE', lv)]
        x, y = (recall_after(d, d.test_score('GraphSAGE'), z, 'best', t) for z in (pr, q))
        rows.append([LEVEL_LABEL[lv], x[3], f4(x[0]), f4(x[2]), f4(x[1]), f4(y[2]), f4(y[1])])
    table(['level', 'attacked', 'recall before', 'success (main)', 'recall after (main)', 'success (recomputed)',
           'recall after (recomputed)'], rows)
    # ---------------------------------------------------------------------------------------- summary csv
    fam_of = {m: m for m in fams}
    t4 = {'RF': 'RF', 'XGBoost': 'XGBoost', 'CS-XGB': 'CS-XGB'}
    rec = []
    for m in MAIN:
        for lv in LEVELS[1:]:
            e, lo, hi = ci(b, m, lv, 'F1')
            fe, flo, fhi = ci(b, m, lv, 'FPR')
            a, alo, ahi = ci(b, m, lv, 'recall_after')
            r = {'model': m, 'val_fpr_level': LEVEL_LABEL[lv], 'threshold': d.thr[(m, lv)], 'clean_F1': e,
                 'clean_F1_ci_low': lo, 'clean_F1_ci_high': hi, 'test_FPR': fe, 'test_FPR_ci_low': flo,
                 'test_FPR_ci_high': fhi, 'recall_after_strongest_attack_K10': a, 'recall_after_ci_low': alo,
                 'recall_after_ci_high': ahi}
            if m in fam_of:
                x = sc[(sc.family == m) & (sc.level == lv) & (sc.group == 'all')]
                r.update({'n_seeds': len(x), 'clean_F1_seed_mean': x.F1.mean(), 'clean_F1_seed_sd': x.F1.std(ddof=1),
                          'test_FPR_seed_sd': x.FPR_licit.std(ddof=1)})
                y = sa[(sa.family == m) & (sa.level == lv) & (sa.group == 'all')]
                if len(y):
                    r.update({'recall_after_S2_seed_mean': y.recall_after_test.mean(),
                              'recall_after_S2_seed_sd': y.recall_after_test.std(ddof=1),
                              'recall_after_S2_seed_rows': int(y.sample_rows.iloc[0])})
            if m in t4:
                x = tr[tr.model.isin([m, {'XGBoost': 'XGB'}.get(m, m)]) & (tr.group == 'all')]
                r.update({'task4_n_seeds': len(x), 'task4_own_threshold_F1_seed_mean': x.F1.mean(),
                          'task4_own_threshold_F1_seed_sd': x.F1.std(ddof=1)})
            rec.append(r)
    pd.DataFrame(rec).to_csv(outs[1], index=False, float_format='%.6f')
    with open(outs[0], 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(OUT))
    print('\n'.join(OUT))


if __name__ == '__main__':
    main()

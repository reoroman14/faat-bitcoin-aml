# -*- coding: utf-8 -*-
# Task 10, step 11: combined table reports\task_10_summary.csv from data\review\eval\step{5..9}.csv, and the Markdown tables of
# the report in data\review\eval\tables.md. Steps whose file is missing are named and left out. Refuses to overwrite.
# Usage: python make_summary.py   (with --show: prints only, writes nothing)
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from review.common import ATTACKS, EVAL, REPORTS, refuse_if_exists  # noqa: E402

import pandas as pd  # noqa: E402

LV = {'fpr0.005': '0.5%', 'fpr0.01': '1%', 'fpr0.02': '2%', 'own': 'own'}


def md(head, rows):
    return '\n'.join(['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)] +
                     ['| ' + ' | '.join(str(x) for x in r) + ' |' for r in rows])


def f3(x):
    return '–' if pd.isna(x) else f'{x:.3f}'


def wide(d, cols, names=None):
    # model x level, recall after attack per setting
    rows = []
    for (m, lv), g in d.groupby(['model', 'level'], sort=False):
        if lv == 'own':
            continue
        x = g.set_index('setting')
        r = x.iloc[0]
        rows.append([m, LV[lv], f3(r.clean_F1), f'{r.test_FPR * 100:.2f}%', f3(r.recall_before)] +
                    [f3(x.recall_after.get(c, float('nan'))) for c in cols])
    return md(['model', 'val FPR', 'clean F1', 'test FPR', 'recall before'] + (names or cols), rows)


def short_steps():
    # rows of steps 1-3 in the columns of the summary (extra columns: intervals and p-values, sizes and fee rates)
    from review.evalreview import LEVELS, RData
    d = RData()
    o = []
    p = pd.read_csv(os.path.join(EVAL, 'step1_paired.csv'))
    for (b, lv), g in p.groupby(['bootstrap', 'level'], sort=False):
        x = g.set_index('metric')
        o.append({'step': '1', 'model': 'RSE main minus V2_r2 alone', 'setting': f'paired difference, {b} bootstrap',
                  'val_FPR_level': LV[lv], 'clean_F1': x.difference['F1'], 'recall_after_attack': x.difference['recall_after'],
                  **{f'{n}_{c}': x.loc[m, c] for m, n in (('F1', 'F1_diff'), ('recall_after', 'recall_diff'))
                     for c in ('ci_low', 'ci_high', 'p_two_sided')}})
    p = pd.read_csv(os.path.join(EVAL, 'step2_transfer.csv'))
    for r in p[p.K.isin([5, 10])].itertuples():
        m = d.clean(r.target, r.level)
        o.append({'step': '2', 'model': r.target, 'setting': f'{r.donor}, transfer of greedy attacks on {r.source}, K={r.K}',
                  'val_FPR_level': LV[r.level], 'threshold': r.threshold, 'clean_F1': m['F1'], 'test_FPR': m['FPR_licit'],
                  'recall_before_attack': r.recall_before, 'recall_after_attack': r.recall_after,
                  'success_rate': r.share_evade, 'attacked_rows': r.replayed})
    z, c = (pd.read_csv(os.path.join(EVAL, f'step3_{n}.csv')) for n in ('sizes', 'compare'))
    z = z.merge(c[['scope', 'group', 'attack_share_inside_real_p1_p99']], on=['scope', 'group'])
    nm = {'rse_main': 'RSE main', 'rse_clean': 'RSE clean', 'v2r2': 'V2_r2 alone', 'sgnn': 'SGNN', 'csxgb': 'CS-XGB',
          'xgb': 'XGBoost', 'rf': 'RF', 'sage': 'GraphSAGE'}
    for r in z[z.scope == 'main'].itertuples():
        o.append({'step': '3', 'model': nm.get(r.group, 'all models'), 'val_FPR_level': 'own',
                  'setting': 'size and fee rate, ' + ('all' if r.group in nm else r.group) + ' transactions',
                  'transactions': r.transactions, 'vsize_median': r.vsize_median, 'vsize_max': r.vsize_max,
                  'fee_rate_min': r.rate_min, 'fee_rate_median': r.rate_median, 'fee_rate_max': r.rate_max,
                  'share_below_1_sat_vB': r.share_below_1satvb, 'share_above_100k_vB': r.share_above_100kvb,
                  'share_outputs_below_dust': r.share_outputs_below_dust,
                  'share_rate_inside_real_p1_p99': r.attack_share_inside_real_p1_p99})
    return pd.DataFrame(o)


def sage_round1():
    # GraphSAGE-FAAT after one round (S1 and S2 only), in the columns of step9.csv
    from review.evalreview import LEVELS, RData
    d = RData()
    m = 'GraphSAGE-FAAT r1'
    r = d.rows_for(m, {S: os.path.join(ATTACKS, f'sage_faat_r1_{S}_K10') for S in ('S1', 'S2')})
    o = []
    for lv in LEVELS:
        c = d.clean(m, lv)
        for S in ('S1', 'S2', 'best'):
            o.append({'model': m, 'level': lv, 'threshold': d.thr[(m, lv)], 'clean_F1': c['F1'], 'clean_precision':
                      c['precision'], 'clean_recall': c['recall'], 'test_FPR': c['FPR_licit'], 'AUPRC': c['AUPRC'],
                      'setting': S, **d.line(m, r, S, lv)})
    return pd.DataFrame(o)


# runs that did not finish (reports\task_10_report.md, section Runs that failed); listed in the summary without values
NOT_RUN = [('6', 'RSE main', 'D2, S2', 'failed (CUDA out of memory); retry not started')] + [
    ('8', m, f'strongest of S1-S2, target sample {k}', w) for m, ks, w in
    (('RSE clean', (2,), 'S2 run killed by the restart of the computer'), ('RSE clean', (3, 4), 'not started'),
     ('RSE main', (3, 4), 'not started'), ('SGNN', (3, 4), 'not started')) for k in ks]


def main():
    show = '--show' in sys.argv
    out, tab = os.path.join(REPORTS, 'task_10_summary.csv'), os.path.join(EVAL, 'tables.md')
    if not show:
        refuse_if_exists(out, tab)
    d = {}
    for k in '56789':
        p = os.path.join(EVAL, f'step{k}.csv')
        if os.path.exists(p):
            d[k] = pd.read_csv(p)
        else:
            print('missing', p)
    if '9' in d:
        d['9'] = pd.concat([d['9'], sage_round1()], ignore_index=True)
    S3 = ['S1', 'S2', 'S3', 'best']
    nice = {'best': 'D1, strongest of S1-S3', 'S1': 'D1, S1', 'S2': 'D1, S2', 'S3': 'D1, S3'}
    parts = []
    for k, x in d.items():
        x = x.copy()
        x['step'] = {'5': '5', '6': '6', '7': '7', '8': '8', '9': '9'}[k]
        if k == '8':
            x['setting'] = x.setting.map({'S1': 'S1', 'S2': 'S2', 'best': 'strongest of S1-S2'}) + ', target sample ' + \
                x['sample'].astype(str)
        elif k == '6':
            x['setting'] = x.setting.str.replace(r'S2 (D\d)', r'\1, S2', regex=True)
        else:
            x['setting'] = x.setting.map(nice).fillna('D1, ' + x.setting)
        parts.append(x)
        if k == '9':
            x.loc[(x.model == 'GraphSAGE-FAAT r1') & (x.setting == 'D1, strongest of S1-S3'), 'setting'] = \
                'D1, strongest of S1-S2'
    s = pd.concat(parts, ignore_index=True)
    for c in ('queries_success', 'mean_fee_BTC', 'mean_queries'):
        if c not in s:
            s[c] = float('nan')
    s['val_FPR_level'] = s.level.map(LV)
    s = s.rename(columns={'success': 'success_rate', 'mean_fee_BTC': 'mean_extra_fee_BTC', 'recall_after': 'recall_after_attack',
                          'recall_before': 'recall_before_attack', 'queries_success': 'mean_queries_successful'})
    s = s[['step', 'model', 'setting', 'val_FPR_level', 'threshold', 'clean_F1', 'test_FPR', 'recall_before_attack',
           'recall_after_attack', 'success_rate', 'attacked_rows', 'mean_queries', 'mean_queries_successful', 'mean_extra_fee_BTC']]
    # the same run can appear in two steps (e.g. V2_r2 alone in steps 5, 7, 9): kept once, under the first step
    s = s.drop_duplicates(['model', 'setting', 'val_FPR_level'])
    nr = pd.DataFrame([{'step': k, 'model': m, 'setting': c, 'val_FPR_level': lv, 'note': w} for k, m, c, w in NOT_RUN
                       for lv in LV.values()])
    s = pd.concat([short_steps(), s, nr], ignore_index=True)
    s = s.sort_values('step', kind='mergesort').reset_index(drop=True)
    # fixed columns first, the columns of steps 1 and 3 after them
    first = ['step', 'model', 'setting', 'val_FPR_level', 'threshold', 'clean_F1', 'test_FPR', 'recall_before_attack',
             'recall_after_attack', 'success_rate', 'attacked_rows', 'mean_queries', 'mean_queries_successful',
             'mean_extra_fee_BTC', 'note']
    s = s[first + [c for c in s.columns if c not in first]]
    assert not s.duplicated(['step', 'model', 'setting', 'val_FPR_level']).any()
    t = []
    if '5' in d:
        q = d['5']
        t += ['### S4', wide(q, S3 + ['S4 Q=200', 'S4 Q=1000'], S3[:3] + ['strongest S1–S3', 'S4, 200', 'S4, 1,000'])]
        x = q[q.setting.str.startswith('S4')]
        t += ['### S4 cost', md(['model', 'val FPR', 'decisions', 'attacked rows', 'success', 'recall after',
                                 'mean / median decisions (successful)', 'mean fee (BTC)', 'evaded by S4 only'],
                                [[r.model, LV[r.level], r.setting[5:], r.attacked_rows, f3(r.success), f3(r.recall_after),
                                  '–' if pd.isna(r.queries_success) else f'{r.queries_success:.0f} / {r.queries_success_median:.0f}',
                                  '–' if pd.isna(r.mean_fee_BTC) else f'{r.mean_fee_BTC:.4f}', int(r.evaded_only_by_S4)]
                                 for r in x.itertuples()])]
    if '6' in d:
        t += ['### DONORS', wide(d['6'], ['S2 D0', 'S2 D1', 'S2 D2'], ['D0', 'D1', 'D2'])]
        t += ['### DONORS success', md(['model', 'val FPR', 'D0', 'D1', 'D2'], [
            [m, LV[lv]] + [f3(g.set_index('setting').success.get(f'S2 {c}', float('nan'))) for c in ('D0', 'D1', 'D2')]
            for (m, lv), g in d['6'].groupby(['model', 'level'], sort=False)])]
    for k, n in (('7', 'ADDRESS'), ('9', 'DEFENDED')):
        if k in d:
            t += ['### ' + n, wide(d[k], S3, S3[:3] + ['strongest'])]
    if '8' in d:
        b = d['8'][d['8'].setting == 'best']
        rows = []
        for (m, lv), g in b.groupby(['model', 'level'], sort=False):
            if lv != 'own':
                v = g.set_index('sample').recall_after
                rows.append([m, LV[lv]] + [f3(v.get(i, float('nan'))) for i in (1, 2, 3, 4)] + [f3(v.mean()), f3(v.std())])
        t += ['### SAMPLES', md(['model', 'val FPR', 'task 8', 'sample 2', 'sample 3', 'sample 4', 'mean', 'sd'], rows)]
        rk = b[b.level != 'own'].assign(rank=lambda z: z.groupby(['level', 'sample']).recall_after.rank(ascending=False))
        t += ['### RANKS', md(['val FPR', 'sample', 'order, strongest first'], [
            [LV[lv], k, ' > '.join(g.sort_values('rank').model)] for (lv, k), g in rk.groupby(['level', 'sample'], sort=False)])]
    txt = '\n\n'.join(t)
    print(txt)
    if not show:
        s.to_csv(out, index=False)
        with open(tab, 'w', encoding='utf-8', newline='\n') as f:
            f.write(txt + '\n')
        print(len(s), 'rows in', out)


if __name__ == '__main__':
    main()

# -*- coding: utf-8 -*-
# Task 15, step 9: writes reports\task_15_report.md; every table is built from the saved csv files. Refuses to overwrite.
import os
import re
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task15')
from t15 import V16, refuse_if_exists  # noqa: E402

import pandas as pd  # noqa: E402

ROOT = r'D:\BitcoinAML_SGNN'
OUT = os.path.join(ROOT, 'reports', 'task_15_report.md')
LV = ['0.5%', '1%', '2%']
X4, R2, CS = 'V2_x4', 'V2_r2 alone', 'CS-XGB'
rd = lambda f: pd.read_csv(os.path.join(V16, f))
T = rd('subset_attacks.csv').set_index(['model', 'level', 'attack'])
S = pd.read_csv(os.path.join(ROOT, 'reports', 'task_15_summary.csv'))
CI, CM, FP = rd('subset_intervals.csv'), rd('clean_metrics.csv'), rd('full_population.csv')
A, B, C, D = '(a) non-adaptive', '(b) with the task-14 attacks', '(c) with the second generation', '(d) all attacks'
G2 = ['2nd generation, defence-aware', '2nd generation, surrogate-guided']
CAP = 'surrogate-guided, at most 10 new addresses'
P3 = ['S1', 'S2', 'S3', 'S4 Q=1000', 'S4 Q=5000', 'wide beam', 'broader search', 'defence-aware', 'surrogate-guided']


def num(v, f='.3f'):
    v = pd.to_numeric(v, errors='coerce')
    return '–' if pd.isna(v) else format(v, f)


def tab(head, rows):
    return '\n'.join(['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)] + ['| ' + ' | '.join(map(str, r)) + ' |' for r in rows]) + '\n'


def iv(r, lo='ci_low', hi='ci_high'):
    return f'[{num(r[lo])}, {num(r[hi])}]'


def ci(q, m, lv, k):
    return CI[(CI.quantity == q) & (CI.model == m) & (CI.level == lv) & (CI.set == k)].iloc[0]


def ra(m, lv, k):
    r = ci('recall after attack', m, lv, k)
    return f'{num(r.estimate)} {iv(r)}'


def sumrow(m, lv, k):
    return S[(S.model == m) & (S.level == lv) & (S.attack == k) & (S.rows == '100-row subset')].iloc[0]


def attacks(m, names):
    out = []
    for n in names:
        for lv in LV:
            r, s = T.loc[(m, lv, n)], sumrow(m, lv, n)
            out.append([n, lv, int(r.attacked_rows), int(r.evaded_rows), f'{r.success:.1%}', f'{r.recall_after:.3f}', iv(s, 'interval_low', 'interval_high'),
                        f'{num(r.mean_queries, ",.0f")} / {num(r.median_queries, ",.0f")}', num(r.mean_fee_BTC, '.4f'),
                        num(r.mean_new_transactions, '.2f'), num(r.mean_new_addresses, '.1f')])
    return tab(['attack', 'level', 'attacked', 'evaded', 'success', 'recall after', '95% interval', 'queries mean / median', 'mean fee (BTC)',
                'mean new transactions', 'mean new addresses'], out)


def rounds():
    out = []
    for r in (3, 4):
        for x in rd(f'round{r}.csv').itertuples():
            out.append([r, x.model_attacked, {'fit': 'greedy, steps 1–30', 'beam': 'beam, steps 1–30', 'val': 'greedy, steps 31–34'}[x.run.split('_')[1]], x.K,
                        f'{x.rows_attacked:,}', f'{x.attacks:,}', f'{x.evaded_own_threshold:,}', f'{x.attacks_with_operations:,}',
                        f'{x.feature_rows:,}' if x.use.startswith('added') else 'not added'])
    return tab(['round', 'model attacked', 'attack', 'K', 'rows attacked', 'attacks', 'evading', 'attacks with ≥1 operation', 'rows added to training'], out)


def mix():
    out = []
    for r in (3, 4):
        m = rd(f'round{r}_mix.csv')
        for run, g in m[~m.run.str.endswith('val')].groupby('run', sort=False):
            g = g.set_index('operation')
            out.append([r, {'fit': 'greedy', 'beam': 'beam'}[run.split('_')[1]], f'{int(g.loc["all", "count"]):,}'] + [f'{g.share[k]:.1%}' for k in (
                'A1', 'A2', 'A3', 'A4', 'A5', 'A6')] + [f'{g.share_extended["all"]:.1%}'])
    return tab(['round', 'attack', 'operations', 'A1', 'A2', 'A3', 'A4', 'A5', 'A6', 'with extended values'], out)


def clean():
    return tab(['steps', 'model', 'level', 'precision', 'recall', 'F1 [95% interval]', 'test FPR', 'AUPRC [95% interval]'],
               [[r.period, r.model, r.level, num(r.precision), num(r.recall), f'{r.F1:.3f} [{r.F1_low:.3f}, {r.F1_high:.3f}]', f'{r.test_FPR:.2%}',
                 f'{r.AUPRC:.3f} [{r.AUPRC_low:.3f}, {r.AUPRC_high:.3f}]'] for r in CM.itertuples()])


def cdiff():
    d = rd('clean_differences.csv')
    return tab(['comparison', 'level', 'metric', 'difference', 'interval, rows resampled', 'interval, clusters resampled'],
               [[r.comparison, r.level, r.metric, f'{r.difference:+.4f}', f'[{r.row_low:+.4f}, {r.row_high:+.4f}]',
                 f'[{r.cluster_low:+.4f}, {r.cluster_high:+.4f}]'] for r in d[d.comparison.str.contains('r2')].itertuples()])


def together(keys):
    out = []
    for lv in LV:
        for m in (X4, R2):
            out.append([lv, m, num(T.loc[(m, lv, A)].recall_before)] + [ra(m, lv, k) for k in keys] + [
                ' / '.join(f'{int(T.loc[(m, lv, k)].evaded_rows)}' for k in keys) + f' of {int(T.loc[(m, lv, A)].attacked_rows)}'])
    return tab(['level', 'model', 'recall before'] + keys + ['evaded rows'], out)


def mdiff(keys):
    out = []
    for lv in LV:
        rs = [ci('difference of recall after attack', 'V2_x4 minus V2_r2 alone', lv, k) for k in keys]
        out.append([lv] + [f'{r.estimate:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}]' for r in rs])
    return tab(['level'] + keys, out)


def change():
    out = []
    for m in (X4, R2):
        for lv in LV:
            rs = [ci('change of recall after attack', m, lv, k) for k in ('(b) minus (a)', '(c) minus (b)')]
            n = [int(float(T.loc[(m, lv, k)].evaded_by_no_attack_of_the_set_before)) for k in (B, C)]
            out.append([m, lv] + [z for r, q in zip(rs, n) for z in (f'{r.estimate:+.3f} {iv(r)}', q)])
    return tab(['model', 'level', '(b) − (a)', 'rows only (b) evades', '(c) − (b)', 'rows only (c) evades'], out)


def steps():
    s, out = rd('subset_steps.csv'), []
    s = s[s.level == '1%']
    x, r = s[s.model == X4].set_index('step'), s[s.model == R2].set_index('step')
    for st in x.index:
        q = []
        for y in (x.loc[st], r.loc[st]):
            q += [f'{int(y.sampled_flagged_rows)} ({int(y.sampled_groups)})', ' / '.join(str(int(y['evaded ' + k])) for k in (A, B, C)),
                  num(y.part_of_recall_before), num(y['part_of_recall_after ' + B]), num(y['part_of_recall_after ' + C])]
        out.append([st] + q)
    return tab(['step', 'V2_x4: rows (groups)', 'evaded a/b/c', 'before', 'after (b)', 'after (c)', 'V2_r2: rows (groups)', 'evaded a/b/c', 'before', 'after (b)',
                'after (c)'], out)


def overlap():
    o = rd('overlap.csv')
    return tab(['level', 'set', 'rows', 'evaded on V2_x4', 'evaded on V2_r2', 'on both', 'only on V2_x4', 'only on V2_r2'],
               [list(r) for r in o[~o.set.str.startswith('(d)')].itertuples(index=False)])


def filt():
    out = []
    for m in (X4, R2):
        for n in P3 + G2 + [A, B, C, D]:
            lab = n + ' + part 5' if n == D else n
            out.append([m, lab] + [f'{int(T.loc[(m, lv, n)].evaded_rows)} → {int(float(T.loc[(m, lv, n)].evaded_rows_at_most_10_addresses))}; '
                                   f'{num(T.loc[(m, lv, n)].recall_after)} → {num(T.loc[(m, lv, n)].recall_after_at_most_10_addresses)}' for lv in LV])
    return tab(['model', 'attack'] + LV, out)


def fdiff():
    return mdiff([k + ' [<=10]' for k in (A, B, D)])


def full():
    i = rd('full_population_intervals.csv').set_index(['quantity', 'model', 'level'])
    out = []
    for m in (X4, R2, CS):
        for lv in LV:
            f = FP[(FP.model == m) & (FP.level == lv)].set_index('attack')
            z, q = f.loc['strongest of S1 and S2'], i.loc[('recall after the strongest of S1 and S2', m, lv)]
            out.append([m, lv, f'{z.attacked_rows:,}', f.evaded_rows['S1'], f.evaded_rows['S2'], z.evaded_rows, num(z.recall_before),
                        f'{num(z.recall_after)} {iv(q)}', num(z.recall_after_35_42), num(z.recall_after_43_49)])
    t1 = tab(['model', 'level', 'attacked', 'evaded S1', 'evaded S2', 'evaded by either', 'recall before', 'recall after', 'steps 35–42', 'steps 43–49'], out)
    out = [[c, lv, f'{q.estimate:+.3f} [{q.ci_low:+.3f}, {q.ci_high:+.3f}]'] for c in ('V2_x4 minus V2_r2 alone', 'V2_x4 minus CS-XGB') for lv in LV
           for q in [i.loc[('difference in recall after the strongest of S1 and S2', c, lv)]]]
    return t1 + '\n' + tab(['comparison', 'level', 'difference in recall after attack [95% interval]'], out)


def transfer():
    return tab(['attack of task 14', 'level', 'successes on V2_r2', 'still evade V2_x4', 'share', 'of these, clean row flagged by V2_x4', 'still evade', 'share'],
               [[r.attack, r.level, r.successful_on_V2_r2, r.still_evade_V2_x4, f'{r.share_still_evading:.1%}', r.clean_row_flagged_by_V2_x4,
                 r.of_these_still_evading, f'{r.share_of_these:.1%}'] for r in rd('transfer.csv').itertuples()])


def fidelity():
    out = [[r.model, r.level, num(r.R2_logit_held_out_training_rows), num(r.R2_logit_test), f'{r.flag_agreement_test:.1%}',
            f'{r.flag_agreement_on_rows_flagged_by_model:.1%}'] for f in (rd('surrogate_fidelity.csv'), pd.read_csv(os.path.join(
                ROOT, 'data', 'v15', 'surrogate_fidelity.csv'))) for r in f[f.model.isin([X4, R2])].itertuples()]
    return tab(['model', 'level', 'R² held-out training rows', 'R² test rows', 'flag agreement', "same flag on the model's flagged rows"], out)


def runs():
    n = {'x4t_': 'part 3, V2_x4: ', 'full_v2x4_': 'part 6, V2_x4: ', 'g2_v2x4_': 'part 4, V2_x4: ', 'g2_v2r2_': 'part 4, V2_r2 alone: ', 'cap_': 'part 5: '}
    out = []
    for line in open(os.path.join(ROOT, 'logs', 'task15_run_tests.log'), encoding='utf-8'):
        m = re.search(r'end (\S+), exit code 0; done in (\d+) s; (\d+) attacks.*?(\d+) workers.*lowest ([\d.]+)', line)
        if m:
            k = next(x for x in n if m[1].startswith(x))
            lab = m[1][len(k):].replace('csxgb', CS).replace('v2x4', X4).replace('v2r2', R2)
            lab = re.sub(r'^p1$', 'broader search', re.sub(r'^p2$', 'defence-aware', re.sub(r'^p3$', 'surrogate-guided', lab)))
            s = int(m[2])
            out.append([n[k] + lab, f'{int(m[3]):,}', f'{s} s' if s < 120 else f'{s / 60:.0f} min', m[4], m[5]])
    return tab(['run', 'attacks', 'run time', 'worker processes', 'lowest free RAM (GB)'], out)


def stops():
    r = rd('subset_attacks_rows.csv')
    r = r[r.attack.isin(P3[6:] + G2 + [CAP])]
    c = r.groupby(['model', 'attack', 'stop'], sort=False).size().unstack(fill_value=0)
    return tab(['model', 'attack', 'floor (success at every level)', 'patience', 'no feasible expansion', 'depth limit'],
               [[m, a] + [int(x.get(k, 0)) for k in ('floor (success at every level)', 'patience', 'no feasible expansion', 'depth limit')]
                for (m, a), x in c.iterrows()])


def opmix():
    m, out = rd('operation_mix.csv'), []
    for (a, b), g in m.groupby(['model', 'attack'], sort=False):
        if b in P3[6:] + G2 + [CAP]:
            t = g['count'].sum()
            out.append([b, a, g.successful_plans.iloc[0]] + [f'{v:.0%}' for v in g['count'] / t] + [f'{g.task14_values.sum() / t:.0%}',
                                                                                                f'{g.second_generation_values.sum() / t:.0%}'])
    return tab(['attack', 'model', 'plans', 'A1', 'A2', 'A3', 'A4', 'A5', 'A6', 'task-14 values', 'second-generation values'], out)


def replay():
    d = rd('replay_check.csv')
    g = d.groupby(['part', 'model'])
    return tab(['part', 'model', 'replayed', 'feature rows', 'infeasible', 'rows differ', 'decisions differ', 'PASS'],
               [[p, m, len(x), int(x.rows.sum()), int((~x.feasible).sum()), int((~x.feature_rows_equal).sum()), int((~x.decisions_equal).sum()),
                 int((x.result == 'PASS').sum())] for (p, m), x in g])


def capci():
    out = []
    for m in (X4, R2, CS):
        for lv in LV:
            r = sumrow(m, lv, CAP)
            f = T.loc[(m, lv, 'surrogate-guided')]
            out.append([m, lv, f'{int(float(r.evaded_rows))} of {int(float(r.attacked_rows))}', f'{num(r.recall_after)} {iv(r, "interval_low", "interval_high")}',
                        f'{int(f.evaded_rows)}; {num(f.recall_after)}', f'{int(float(f.evaded_rows_at_most_10_addresses))}; '
                        f'{num(f.recall_after_at_most_10_addresses)}'])
    return tab(['model', 'level', 'evaded, limit in the search', 'recall after, limit in the search', 'no limit: evaded; recall after',
                'filter on the search without limit: evaded; recall after'], out)


def main():
    refuse_if_exists(OUT)
    src = open(os.path.join(ROOT, 'tools', 'task15', 'report_text.md'), encoding='utf-8').read()
    fn = {k: v for k, v in globals().items() if callable(v)}
    env = {**fn, 'X4': X4, 'R2': R2, 'CS': CS, 'A': A, 'B': B, 'C': C, 'P3': P3, 'G2': G2, 'CAP': CAP}
    txt = re.sub(r'\{\{(.+?)\}\}', lambda m: eval(m[1], env), src)
    txt = txt.replace(' [<=10]', ', at most 10 new addresses')
    with open(OUT, 'x', encoding='utf-8') as h:
        h.write(txt)
    print(len(txt))


if __name__ == '__main__':
    main()

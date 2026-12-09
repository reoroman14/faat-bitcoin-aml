# -*- coding: utf-8 -*-
# Task 15, parts 3 to 5: results on the 100-row subsets. Based on tools\task14\analyse14.py (same definitions of success, queries, fee, and
# recall after attack = per-step extrapolation of task 8).
#   V2_x4: subset data\v16\subset_x4.csv. V2_r2 alone and CS-XGB: the task-14 subset data\v15\subset.csv and the saved earlier attacks.
#   Sets of attacks (a row is evaded if any of them evades it):
#     (a) non-adaptive: S1, S2, S3, S4 (Q = 1,000 and 5,000), wide beam;  (b) = (a) + the three task-14 attacks;
#     (c) = (b) + the second-generation attacks of part 4;  (d) = (c) + the search of part 5 with at most 10 new addresses
#   "<= 10": the same with only the successes whose saved plan uses at most 10 new addresses (filter); for the set (d) this includes part 5
#   Intervals: cluster bootstrap (all test rows and the subset resampled independently, groups within steps), 10,000 resamples,
#   RandomState(1); for V2_r2 alone this repeats the task-14 resamples (checked). V2_x4 minus V2_r2 alone: the test rows are the same
#   resample, the two subsets are resampled independently.
# Usage: python analyse15.py [--partial]   (--partial: use the runs that exist, print only)
# Output: data\v16\subset_attacks.csv, subset_attacks_rows.csv, subset_intervals.csv, subset_steps.csv, operation_mix.csv, overlap.csv.
# Refuses to overwrite.
import json
import os
import sys
from collections import Counter

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task15')
from t15 import ATTACKS16, LV, LVTXT, MODELS, ROBUST, SUB_R2, SUB_X4, V14, V15, V16, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from data15 import load  # noqa: E402

PARTIAL = '--partial' in sys.argv
NB = 10000
OLD = ['S1', 'S2', 'S3', 'S4 Q=1000', 'S4 Q=5000', 'wide beam']
ADA = ['broader search', 'defence-aware', 'surrogate-guided']
GEN2 = ['2nd generation, defence-aware', '2nd generation, surrogate-guided']
CAP = ['surrogate-guided, at most 10 new addresses']
SETS = {'(a) non-adaptive': OLD, '(b) with the task-14 attacks': OLD + ADA, '(c) with the second generation': OLD + ADA + GEN2,
        '(d) all attacks': OLD + ADA + GEN2 + CAP}
X, A14, A15 = ATTACKS16, os.path.join(V14, 'attacks'), os.path.join(V15, 'attacks')
RB = os.path.join(ROBUST, 'attacks')
RUNS = {
    'v2x4': {'S1': (X, 'x4t_S1'), 'S2': (X, 'x4t_S2'), 'S3': (X, 'x4t_S3'), 'S4 Q=1000': (X, 'x4t_S4'), 'S4 Q=5000': (X, 'x4t_S4'),
             'wide beam': (X, 'x4t_wide'), ADA[0]: (X, 'x4t_p1'), ADA[1]: (X, 'x4t_p2'), ADA[2]: (X, 'x4t_p3'), GEN2[0]: (X, 'g2_v2x4_p2'),
             GEN2[1]: (X, 'g2_v2x4_p3'), CAP[0]: (X, 'cap_v2x4')},
    'v2r2': {'S1': (RB, 'v2r2_S1_K10'), 'S2': (RB, 'v2r2_S2_K10'), 'S3': (RB, 'v2r2_S3_K10'), 'S4 Q=1000': (A14, 's4_v2r2_K10'),
             'S4 Q=5000': (A14, 's4_v2r2_K10'), 'wide beam': (A14, 'wide_v2r2'), ADA[0]: (A15, 'p1_v2r2'), ADA[1]: (A15, 'p2_v2r2'),
             ADA[2]: (A15, 'p3_v2r2'), GEN2[0]: (X, 'g2_v2r2_p2'), GEN2[1]: (X, 'g2_v2r2_p3'), CAP[0]: (X, 'cap_v2r2')},
    'csxgb': {'S1': (RB, 'csxgb_S1_K10'), 'S2': (RB, 'csxgb_S2_K10'), 'S3': (RB, 'csxgb_S3_K10'), 'S4 Q=1000': (A14, 's4_csxgb_K10'),
              'S4 Q=5000': (A14, 's4_csxgb_K10'), 'wide beam': (A14, 'wide_csxgb'), ADA[2]: (A15, 'p3_csxgb'), CAP[0]: (X, 'cap_csxgb')}}
PART = {**{k: 'part 3, non-adaptive' for k in OLD}, **{k: 'part 3, task-14 attacks' for k in ADA}, **{k: 'part 4' for k in GEN2},
        CAP[0]: 'part 5'}


def subset(sh):
    s = pd.read_csv(SUB_X4 if sh == 'v2x4' else SUB_R2).set_index('tree_index', drop=False)
    s.index.name = None
    if sh == 'csxgb':
        s = s.assign(score_clean=s.score_clean_csxgb, **{f'flagged_{LVTXT[lv]}': s[f'csxgb_flagged_{LVTXT[lv]}'] for lv in LV})
    return s


def run(sh, name, s):
    # attacks of one run on the subset rows: {level: DataFrame indexed by tree_index}
    p = os.path.join(*RUNS[sh][name])
    if not os.path.exists(os.path.join(p, 'attacks.csv')):
        if PARTIAL:
            return None
        raise SystemExit(f'missing: {p}')
    a = pd.read_csv(os.path.join(p, 'attacks.csv'))
    if 'tree_index' not in a:
        a = a.merge(s[['step', 'address', 'tree_index']], on=['step', 'address'])
    a = a[a.tree_index.isin(s.index)].copy()
    a['n_addr'] = a.new_addresses.map(lambda x: len(json.loads(x)))
    a['run'] = RUNS[sh][name][1]
    if name.startswith('S4'):
        q = int(name.split('=')[1])
        a['ok'] = a.success & (a.queries <= q)
        a['queries'] = a.queries.clip(upper=q)
        a['stop'] = np.where(a.ok, 'success', 'decisions used')
        return {lv: a[a.level == lv].set_index('tree_index') for lv in LV}
    a = a.set_index('tree_index')
    assert a.index.is_unique, p
    return {lv: a.assign(ok=None) for lv in LV}


def main():
    outs = [os.path.join(V16, f) for f in ('subset_attacks.csv', 'subset_attacks_rows.csv', 'subset_intervals.csv', 'subset_steps.csv',
                                           'operation_mix.csv', 'overlap.csv')]
    if not PARTIAL:
        refuse_if_exists(*outs)
    from bootstrap_cluster import ClusterSampler
    from final.evalcommon import recall_after
    d, cl = load()
    gr = pd.Series(cl, index=d.tree_index[d.test])
    tab, rows, steps, E, mix, SUB = [], [], [], {}, {}, {}
    for sh in RUNS:
        lab = MODELS[sh][0]
        s = SUB[sh] = subset(sh)
        assert (gr.loc[s.index].values == s.group.values).all()
        assert np.abs(pd.Series(d.scores[lab], index=d.tree_index).loc[s.index] - s.score_clean).max() < 1e-12
        have = {}
        for n in RUNS[sh]:
            r = run(sh, n, s)
            if r is not None:
                have[n] = r
        for lv in LV:
            t, c = d.thr[(lab, lv)], LVTXT[lv]
            fl = s.index[s[f'flagged_{c}']]

            def line(name, ev, **kw):
                x = s[['step', 'address', 'tree_index', 'score_clean']].copy()
                x['c'] = np.where(x.tree_index.isin(ev), -np.inf, np.inf)
                rb, ra, su, n, _ = recall_after(d, d.test_score(lab), x, 'c', t)
                assert n == len(fl) and ev <= set(fl)
                E[(sh, lv, name)] = ev
                return {'model': lab, 'level': c, 'attack': name, 'threshold': t, 'attacked_rows': n, 'evaded_rows': len(ev), 'success': su,
                        'recall_before': rb, 'recall_after': ra, **kw}

            for n in have:
                a = have[n][lv]
                assert set(fl) <= set(a.index), (sh, n, lv)
                r = a.loc[fl]
                ok = (r.ok.astype(bool) if n.startswith('S4') else r.score_min < t).values
                ev, ev10 = set(r.index[ok]), set(r.index[ok & (r.n_addr <= 10).values])
                if sh != 'v2x4' and n in OLD:       # the flags saved in task 14
                    col = f'{"csxgb_" if sh == "csxgb" else ""}{n}_{c}'
                    assert ev == set(s.index[s[col]]), (sh, n, lv)
                f = r[~ok].stop.astype(str)
                nf = len(f)
                tab.append(line(n, ev, part=PART[n], mean_queries=r.queries.mean(), median_queries=r.queries.median(),
                                mean_fee_BTC=r.extra_fee_sat[ok].mean() / 1e8, mean_new_transactions=r.n_new_tx[ok].mean(),
                                mean_new_addresses=r.n_addr[ok].mean(), mean_operations=r.iterations[ok].mean(), failed_rows=nf,
                                failed_patience=(f == 'patience').mean() if nf else np.nan,
                                failed_depth_limit=(f == 'max depth').mean() if nf else np.nan,
                                failed_other=(~f.isin(['patience', 'max depth'])).mean() if nf else np.nan))
                x = line(n + ' [<=10]', ev10)
                tab[-1].update({'evaded_rows_at_most_10_addresses': len(ev10), 'recall_after_at_most_10_addresses': x['recall_after']})
            for k, names in SETS.items():
                nm = [n for n in names if n in have]
                if k.startswith('(c)') and sh == 'csxgb' or not nm:
                    continue
                ev = set().union(*[E[(sh, lv, n)] for n in nm])
                base = E.get((sh, lv, '(a) non-adaptive'), set())
                prev = E.get((sh, lv, {'(b)': '(a) non-adaptive', '(c)': '(b) with the task-14 attacks', '(d)':
                                       '(c) with the second generation' if sh != 'csxgb' else '(b) with the task-14 attacks'}.get(k[:3])), set())
                tab.append(line(k, ev, part='set of attacks', evaded_by_no_attack_of_a=len(ev - base) if k[:3] != '(a)' else np.nan,
                                evaded_by_no_attack_of_the_set_before=len(ev - prev) if k[:3] != '(a)' else np.nan))
                x = line(k + ' [<=10]', set().union(*[E[(sh, lv, n + ' [<=10]')] for n in nm]))
                tab[-1].update({'evaded_rows_at_most_10_addresses': x['evaded_rows'], 'recall_after_at_most_10_addresses': x['recall_after']})
            sc = d.test_score(lab)
            ill = d.y == 1
            for st in range(35, 50):
                m = s.step.values == st
                fs = (ill & (sc >= t) & (d.step == st)).sum()
                q = s.index[m & s[f'flagged_{c}'].values]
                rec = {'model': lab, 'level': c, 'step': st, 'illicit_test_rows': int((ill & (d.step == st)).sum()), 'flagged_illicit_test_rows': int(fs),
                       'part_of_recall_before': fs / ill.sum(), 'sampled_flagged_rows': len(q), 'sampled_groups': s.loc[q].group.nunique()}
                for k in SETS:
                    if (sh, lv, k) in E:
                        ev = E[(sh, lv, k)]
                        rate = len(ev & set(q)) / len(q) if len(q) else len(ev) / len(fl)
                        rec['evaded ' + k], rec['part_of_recall_after ' + k] = len(ev & set(q)), fs / ill.sum() * (1 - rate)
                steps.append(rec)
        for n in have:
            if sh != 'v2x4' and n not in GEN2 + CAP:
                continue
            for lv in (LV if n.startswith('S4') else LV[:1]):
                if n == 'S4 Q=1000':        # the same plans as Q = 5,000
                    continue
                for i, r in have[n][lv].iterrows():
                    rec = {'model': lab, 'attack': n, 'part': PART[n], 'run': r.run, 'attack_id': r.attack_id, 's4_level': LVTXT[lv] if n.startswith('S4')
                           else '', 'step': r.step, 'group': s.group[i], 'address': r.address, 'tree_index': i, 'score_clean': r.score_initial,
                           'score_min': r.score_min}
                    for l2 in LV:
                        f = bool(s.loc[i, f'flagged_{LVTXT[l2]}'])
                        rec[f'flagged_{LVTXT[l2]}'] = f
                        rec[f'evaded_{LVTXT[l2]}'] = i in E[(sh, l2, n)] if not n.startswith('S4') or l2 == lv else False
                    win = any(rec[f'evaded_{LVTXT[l2]}'] for l2 in LV)
                    rec.update({'stop': {'max depth': 'depth limit', 'below floor': 'floor (success at every level)'}.get(r.stop, r.stop),
                                'queries': r.queries, 'fee_sat': r.extra_fee_sat, 'new_transactions': r.n_new_tx, 'new_addresses': r.n_addr,
                                'operations': r.iterations, 'seconds': r.seconds, 'operation_list': r.ops if win else ''})
                    rows.append(rec)
                    if win:
                        mix.setdefault((lab, n), []).append(json.loads(r.ops))
    T = pd.DataFrame(tab)
    pd.set_option('display.width', 280, 'display.max_columns', 60, 'display.max_rows', 500)
    if PARTIAL:
        print(T[['model', 'level', 'attack', 'attacked_rows', 'evaded_rows', 'success', 'recall_before', 'recall_after', 'mean_queries', 'mean_new_addresses',
                 'evaded_rows_at_most_10_addresses', 'recall_after_at_most_10_addresses']].round(3).to_string())
        return
    # ---- intervals
    ill, sidx = d.y == 1, d.step - 35
    samp, flag, ev = {}, {}, {}
    KEY = {sh: [k for k in SETS if (sh, LV[0], k) in E] for sh in RUNS}
    for sh in RUNS:
        s = SUB[sh]
        samp[sh] = ClusterSampler(s.step.values, s.group.values)
        for lv in LV:
            lab = MODELS[sh][0]
            flag[(sh, lv)] = (d.test_score(lab) >= d.thr[(lab, lv)]) & ill
            for k in [x + y for x in KEY[sh] for y in ('', ' [<=10]')]:
                ev[(sh, lv, k)] = s.index.isin(E[(sh, lv, k)]).astype(float)

    def stat(sh, w, v, names):
        s, wi, out = SUB[sh], w * ill, []
        ss = s.step.values - 35
        for lv in LV:
            f_s = np.bincount(sidx, wi * flag[(sh, lv)], 15)
            a_s = np.bincount(ss, v * s[f'flagged_{LVTXT[lv]}'].values, 15)
            for k in names:
                e_s = np.bincount(ss, v * ev[(sh, lv, k)], 15)
                o = e_s.sum() / a_s.sum() if a_s.sum() else 0.0
                rate = np.divide(e_s, a_s, out=np.full(15, o), where=a_s > 0)
                out.append((f_s * (1 - rate)).sum() / wi.sum())
        return out

    Asm = ClusterSampler(d.step, cl)
    ci = []
    for sh in ('v2x4', 'v2r2', 'csxgb'):
        names = KEY[sh] + [k + ' [<=10]' for k in KEY[sh]]
        pt = stat(sh, np.ones(len(d.y)), np.ones(len(SUB[sh])), names)
        rng = np.random.RandomState(1)
        D = np.array([stat(sh, Asm.counts(rng), samp[sh].counts(rng), names) for _ in range(NB)])
        col = {(lv, k): i * len(names) + j for i, lv in enumerate(LV) for j, k in enumerate(names)}
        for lv in LV:
            for k in names:
                x = D[:, col[(lv, k)]]
                ci.append({'quantity': 'recall after attack', 'model': MODELS[sh][0], 'level': LVTXT[lv], 'set': k, 'estimate': pt[col[(lv, k)]],
                           'ci_low': np.percentile(x, 2.5), 'ci_high': np.percentile(x, 97.5)})
                m = (T.model == MODELS[sh][0]) & (T.level == LVTXT[lv]) & (T.attack == k)
                if m.any():
                    assert m.sum() == 1 and abs(T[m].recall_after.iloc[0] - pt[col[(lv, k)]]) < 1e-12
                    T.loc[m, 'interval_95_low'], T.loc[m, 'interval_95_high'] = ci[-1]['ci_low'], ci[-1]['ci_high']
            for k1, k2 in zip(KEY[sh][1:], KEY[sh][:-1]):
                x = D[:, col[(lv, k1)]] - D[:, col[(lv, k2)]]
                ci.append({'quantity': 'change of recall after attack', 'model': MODELS[sh][0], 'level': LVTXT[lv], 'set': f'{k1[:3]} minus {k2[:3]}',
                           'estimate': pt[col[(lv, k1)]] - pt[col[(lv, k2)]], 'ci_low': np.percentile(x, 2.5), 'ci_high': np.percentile(x, 97.5)})
    old = pd.read_csv(os.path.join(V15, 'adaptive_intervals.csv'))
    for q, k in (('strongest of the earlier attacks (a)', '(a) non-adaptive'), ('strongest of all attacks (b)', '(b) with the task-14 attacks')):
        for lv in LV:
            o = old[(old.quantity == q) & (old.level == LVTXT[lv])].iloc[0]
            n = [x for x in ci if x['quantity'] == 'recall after attack' and x['model'] == 'V2_r2 alone' and x['level'] == LVTXT[lv] and x['set'] == k][0]
            assert all(abs(o[c] - n[c]) < 1e-12 for c in ('estimate', 'ci_low', 'ci_high'))
    print('V2_r2 alone, (a) and (b): estimates and intervals equal the saved task-14 values')
    names = KEY['v2r2'] + [k + ' [<=10]' for k in KEY['v2r2']]
    one = np.ones(len(d.y))
    p4, p2 = stat('v2x4', one, np.ones(100), names), stat('v2r2', one, np.ones(100), names)
    rng = np.random.RandomState(1)
    D = []
    for _ in range(NB):
        w = Asm.counts(rng)
        D.append(np.subtract(stat('v2x4', w, samp['v2x4'].counts(rng), names), stat('v2r2', w, samp['v2r2'].counts(rng), names)))
    D = np.array(D)
    for i, lv in enumerate(LV):
        for j, k in enumerate(names):
            c = i * len(names) + j
            ci.append({'quantity': 'difference of recall after attack', 'model': 'V2_x4 minus V2_r2 alone', 'level': LVTXT[lv], 'set': k,
                       'estimate': p4[c] - p2[c], 'ci_low': np.percentile(D[:, c], 2.5), 'ci_high': np.percentile(D[:, c], 97.5)})
    # ---- rows in both subsets: the same addresses under the same attacks
    both = SUB['v2x4'].index.intersection(SUB['v2r2'].index)
    ov = []
    for lv in LV:
        c = LVTXT[lv]
        q = set(both[SUB['v2x4'].loc[both, f'flagged_{c}'].values & SUB['v2r2'].loc[both, f'flagged_{c}'].values])
        for k in KEY['v2r2']:
            a, b = E[('v2x4', lv, k)] & q, E[('v2r2', lv, k)] & q
            ov.append({'level': c, 'set': k, 'rows_in_both_subsets_flagged_by_both': len(q), 'evaded_V2_x4': len(a), 'evaded_V2_r2': len(b),
                       'evaded_both': len(a & b), 'only_V2_x4': len(a - b), 'only_V2_r2': len(b - a)})
    # ---- operation mix
    M = []
    for (lab, n), L in mix.items():
        c, e1 = Counter(o['op'] for p in L for o in p), Counter(o['op'] for p in L for o in p if 'ext' in o and o.get('gen') != 2)
        e2 = Counter(o['op'] for p in L for o in p if o.get('gen') == 2)
        for k in ('A1', 'A2', 'A3', 'A4', 'A5', 'A6'):
            M.append({'model': lab, 'attack': n, 'successful_plans': len(L), 'operation': k, 'count': c[k], 'share': c[k] / sum(c.values()),
                      'task14_values': e1[k], 'second_generation_values': e2[k]})
    o = T.astype(object)
    o.where(o.notna(), 'not applicable').to_csv(outs[0], index=False)
    pd.DataFrame(rows).to_csv(outs[1], index=False)
    pd.DataFrame(ci).to_csv(outs[2], index=False)
    pd.DataFrame(steps).to_csv(outs[3], index=False)
    pd.DataFrame(M).to_csv(outs[4], index=False)
    pd.DataFrame(ov).to_csv(outs[5], index=False)
    print(T.drop(columns=['threshold']).round(4).to_string())
    for x in (ci, ov):
        print(pd.DataFrame(x).round(4).to_string())


if __name__ == '__main__':
    main()

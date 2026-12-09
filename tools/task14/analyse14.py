# -*- coding: utf-8 -*-
# Task 14, step 4. Subset rows flagged at each level; success at level t: lowest true max score < t.
#   earlier attacks: the flags of subset.csv (S1-S3 task 8, S4 Q = 1,000 task 10, S4 Q = 5,000 and wide beam task 13);
#   strongest of several attacks: a row is evaded if any of them evades it;
#   recall after attack: src\final\evalcommon.recall_after (task 8: per-step success rate on the sampled flagged rows times the flagged
#   illicit test rows of the step; a step without a sampled row takes the overall rate), with the subset as the sample;
#   intervals: cluster bootstrap of task 9 (tools\task09\bootstrap_cluster: clusters, ClusterSampler, imported; all test rows and the
#   sampled rows resampled independently, groups within each step), 10,000 resamples, RandomState(1), the same resamples for (a), (b)
#   and their difference.
# queries: all states whose true score was asked, failed rows included; queries_to_evade: until the end of the depth at which the lowest
# score first fell below the threshold. Fee and new transactions: of the returned (lowest-score) state, as in task 8.
# Output: data\v15\adaptive_attacks.csv, adaptive_attacks_rows.csv, operation_mix.csv, adaptive_intervals.csv. Refuses to overwrite.
import json
import os
import sys
from collections import Counter

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task14')
from t14 import ATTACKS, LV, LVTXT, ROBUST, SUBSET, TARGET, V14, V15, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

NB = 10000
OLD = ('S1', 'S2', 'S3', 'S4 Q=1000', 'S4 Q=5000', 'wide beam')
P1, P2, P3 = 'part 1: broader search', 'part 2: defence-aware', 'part 3: surrogate-guided'
RUNS = {TARGET: {P1: 'p1_v2r2', P2: 'p2_v2r2', P3: 'p3_v2r2'}, 'CS-XGB': {P3: 'p3_csxgb'}}
PRE = {TARGET: '', 'CS-XGB': 'csxgb_'}


def load(run):
    d = os.path.join(ATTACKS, run)
    a = pd.read_csv(os.path.join(d, 'attacks.csv')).set_index('tree_index')
    h = [json.loads(x) for x in open(os.path.join(d, 'history.jsonl'), encoding='utf-8')]
    a['depth_log'] = a.attack_id.map({x['attack_id']: x['history'] for x in h})
    a['depths'] = a.depth_log.map(len)
    return a


def q_to(hist, t):
    n = 1
    for x in hist:
        n += x.get('asked', x['expansions'])
        if x['best_so_far'] < t:
            return n
    return np.nan


def main():
    outs = [os.path.join(V15, f) for f in ('adaptive_attacks.csv', 'adaptive_attacks_rows.csv', 'operation_mix.csv',
                                           'adaptive_intervals.csv')]
    refuse_if_exists(*outs)
    from bootstrap_cluster import ClusterSampler, clusters
    from final.evalcommon import Data, recall_after
    d = Data()
    z = np.load(os.path.join(ROBUST, 'eval', 'base_scores.npz'), allow_pickle=True)
    s = pd.read_csv(SUBSET).set_index('tree_index', drop=False)
    s.index.name = None
    tab, rows, mix, E = [], [], [], {}
    succ_ops = {}
    for lab, runs in RUNS.items():
        pre = PRE[lab]
        sc = s.score_clean if lab == TARGET else s.score_clean_csxgb
        A = {n: load(r) for n, r in runs.items()}
        for n, a in A.items():
            assert set(a.index) == set(s.index), n
            assert np.abs(a.score_initial - sc.loc[a.index]).max() < 1e-12
        for lv in LV:
            t, c = d.thr[(lab, lv)], LVTXT[lv]
            fl = s.index[s[f'{pre}flagged_{c}']]

            def line(name, ev, **kw):
                ev = set(ev)
                x = s[['step', 'address', 'tree_index']].copy()
                x['score_clean'] = sc
                x['c'] = np.where(x.tree_index.isin(ev), -np.inf, np.inf)
                rb, ra, su, n, _ = recall_after(d, d.test_score(lab), x, 'c', t)
                assert n == len(fl) and ev <= set(fl)
                E[(lab, lv, name)] = ev
                tab.append({'model': lab, 'level': c, 'threshold': t, 'attack': name, 'attacked_rows': n, 'evaded_rows': len(ev),
                            'success': su, 'recall_before': rb, 'recall_after_extrapolated': ra, **kw})

            for o in OLD:
                line(o, s.index[s[f'{pre}{o}_{c}']])
            old = set().union(*[E[(lab, lv, o)] for o in OLD])
            line('strongest of the earlier attacks (a)', old)
            new = set()
            for n, a in A.items():
                r = a.loc[fl]
                ok = r.score_min < t
                ev = set(r.index[ok])
                new |= ev
                qe = [q_to(h, t) for h in r.depth_log[ok]]
                f = r[~ok].stop.value_counts()
                nf = int((~ok).sum())
                line(n, ev, mean_queries=r.queries.mean(), median_queries=r.queries.median(),
                     mean_queries_of_successes=r.queries[ok].mean(), median_queries_of_successes=r.queries[ok].median(),
                     mean_queries_to_evade=np.mean(qe) if qe else np.nan, median_queries_to_evade=np.median(qe) if qe else np.nan,
                     mean_fee_BTC=r.extra_fee_sat[ok].mean() / 1e8, mean_new_transactions=r.n_new_tx[ok].mean(),
                     mean_operations=r.iterations[ok].mean(), mean_new_addresses=r.new_addresses[ok].map(lambda x: len(json.loads(x))).mean(),
                     evaded_by_no_earlier_attack=len(ev - old), evaded_before_but_not_now=len(old - ev), failed_rows=nf,
                     failed_stopped_on_patience=f.get('patience', 0) / nf if nf else np.nan,
                     failed_stopped_on_depth_limit=f.get('max depth', 0) / nf if nf else np.nan,
                     failed_no_feasible_change_left=f.get('no feasible expansion', 0) / nf if nf else np.nan,
                     mean_depths=r.depths.mean(), max_depths=r.depths.max())
            line('strongest of the new attacks', new, evaded_by_no_earlier_attack=len(new - old))
            line('strongest of all attacks (b)', old | new, evaded_by_no_earlier_attack=len(new - old))
        for n, a in A.items():
            for i, r in a.iterrows():
                rec = {'model': lab, 'attack': n, 'step': r.step, 'group': s.group[i], 'address': r.address, 'tree_index': i,
                       'score_clean': r.score_initial, 'score_min': r.score_min}
                for lv in LV:
                    c = LVTXT[lv]
                    f = bool(s.loc[i, f'{pre}flagged_{c}'])
                    rec[f'flagged_{c}'] = f
                    rec[f'evaded_{c}'] = bool(f and r.score_min < d.thr[(lab, lv)])
                    rec[f'evaded_before_{c}'] = i in E[(lab, lv, 'strongest of the earlier attacks (a)')]
                any_ = any(rec[f'evaded_{LVTXT[lv]}'] for lv in LV)
                ops = json.loads(r.ops)
                rec.update({'stop': {'max depth': 'depth limit', 'below floor': 'floor (success at every level)'}.get(r.stop, r.stop),
                            'queries': r.queries, 'depths': r.depths, 'fee_sat': r.extra_fee_sat, 'new_transactions': r.n_new_tx,
                            'new_addresses': len(json.loads(r.new_addresses)), 'operations': len(ops),
                            'operations_outside_training_grid': sum('ext' in o for o in ops), 'run': runs[n], 'attack_id': r.attack_id,
                            'seconds': r.seconds, 'operation_list': json.dumps(ops) if any_ else ''})
                rows.append(rec)
                if any_:
                    succ_ops.setdefault((lab, n), []).append(ops)
        corr = {n: [x['corr_pred_true'] for h in a.depth_log for x in h if x.get('corr_pred_true') is not None] for n, a in A.items()}
        for n, v in corr.items():
            if v:
                print(lab, n, 'correlation predicted change / true logit over the candidates of a depth: median', np.median(v).round(3),
                      'quartiles', np.percentile(v, [25, 75]).round(3), 'depths', len(v))
    # ---- operation mix
    fm = pd.read_csv(os.path.join(V15, 'faat_training_attack_mix.csv'))
    fm = fm[fm.parameter == 'share of all operations']
    n_f = fm['count'].sum()
    for r in fm.itertuples():
        mix.append({'attacks': 'FAAT training attacks', 'operation': r.operation, 'count': r.count if not callable(r.count) else None,
                    'share': r.share, 'outside_training_grid': 0})
    for x, v in zip([m for m in mix], fm['count']):
        x['count'] = int(v)
    for (lab, n), L in succ_ops.items():
        c = Counter(o['op'] for ops in L for o in ops)
        e = Counter(o['op'] for ops in L for o in ops if 'ext' in o)
        tot = sum(c.values())
        for k in ('A1', 'A2', 'A3', 'A4', 'A5', 'A6'):
            mix.append({'attacks': f'{lab}, {n}, {len(L)} successful', 'operation': k, 'count': c[k], 'share': c[k] / tot,
                        'outside_training_grid': e[k]})
        print(lab, n, 'kinds of values outside the grid', Counter((o['op'], o['ext']) for ops in L for o in ops if 'ext' in o).most_common(),
              'attacks with at least one', sum(any('ext' in o for o in ops) for ops in L), 'of', len(L))
    # ---- bootstrap (V2_r2 alone)
    y, step, tree = d.y, d.step, d.tree_index[d.test]
    ill = y == 1
    cl = clusters(step, z['address'][d.test])
    assert (pd.Series(cl, index=tree).loc[s.index].values == s.group.values).all()
    Asm, Ssm = ClusterSampler(step, cl), ClusterSampler(s.step.values, s.group.values)
    sidx, ss = step - 35, s.step.values - 35
    keys = ['strongest of the earlier attacks (a)', 'strongest of all attacks (b)']
    flag = {lv: (d.test_score(TARGET) >= d.thr[(TARGET, lv)]) & ill for lv in LV}
    att = {lv: s[f'flagged_{LVTXT[lv]}'].values.astype(float) for lv in LV}
    ev = {(lv, k): s.index.isin(E[(TARGET, lv, k)]).astype(float) for lv in LV for k in keys}

    def stat(w, v):
        out = []
        wi = w * ill
        for lv in LV:
            f_s = np.bincount(sidx, wi * flag[lv], 15)
            a_s = np.bincount(ss, v * att[lv], 15)
            for k in keys:
                e_s = np.bincount(ss, v * ev[(lv, k)], 15)
                o = e_s.sum() / a_s.sum() if a_s.sum() else 0.0
                rate = np.divide(e_s, a_s, out=np.full(15, o), where=a_s > 0)
                out.append((f_s * (1 - rate)).sum() / wi.sum())
        return out

    pt = stat(np.ones(len(y)), np.ones(len(s)))
    T = pd.DataFrame(tab)
    q = T[(T.model == TARGET)].set_index(['level', 'attack']).recall_after_extrapolated
    j = 0
    for lv in LV:
        for k in keys:
            assert abs(q[(LVTXT[lv], k)] - pt[j]) < 1e-12
            j += 1
    rng = np.random.RandomState(1)
    D = np.array([stat(Asm.counts(rng), Ssm.counts(rng)) for _ in range(NB)])
    ci = []
    for i, lv in enumerate(LV):
        a, b = D[:, 2 * i], D[:, 2 * i + 1]
        for nm, v, p in ((keys[0], a, pt[2 * i]), (keys[1], b, pt[2 * i + 1]), ('difference (b) - (a)', b - a, pt[2 * i + 1] - pt[2 * i])):
            lo, hi = np.percentile(v, [2.5, 97.5])
            ci.append({'model': TARGET, 'level': LVTXT[lv], 'quantity': nm, 'estimate': p, 'ci_low': lo, 'ci_high': hi, 'resamples': NB,
                       'seed': 1})
            m = (T.model == TARGET) & (T.level == LVTXT[lv]) & (T.attack == nm)
            T.loc[m, 'interval_95_low'], T.loc[m, 'interval_95_high'] = lo, hi
    # ---- the same attacks on the whole 500-row sample (task 13), for the comparison with 0.494
    st = pd.read_csv(os.path.join(V14, 'strong_attacks.csv'))
    print(st[(st.model == TARGET) & (st.attack == 'strongest of all')][['level', 'recall_after']].to_string())
    new_attacks = set(RUNS[TARGET])
    o = T.astype(object)
    for c in T.columns[T.isna().any()]:
        m = T[c].isna()
        is_new = T.attack.isin(new_attacks)
        o.loc[m & is_new & (T.evaded_rows == 0), c] = 'not available (no success)'
        o.loc[m & is_new & (T.evaded_rows > 0) & c.startswith('failed'), c] = 'not available (no failed row)'
    o.where(o.notna(), 'not applicable').to_csv(outs[0], index=False)
    pd.DataFrame(rows).to_csv(outs[1], index=False)
    M = pd.DataFrame(mix)
    M.to_csv(outs[2], index=False)
    pd.DataFrame(ci).to_csv(outs[3], index=False)
    pd.set_option('display.width', 320, 'display.max_columns', 60)
    print(T.drop(columns=['threshold']).round(4).to_string())
    print(M.pivot_table(index='attacks', columns='operation', values='share').round(3).to_string())
    print(M.pivot_table(index='attacks', columns='operation', values='outside_training_grid').to_string())
    print(pd.DataFrame(ci).round(4).to_string())


if __name__ == '__main__':
    main()

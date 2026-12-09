# -*- coding: utf-8 -*-
# Task 13, part 2: the wide beam and S4 with Q = 5,000 on the task-8 sample of 500 rows, with the saved S1-S3 (task 8) and S4
# (task 10) runs. Recall after attack: src\final\evalcommon.recall_after (per step, as task 8). The check that Q = 200 and
# Q = 1,000 of the new stream reproduce the saved task-10 S4 attacks is in strong_attacks_s4_check.csv.
# Fee: S1-S3 and the wide beam = fee of the state returned by the search (floor stop); S4 = fee of the first change that is not
# flagged. Strongest of several attacks: a row is evaded if any of them evades it (no fee or queries are given).
# Output: data\v14\strong_attacks.csv, strong_attacks_rows.csv, strong_attacks_s4_check.csv. Refuses to overwrite.
# Usage: python analyse_strong.py [--no-s4]
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task13')
from t13 import ATTACKS, LV, LVTXT, MODELS, REVIEW, TARGETS, V14, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

QS = (200, 1000, 2000, 5000)
OLD = ('S1', 'S2', 'S3', 'S4 Q=1000')
CMP = ('success', 'queries', 'score_min', 'iterations', 'n_new_tx', 'extra_fee_sat', 'net_fee_change_sat', 'new_addresses', 'ops')


def s4_check(lab, sh, new):
    # the new attacks cut at Q against the saved ones (Q = 1,000: the saved run; Q = 200: both cut)
    old = pd.read_csv(os.path.join(REVIEW, 'attacks', f's4_{sh}_K10', 'attacks.csv')).set_index(['level', 'tree_index'])
    n = new.set_index(['level', 'tree_index'])
    assert set(old.index) == set(n.index)
    n = n.loc[old.index]
    out = []
    for Q in (200, 1000):
        so, sn = old.success & (old.queries <= Q), n.success & (n.queries <= Q)
        both = (so & sn).values
        r = {'model': lab, 'Q': Q, 'attacks': len(old), 'threshold_differs': int((old.threshold != n.threshold).sum()),
             'evaded_saved': int(so.sum()), 'evaded_new': int(sn.sum()), 'decision_differs': int((so != sn).sum())}
        for c in CMP[1:]:
            r[c + '_differs'] = int((old[c].values[both] != n[c].values[both]).sum())
        # failed attacks: both streams must have reached Q, or both ended early at the same length
        fo = np.minimum(old.queries.values, Q)[~both]
        r['queries_of_failed_differ'] = int((fo != np.minimum(n.queries.values, Q)[~both]).sum())
        r['identical'] = not any(v for k, v in r.items() if k.endswith('differs') or k.endswith('differ'))
        out.append(r)
    # the saved edges and donors of the successful attacks
    for f in ('edges.csv', 'donors.csv'):
        eo = pd.read_csv(os.path.join(REVIEW, 'attacks', f's4_{sh}_K10', f))
        en = pd.read_csv(os.path.join(ATTACKS, f's4_{sh}_K10', f))
        ok = old.success
        mo = {a: k for k, a in zip(old.index[ok], old.attack_id[ok])}
        mn = {n.attack_id[k]: k for k in old.index[ok]}
        eo, en = eo[eo.attack_id.isin(list(mo))].copy(), en[en.attack_id.isin(list(mn))].copy()
        eo['k'], en['k'] = eo.attack_id.map(mo).astype(str), en.attack_id.map(mn).astype(str)
        x, w = [e.drop(columns='attack_id').fillna('').astype(str) for e in (eo, en)]
        x, w = [e.sort_values(list(e.columns)).reset_index(drop=True) for e in (x, w)]
        out[-1][f.replace('.csv', '_identical')] = bool(x.shape == w.shape and (x.values == w.values).all())
    return out


def main():
    outs = [os.path.join(V14, f'strong_attacks{x}.csv') for x in ('', '_rows', '_s4_check')]
    refuse_if_exists(*outs)
    from final.evalcommon import Data, recall_after
    has_s4 = '--no-s4' not in sys.argv
    d = Data()
    table, long, check = [], [], []
    for lab, (sh, _) in MODELS.items():
        rows = d.sample[['step', 'address', 'tree_index']].reset_index(drop=True)
        rows['score_clean'] = pd.Series(d.scores[lab], index=d.tree_index).loc[rows.tree_index.values].values
        tg = pd.read_csv(os.path.join(TARGETS, f'samp_{sh}.csv'))
        runs = {S: pd.read_csv(os.path.join(d.run_dir(lab, S), 'attacks.csv')) for S in ('S1', 'S2', 'S3')}
        runs['wide beam'] = pd.read_csv(os.path.join(ATTACKS, f'wide_{sh}', 'attacks.csv'))
        for S, a in runs.items():
            runs[S] = a.merge(rows[['step', 'address', 'tree_index']], on=['step', 'address'], suffixes=('_f', '')).set_index(
                'tree_index')
            assert len(runs[S]) == len(a) and set(runs[S].index) == set(tg.tree_index)
        s4 = {}
        if has_s4:
            new = pd.read_csv(os.path.join(ATTACKS, f's4_{sh}_K10', 'attacks.csv'))
            check += s4_check(lab, sh, new)
            s4 = {lv: new[new.level == lv].set_index('tree_index') for lv in LV}
        sc = d.test_score(lab)
        for lv in LV:
            t = d.thr[(lab, lv)]
            fl = rows[rows.score_clean >= t].tree_index.values
            E = {}

            def add(name, ev, q=None, qs=None, fee=None, extra=None):
                # ev: evaded rows (set of tree_index); q: queries of every attacked row; fee: of the evaded rows
                E[name] = set(ev)
                x = rows.copy()
                x['c'] = np.where(x.tree_index.isin(E[name]), -np.inf, np.inf)
                rb, ra, succ, n, _ = recall_after(d, sc, x, 'c', t)
                assert n == len(fl) and E[name] <= set(fl)
                table.append({'model': lab, 'level': LVTXT[lv], 'threshold': t, 'attack': name, 'attacked_rows': n,
                              'evaded_rows': len(E[name]), 'success': succ, 'recall_before': rb, 'recall_after': ra,
                              'mean_queries': np.mean(q) if q is not None else np.nan,
                              'mean_queries_of_successes': np.mean(qs) if qs is not None and len(qs) else np.nan,
                              'mean_fee_BTC': np.mean(fee) / 1e8 if fee is not None and len(fee) else np.nan, **(extra or {})})

            for S, a in runs.items():
                r = a.loc[fl]
                ok = r.score_min < t
                add(S, r.index[ok], r.queries, r.queries[ok], r.extra_fee_sat[ok])
                if S == 'wide beam':
                    for i, x in r.iterrows():
                        long.append({'model': lab, 'level': LVTXT[lv], 'attack': S, 'Q': np.nan, 'step': x.step, 'address': x.address,
                                     'tree_index': i, 'score_clean': x.score_clean, 'evaded': x.score_min < t, 'score_min':
                                     x.score_min, 'queries': x.queries, 'extra_fee_sat': x.extra_fee_sat, 'n_new_tx': x.n_new_tx,
                                     'iterations': x.iterations, 'stop': x.stop, 'attack_id': x.attack_id})
            if not has_s4:
                old = pd.read_csv(os.path.join(REVIEW, 'attacks', f's4_{sh}_K10', 'attacks.csv'))
                s4[lv] = old[old.level == lv].set_index('tree_index')
            r = s4[lv].loc[fl]
            for Q in (QS if has_s4 else QS[:2]):
                ok = r.success & (r.queries <= Q)
                add(f'S4 Q={Q}', r.index[ok], np.minimum(r.queries, Q), r.queries[ok], r.extra_fee_sat[ok],
                    {'streams_ended_early': int((r.stream_ended & (r.queries < Q)).sum())})
            for i, x in (r.iterrows() if has_s4 else ()):
                long.append({'model': lab, 'level': LVTXT[lv], 'attack': 'S4 Q=5000', 'Q': 5000, 'step': x.step, 'address': x.address,
                             'tree_index': i, 'score_clean': x.score_initial, 'evaded': bool(x.success), 'score_min': x.score_min,
                             'queries': x.queries, 'extra_fee_sat': x.extra_fee_sat, 'n_new_tx': x.n_new_tx,
                             'iterations': x.iterations, 'stop': 'evaded' if x.success else 'stream ended' if x.stream_ended else
                             'Q reached', 'attack_id': x.attack_id})
            o123 = E['S1'] | E['S2'] | E['S3']
            old = o123 | E['S4 Q=1000']
            wide = E['wide beam']
            s5 = E['S4 Q=5000'] if has_s4 else set()
            add('strongest of S1-S3', o123)
            add('strongest before task 13 (S1-S3, S4 Q=1000)', old)
            add('strongest of all', old | wide | s5, extra={
                'only_new_attacks': len((wide | s5) - old), 'only_wide_beam': len(wide - old - s5), 'only_S4_Q5000': len(s5 - old - wide),
                'both_new_not_old': len((wide & s5) - old), 'evaded_by_S2_not_by_wide_beam': len(E['S2'] - wide),
                'evaded_by_wide_beam_not_by_S2': len(wide - E['S2'])})
            for x in long:
                if x['model'] == lab and x['level'] == LVTXT[lv]:
                    x['evaded_before_task_13'] = x['tree_index'] in old
    # the saved task-10 table (data\review\eval\step5.csv) gives the same S1-S4 values
    s5f = pd.read_csv(os.path.join(REVIEW, 'eval', 'step5.csv'))
    tb = pd.DataFrame(table)
    nck = 0
    for r in tb.itertuples():
        st = {'strongest of S1-S3': 'best'}.get(r.attack, r.attack)
        q = s5f[(s5f.model == r.model) & (s5f.setting == st) & (s5f.level.map(LVTXT) == r.level)]
        if len(q):
            assert abs(q.recall_after.iloc[0] - r.recall_after) < 1e-12, (r, q)
            nck += 1
    print(nck, 'table lines equal the saved task-10 table')
    # a fee or query mean over successes needs a success; the other empty cells do not apply to the attack
    o = tb.astype(object)
    for c in ('mean_fee_BTC', 'mean_queries_of_successes'):
        o.loc[(tb.evaded_rows == 0) & ~tb.attack.str.startswith('strongest'), c] = 'not available (no success)'
    o.where(o.notna(), 'not applicable').to_csv(outs[0], index=False)
    o = pd.DataFrame(long).astype(object)
    o.where(o.notna(), 'not applicable').to_csv(outs[1], index=False)
    pd.DataFrame(check).fillna('see Q=1000').to_csv(outs[2], index=False)
    pd.set_option('display.width', 300, 'display.max_columns', 50)
    print(tb.round(4).to_string(), '\n')
    print(pd.DataFrame(check).T.to_string())


if __name__ == '__main__':
    main()

# -*- coding: utf-8 -*-
# Task 15, step 9: the combined table reports\task_15_summary.csv (rows = model, attack and level), with cluster intervals for every single
# attack too. The resamples are those of analyse15.py (same generator, same order), so the intervals of the sets must equal
# data\v16\subset_intervals.csv (checked). Refuses to overwrite.
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task15')
from t15 import LV, LVTXT, MODELS, V16, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import analyse15 as A  # noqa: E402
from data15 import load  # noqa: E402

OUT = r'D:\BitcoinAML_SGNN\reports\task_15_summary.csv'


def main():
    refuse_if_exists(OUT)
    from bootstrap_cluster import ClusterSampler
    d, cl = load()
    ill, sidx = d.y == 1, d.step - 35
    cm = pd.read_csv(os.path.join(V16, 'clean_metrics.csv'))
    cm = cm[cm.period.str.startswith('35-49')].set_index(['model', 'level'])
    ci = pd.read_csv(os.path.join(V16, 'subset_intervals.csv'))
    ci = ci[ci.quantity == 'recall after attack'].set_index(['model', 'level', 'set'])
    T = pd.read_csv(os.path.join(V16, 'subset_attacks.csv')).set_index(['model', 'level', 'attack'])
    full = pd.read_csv(os.path.join(V16, 'full_population.csv'))
    Asm, out, nchk = ClusterSampler(d.step, cl), [], 0
    for sh in A.RUNS:
        lab = MODELS[sh][0]
        s = A.subset(sh)
        ss = s.step.values - 35
        one = np.eye(15)[ss]
        samp = ClusterSampler(s.step.values, s.group.values)
        cols, lvl, ev = [], [], []
        runs = {n: A.run(sh, n, s) for n in A.RUNS[sh]}
        for i, lv in enumerate(LV):
            t = d.thr[(lab, lv)]
            fl = s[f'flagged_{LVTXT[lv]}'].values
            E = {}
            for n, r in runs.items():
                r = r[lv].reindex(s.index)
                ok = (r.ok.fillna(False).astype(bool) if n.startswith('S4') else r.score_min < t).values & fl
                E[n], E[n + ' [<=10]'] = ok, ok & (r.n_addr <= 10).values
            for k, names in A.SETS.items():
                if k.startswith('(c)') and sh == 'csxgb':
                    continue
                for x in ('', ' [<=10]'):
                    E[k + x] = np.any([E[n + x] for n in names if n in runs], axis=0)
            for k, v in E.items():
                cols.append((lv, k)), lvl.append(i), ev.append(v)
        ev, lvl = np.array(ev, float).T, np.array(lvl)
        F = np.array([s[f'flagged_{LVTXT[lv]}'].values for lv in LV], float).T
        G = [(d.test_score(lab) >= d.thr[(lab, lv)]) & ill for lv in LV]

        def stat(w, v):
            fs = np.array([np.bincount(sidx, w * g, 15) for g in G]).T[:, lvl]
            a = (one.T @ (v[:, None] * F))[:, lvl]
            e = one.T @ (v[:, None] * ev)
            tot = a.sum(0)
            o = np.divide(e.sum(0), tot, out=np.zeros(len(lvl)), where=tot > 0)
            rate = np.where(a > 0, e / np.where(a > 0, a, 1), o)
            return (fs * (1 - rate)).sum(0) / (w * ill).sum()

        pt = stat(np.ones(len(d.y)), np.ones(len(s)))
        rng = np.random.RandomState(1)
        D = np.empty((A.NB, len(cols)))
        for b in range(A.NB):
            w = Asm.counts(rng)
            D[b] = stat(w, samp.counts(rng))
        lo, hi = np.percentile(D, [2.5, 97.5], axis=0)
        for lv in LV:
            c, m = LVTXT[lv], cm.loc[(lab, LVTXT[lv])]
            base = {'model': lab, 'level': c, 'clean_F1': m.F1, 'test_FPR': m.test_FPR, 'recall_before': m.recall}
            out.append({**base, 'attack': 'none (clean)', 'rows': 'all 5,023 illicit test rows', 'success': np.nan, 'recall_after': np.nan})
            for r in full[(full.model == lab) & (full.level == c)].itertuples():
                out.append({**base, 'attack': r.attack, 'rows': 'every flagged illicit test row', 'attacked_rows': r.attacked_rows,
                            'evaded_rows': r.evaded_rows, 'success': r.success, 'recall_after': r.recall_after,
                            'interval_low': r.interval_95_low, 'interval_high': r.interval_95_high})
            for j, (l2, k) in enumerate(cols):
                if l2 != lv:
                    continue
                n, e = int(F[:, LV.index(lv)].sum()), int(ev[:, j].sum())
                kb, f10 = k.replace(' [<=10]', ''), k.endswith('[<=10]')
                t = T.loc[(lab, c, kb)]
                assert e == int(float(t.evaded_rows_at_most_10_addresses if f10 else t.evaded_rows))
                assert abs(pt[j] - float(t.recall_after_at_most_10_addresses if f10 else t.recall_after)) < 1e-12
                if (lab, c, k) in ci.index:
                    q = ci.loc[(lab, c, k)]
                    assert abs(q.ci_low - lo[j]) < 1e-12 and abs(q.ci_high - hi[j]) < 1e-12
                    nchk += 1
                out.append({**base, 'attack': kb + (' (only successes with at most 10 new addresses)' if f10 else ''), 'rows': '100-row subset',
                            'attacked_rows': n, 'evaded_rows': e, 'success': e / n, 'recall_after': pt[j], 'interval_low': lo[j], 'interval_high': hi[j]})
        print(lab, 'done', flush=True)
    o = pd.DataFrame(out)[['model', 'attack', 'rows', 'level', 'clean_F1', 'test_FPR', 'recall_before', 'attacked_rows', 'evaded_rows', 'success',
                           'recall_after', 'interval_low', 'interval_high']]
    o = o.astype(object)
    for c in ('attacked_rows', 'evaded_rows'):
        o[c] = o[c].map(lambda v: v if pd.isna(v) else int(v))
    o.where(o.notna() & (o != 'not applicable'), 'not applicable').to_csv(OUT, index=False)
    print(len(o), 'rows;', nchk, 'set intervals equal the saved ones')


if __name__ == '__main__':
    main()

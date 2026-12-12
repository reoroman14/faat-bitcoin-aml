# -*- coding: utf-8 -*-
# Task 21: false-alarm rates on changed licit addresses (validation for the selection rule, test for the curve) and natural licit patterns.
# The rate computation is a copy of tools\task20\far20.far (generalised: any change set, any model list and any pairs).
#   python far21.py val
#       part B: the validation changes (data\v21\val_draws: 2,000 licit validation addresses x seeds 21-23). Models: CS-XGBoost, V2-FAAT,
#       and licit ratio 0 (V2-FAAT-solo), 0.10, 0.25, 0.50, 1 (V2-FAAT-bal), seeds 1-3. Then the selection rule, fixed in advance: r* = the
#       smallest ratio in {0, 0.1, 0.25, 0.5, 1} whose mean validation false-alarm rate at 1% over seeds 1-3 is not higher than that of
#       CS-XGBoost; if none, the ratio with the lowest mean (and this is said). Output: data\v21\far_val.csv, far_val_differences.csv,
#       selection.csv. Nothing of the test rows is used.
#   python far21.py test <t19|heldout>
#       part C2: the task-19 changes (data\v20\p2_t19_rebuilt, checked again against data\v19\p3_draws) or the task-20 held-out changes
#       (data\v20\p2_heldout), all P2 models and seeds. Pairs: the selected ratio (seed 1) minus CS-XGBoost and minus V2-FAAT.
#       Output: data\v21\far_P2_<changes>.csv, _differences.csv
#   python far21.py p3 <t19|heldout>
#       part D: the rebuilt task-20 P3 changes (data\v21\p3_<changes>_rebuilt); CS-XGBoost-P3, V2-FAAT-solo-P3, the selected ratio on P3
#       and V2-FAAT-bal-P3; pairs: the selected ratio minus each of the others. Output: data\v21\far_P3_<changes>.csv, _differences.csv
#   python far21.py natural <P2|P3>
#       the four groups of task 19 part 3 (tools\task19\p3.natural_groups) on the unchanged licit test rows. Output: data\v21\natural_<split>.csv
# Intervals: bootstrap over addresses, 10,000 resamples, RandomState(1), the draws of an address stay together (task 19 part 3).
# Refuses to overwrite.
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task21')
from ev21 import address_weights, base, model_scores, p2_models  # noqa: E402
from t21 import LV, LVTXT, RATIO_VALUE, ROOT, SEEDS, V19, V20, V21, key_of, load_model, refuse_if_exists, thresholds  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OPS = ('A1', 'A2', 'A3', 'A4', 'A5', 'A6')


def selected():
    s = pd.read_csv(os.path.join(V21, 'selection.csv'))
    return s[s.row == 'selected'].variant.iloc[0]


def p3_models():
    v = selected()
    m = {'csxgb_p3': ('CS-XGBoost', None, None), 'v2r2_p3': ('V2-FAAT-solo (licit ratio 0)', 0.0, None)}
    if v not in ('solo', 'bal'):
        m[key_of(v, 2, 1, 'P3')] = (f'FAAT, licit ratio {RATIO_VALUE[v]:.2f}', RATIO_VALUE[v], 1)
    m[key_of('bal', 2, 1, 'P3')] = ('V2-FAAT-bal (licit ratio 1)', 1.0, 1)
    return m


def label(k, models):
    n, _, s = models[k]
    return n if s is None else f'{n} (seed {s})'


def rates(tag, src, models, pairs, outs, check_t19=False, means=None):
    refuse_if_exists(*outs)
    d = pd.read_csv(os.path.join(src, 'draws.csv'))
    z = np.load(os.path.join(src, 'rows.npz'))
    assert (z['draw_id'] == d.draw_id.values).all()
    if check_t19:
        # the rebuilt rows must equal the saved task-19 rows
        z19 = np.load(os.path.join(V19, 'p3_draws', 'rows.npz'))
        assert np.array_equal(z['X'][z19['draw_id']], z19['X']) and d.rebuilt.all() and (d.checker_violations == 0).all()
        d['feasible'] = True
        d19 = pd.read_csv(os.path.join(V19, 'p3_draws', 'draws.csv'))
        for col in ('op_types', 'n_ops'):
            d[col] = d19.set_index('draw_id').loc[d.draw_id, col].values
    if 'feasible' not in d:
        d['feasible'] = d.rebuilt
    feas = d.feasible.values.astype(bool)
    f = d[feas].reset_index(drop=True)
    X, X0 = z['X'][feas], z['X0'][feas]
    codes, _ = pd.factorize(f.address + '|' + f.step.astype(str))
    n_addr_sample = len(pd.unique(d.address + '|' + d.step.astype(str)))
    W = address_weights(codes)
    groups = {'all': np.ones(len(f), bool)}
    for o in OPS:
        groups[o] = f.op_types.astype(str).str.split().apply(lambda v: o in v).values
    for n in (1, 2, 3):
        groups[f'{n} operation' + ('s' if n > 1 else '')] = f.n_ops.values == n
    th = {k: thresholds(k) for k in models}
    rec, flags, before = [], {}, {}
    for k in models:
        m = load_model(k, 16)
        S, S0 = m.score(X), m.score(X0)
        for lv in LV:
            fl = (S >= th[k][lv]).astype(np.float32)
            b = S0 >= th[k][lv]
            flags[(k, lv)], before[(k, lv)] = fl, b
            n_before = int(len(np.unique(codes[b])))
            for gname, gm0 in groups.items():
                for sub, gm in (('all addresses', gm0), ('addresses not flagged before', gm0 & ~b)):
                    v = fl[gm]
                    Wg = W[:, gm]
                    den = Wg.sum(axis=1)
                    bs = (Wg @ v) / np.where(den > 0, den, np.nan)
                    lo, hi = np.nanpercentile(bs, [2.5, 97.5]) if gm.any() else (np.nan, np.nan)
                    n_, r_, s_ = models[k]
                    rec.append({'changes': tag, 'model': n_, 'ratio': r_, 'seed': s_, 'model_key': k, 'level': LVTXT[lv], 'threshold': th[k][lv],
                                'group': gname, 'draws_of': sub, 'draws': int(gm.sum()), 'addresses': int(len(np.unique(codes[gm]))),
                                'flagged_draws': int(v.sum()), 'false_alarm_rate': float(v.mean()) if gm.any() else np.nan, 'ci_low': lo,
                                'ci_high': hi, 'sample_addresses': n_addr_sample, 'addresses_flagged_before': n_before, 'draws_total': len(d),
                                'draws_without_feasible_sequence': int((~feas).sum())})
    # seed means (licit ratio 0, 0.10, 0.25, 0.50, 1 over seeds 1-3): the mean of the per-seed flags of each draw, with the same address
    # resamples, so the interval is that of the seed mean
    for mk, ks in (means or {}).items():
        n_, r_, _ = models[ks[0]]
        for lv in LV:
            fl = np.mean([flags[(k, lv)] for k in ks], axis=0).astype(np.float32)
            bs = (W @ fl) / W.sum(axis=1)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            rec.append({'changes': tag, 'model': n_, 'ratio': r_, 'seed': 'mean of ' + ', '.join(str(models[k][2]) for k in ks), 'model_key': mk,
                        'level': LVTXT[lv], 'threshold': np.nan, 'group': 'all', 'draws_of': 'all addresses', 'draws': len(f),
                        'addresses': int(len(np.unique(codes))), 'flagged_draws': np.nan, 'false_alarm_rate': float(fl.mean()), 'ci_low': lo,
                        'ci_high': hi, 'sample_addresses': n_addr_sample, 'draws_total': len(d), 'draws_without_feasible_sequence': int((~feas).sum())})
    r = pd.DataFrame(rec)
    dif = []
    for a, b_ in pairs:
        for lv in LV:
            for sub in ('all addresses', 'addresses not flagged before'):
                gm = np.ones(len(f), bool) if sub == 'all addresses' else ~(before[(a, lv)] | before[(b_, lv)])
                va, vb = flags[(a, lv)][gm], flags[(b_, lv)][gm]
                Wg = W[:, gm]
                den = Wg.sum(axis=1)
                x = (Wg @ va - Wg @ vb) / den
                dif.append({'changes': tag, 'comparison': f'{label(a, models)} minus {label(b_, models)}', 'model_a': a, 'model_b': b_,
                            'level': LVTXT[lv], 'draws_of': sub, 'draws': int(gm.sum()), 'difference': float(va.mean() - vb.mean()),
                            'ci_low': float(np.percentile(x, 2.5)), 'ci_high': float(np.percentile(x, 97.5)),
                            'share_of_resamples_ge_0': float((x >= 0).mean())})
    r.to_csv(outs[0], index=False)
    pd.DataFrame(dif).to_csv(outs[1], index=False)
    q = r[(r.group == 'all') & (r.draws_of == 'all addresses')]
    pd.set_option('display.width', 250, 'display.max_columns', 30)
    print(q.pivot_table(index='model_key', columns='level', values='false_alarm_rate', sort=False).round(4).to_string())
    print(pd.DataFrame(dif).round(4).to_string())
    print(f'{tag}: {len(d)} draws, feasible {len(f)}, addresses {n_addr_sample}')
    return r


def seed_means():
    return {f'{v}_mean': [key_of(v, 2, s) for s in SEEDS] for v in ('solo', 'r010', 'r025', 'r050', 'bal')}


def val():
    out_sel = os.path.join(V21, 'selection.csv')
    refuse_if_exists(out_sel)
    models = p2_models()
    pairs = [(key_of(v, 2, s), 'csxgb') for v in ('solo', 'r010', 'r025', 'r050', 'bal') for s in SEEDS]
    r = rates('validation changes', os.path.join(V21, 'val_draws'), models, pairs,
              [os.path.join(V21, 'far_val.csv'), os.path.join(V21, 'far_val_differences.csv')], means=seed_means())
    q = r[(r.group == 'all') & (r.draws_of == 'all addresses') & (r.level == '1%')].set_index('model_key')
    cs = float(q.loc['csxgb', 'false_alarm_rate'])
    rows = [{'row': 'reference', 'variant': 'csxgb', 'model': 'CS-XGBoost', 'ratio': np.nan, 'val_far_1pct_mean': cs,
             'val_far_1pct_seed1': cs, 'val_far_1pct_seed2': np.nan, 'val_far_1pct_seed3': np.nan, 'ci_low_seed1': q.loc['csxgb', 'ci_low'],
             'ci_high_seed1': q.loc['csxgb', 'ci_high'], 'meets_rule': np.nan}]
    for v in ('solo', 'r010', 'r025', 'r050', 'bal'):
        x = [float(q.loc[key_of(v, 2, s), 'false_alarm_rate']) for s in SEEDS]
        k1 = key_of(v, 2, 1)
        rows.append({'row': 'candidate', 'variant': v, 'model': models[k1][0], 'ratio': RATIO_VALUE[v], 'val_far_1pct_mean': float(np.mean(x)),
                     'val_far_1pct_seed1': x[0], 'val_far_1pct_seed2': x[1], 'val_far_1pct_seed3': x[2], 'val_far_1pct_sd': float(np.std(x, ddof=1)),
                     'ci_low_seed1': q.loc[k1, 'ci_low'], 'ci_high_seed1': q.loc[k1, 'ci_high'], 'ci_low_mean': q.loc[f'{v}_mean', 'ci_low'],
                     'ci_high_mean': q.loc[f'{v}_mean', 'ci_high'], 'meets_rule': bool(np.mean(x) <= cs)})
    S = pd.DataFrame(rows)
    cand = S[S.row == 'candidate']
    ok = cand[cand.meets_rule.astype(bool)]
    if len(ok):
        sel, how = ok.sort_values('ratio').iloc[0], 'smallest ratio whose mean validation false-alarm rate at 1% is not higher than CS-XGBoost'
    else:
        sel, how = cand.sort_values(['val_far_1pct_mean', 'ratio']).iloc[0], 'no ratio meets the rule: lowest mean validation false-alarm rate'
    s2 = sel.copy()
    s2['row'] = 'selected'
    s2['rule_result'] = how
    S = pd.concat([S, s2.to_frame().T], ignore_index=True)
    S.to_csv(out_sel, index=False)
    print('SELECTION RULE (validation data only; no test metric of the new builds computed before this line)')
    print(S.to_string())
    print(f'SELECTED licit ratio r* = {sel.ratio} ({sel.model}); {how}; CS-XGBoost validation false-alarm rate at 1% {cs:.4f}')


def test(changes):
    v = selected()
    src = os.path.join(V20, 'p2_t19_rebuilt' if changes == 't19' else 'p2_heldout')
    a = key_of(v, 2, 1)
    pairs = [(a, 'csxgb'), (a, 'v2r2')] + ([(a, key_of('solo', 2, 1))] if v != 'solo' else [])
    rates(f'P2 {changes}', src, p2_models(), pairs,
          [os.path.join(V21, f'far_P2_{changes}.csv'), os.path.join(V21, f'far_P2_{changes}_differences.csv')], check_t19=changes == 't19',
          means=seed_means())


def p3(changes):
    models = p3_models()
    a = [k for k in models if k not in ('csxgb_p3', 'v2r2_p3', key_of('bal', 2, 1, 'P3'))][0]
    pairs = [(a, b) for b in models if b != a]
    rates(f'P3 {changes}', os.path.join(V21, f'p3_{changes}_rebuilt'), models, pairs,
          [os.path.join(V21, f'far_P3_{changes}.csv'), os.path.join(V21, f'far_P3_{changes}_differences.csv')])


def natural(split):
    out = os.path.join(V21, f'natural_{split}.csv')
    refuse_if_exists(out)
    sys.path.insert(1, os.path.join(ROOT, 'tools', 'task19'))
    from p3 import natural_groups
    models = p2_models() if split == 'P2' else p3_models()
    c = base()
    lo, hi = (35, 49) if split == 'P2' else (25, 34)
    m = (c['step'] >= lo) & (c['step'] <= hi) & (c['y'] == 0)
    G = natural_groups(c, m)
    rec = []
    for g, gm in G.items():
        for k in models:
            s = model_scores(k)[m]
            th = thresholds(k)
            for lv in LV:
                fl = s[gm] >= th[lv]
                n_, r_, s_ = models[k]
                rec.append({'split': split, 'group': g, 'model': n_, 'ratio': r_, 'seed': s_, 'model_key': k, 'level': LVTXT[lv],
                            'licit_rows': int(gm.sum()), 'flagged': int(fl.sum()), 'false_alarm_rate': float(fl.mean())})
    r = pd.DataFrame(rec)
    r.to_csv(out, index=False)
    print(r[r.level == '1%'].pivot_table(index='group', columns='model_key', values='false_alarm_rate', sort=False).round(4).to_string())


if __name__ == '__main__':
    a = sys.argv
    {'val': lambda: val(), 'test': lambda: test(a[2]), 'p3': lambda: p3(a[2]), 'natural': lambda: natural(a[2])}[a[1]]()

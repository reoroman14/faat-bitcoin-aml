# -*- coding: utf-8 -*-
# Task 20, parts B and D: false-alarm rates on changed licit test addresses, and the natural licit patterns.
#   python far20.py <split> <changes>
#       split P2 | P3; changes t19 (P2: the 6,000 rebuilt task-19 changes, data\v20\p2_t19_rebuilt; P3: data\v20\p3_draws) | heldout
#       (data\v20\<split>_heldout, extended grid, seeds 11-13).
#       For every model of the comparison (P2: CS-XGBoost, V2-FAAT, V2-FAAT-solo and V2-FAAT-bal seeds 1-3; P3: CS-XGBoost-P3, V2-FAAT-solo
#       on P3 = the task-19 V2-FAAT-P3, V2-FAAT-bal-P3) and validation FPR 0.5%, 1%, 2%: sampled addresses flagged before any change; the
#       false-alarm rate (share of changed rows scored at or above the threshold) on all feasible draws, on the draws of addresses that the
#       model does not flag before, per operation A1-A6 (a draw counts under every operation it contains) and by number of operations.
#       95% intervals: bootstrap over addresses (10,000 resamples, RandomState(1), the draws of an address stay together; task 19 part 3).
#       Paired differences (same resamples): V2-FAAT-bal minus V2-FAAT and minus CS-XGBoost (P2, every seed), V2-FAAT-bal minus V2-FAAT-solo
#       (same seed); P3: V2-FAAT-bal-P3 minus V2-FAAT-solo-P3 and minus CS-XGBoost-P3. On the draws of all addresses and of the addresses not
#       flagged before by either model of the pair.
#       Output: data\v20\far_<split>_<changes>.csv, far_<split>_<changes>_differences.csv
#   python far20.py natural <split>
#       the four groups of task 19 part 3 on the unchanged licit test rows of the split (tools\task19\p3.natural_groups, imported), all models.
#       Output: data\v20\natural_<split>.csv
# Refuses to overwrite.
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task20')
from ev20 import P2_MODELS, P3_MODELS, address_weights, base, model_scores  # noqa: E402
from t20 import LV, LVTXT, ROOT, V19, V20, key_of, load_model, refuse_if_exists, thresholds  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OPS = ('A1', 'A2', 'A3', 'A4', 'A5', 'A6')
SRC = {('P2', 't19'): 'p2_t19_rebuilt', ('P2', 'heldout'): 'p2_heldout', ('P3', 't19'): 'p3_draws', ('P3', 'heldout'): 'p3_heldout'}


def pairs(split):
    if split == 'P2':
        out = []
        for s in (1, 2, 3):
            b = key_of('bal', 2, s)
            out += [(b, 'v2r2'), (b, 'csxgb'), (b, key_of('solo', 2, s))]
        return out
    b = key_of('bal', 2, 1, 'P3')
    return [(b, 'v2r2_p3'), (b, 'csxgb_p3')]


def label(k, models):
    n, s = models[k]
    return n if s is None else f'{n} (seed {s})'


def far(split, changes):
    outs = [os.path.join(V20, f'far_{split}_{changes}.csv'), os.path.join(V20, f'far_{split}_{changes}_differences.csv')]
    refuse_if_exists(*outs)
    models = P2_MODELS if split == 'P2' else P3_MODELS
    src = os.path.join(V20, SRC[(split, changes)])
    d = pd.read_csv(os.path.join(src, 'draws.csv'))
    z = np.load(os.path.join(src, 'rows.npz'))
    assert (z['draw_id'] == d.draw_id.values).all()
    if changes == 't19' and split == 'P2':
        # the rebuilt rows must equal the saved task-19 rows
        z19 = np.load(os.path.join(V19, 'p3_draws', 'rows.npz'))
        assert np.array_equal(z['X'][z19['draw_id']], z19['X']) and d.rebuilt.all() and (d.checker_violations == 0).all()
        d['feasible'] = True
        d19 = pd.read_csv(os.path.join(V19, 'p3_draws', 'draws.csv'))
        for col in ('op_types', 'n_ops'):
            d[col] = d19.set_index('draw_id').loc[d.draw_id, col].values
    feas = d.feasible.values.astype(bool)
    f = d[feas].reset_index(drop=True)
    X, X0 = z['X'][feas], z['X0'][feas]
    codes, addrs = pd.factorize(f.address + '|' + f.step.astype(str))
    n_addr_sample = len(pd.unique(d.address + '|' + d.step.astype(str)))
    W = address_weights(codes)
    groups = {'all': np.ones(len(f), bool)}
    for o in OPS:
        groups[o] = f.op_types.astype(str).str.split().apply(lambda v: o in v).values
    for n in (1, 2, 3):
        groups[f'{n} operation' + ('s' if n > 1 else '')] = f.n_ops.values == n
    th = {k: thresholds(k) for k in models}
    S, S0 = {}, {}
    for k in models:
        m = load_model(k, 16)
        S[k], S0[k] = m.score(X), m.score(X0)
    rec, flags, before = [], {}, {}
    for k in models:
        for lv in LV:
            fl = (S[k] >= th[k][lv]).astype(np.float32)
            b = S0[k] >= th[k][lv]
            flags[(k, lv)], before[(k, lv)] = fl, b
            n_before = int(len(np.unique(codes[b])))
            for gname, gm0 in groups.items():
                for sub, gm in (('all addresses', gm0), ('addresses not flagged before', gm0 & ~b)):
                    v = fl[gm]
                    Wg = W[:, gm]
                    den = Wg.sum(axis=1)
                    bs = (Wg @ v) / np.where(den > 0, den, np.nan)
                    lo, hi = np.nanpercentile(bs, [2.5, 97.5]) if gm.any() else (np.nan, np.nan)
                    rec.append({'split': split, 'changes': changes, 'model': models[k][0], 'seed': models[k][1], 'model_key': k,
                                'level': LVTXT[lv], 'threshold': th[k][lv], 'group': gname, 'draws_of': sub, 'draws': int(gm.sum()),
                                'addresses': int(len(np.unique(codes[gm]))), 'flagged_draws': int(v.sum()),
                                'false_alarm_rate': float(v.mean()) if gm.any() else np.nan, 'ci_low': lo, 'ci_high': hi,
                                'sample_addresses': n_addr_sample, 'addresses_flagged_before': n_before,
                                'draws_total': len(d), 'draws_without_feasible_sequence': int((~feas).sum())})
    r = pd.DataFrame(rec)
    dif = []
    for a, b_ in pairs(split):
        for lv in LV:
            for sub in ('all addresses', 'addresses not flagged before'):
                gm = np.ones(len(f), bool) if sub == 'all addresses' else ~(before[(a, lv)] | before[(b_, lv)])
                va, vb = flags[(a, lv)][gm], flags[(b_, lv)][gm]
                Wg = W[:, gm]
                den = Wg.sum(axis=1)
                x = (Wg @ va - Wg @ vb) / den
                dif.append({'split': split, 'changes': changes, 'comparison': f'{label(a, models)} minus {label(b_, models)}', 'model_a': a,
                            'model_b': b_, 'level': LVTXT[lv], 'draws_of': sub, 'draws': int(gm.sum()),
                            'difference': float(va.mean() - vb.mean()), 'ci_low': float(np.percentile(x, 2.5)),
                            'ci_high': float(np.percentile(x, 97.5)), 'share_of_resamples_ge_0': float((x >= 0).mean())})
    r.to_csv(outs[0], index=False)
    pd.DataFrame(dif).to_csv(outs[1], index=False)
    pd.set_option('display.width', 250, 'display.max_columns', 30)
    q = r[(r.group == 'all')]
    print(q.pivot_table(index=['model', 'seed', 'model_key'], columns=['draws_of', 'level'], values='false_alarm_rate', dropna=False).round(4).to_string())
    print(r[(r.level == '1%') & (r.draws_of == 'all addresses')].pivot_table(index='group', columns='model_key', values='false_alarm_rate').round(4).to_string())
    print(q[q.draws_of == 'all addresses'][['model_key', 'level', 'addresses_flagged_before', 'false_alarm_rate', 'ci_low', 'ci_high']].round(4).to_string())
    print(pd.DataFrame(dif).round(4).to_string())
    print(f'{split} {changes}: {len(d)} draws, feasible {len(f)}, addresses {n_addr_sample}')


def natural(split):
    out = os.path.join(V20, f'natural_{split}.csv')
    refuse_if_exists(out)
    sys.path.insert(1, os.path.join(ROOT, 'tools', 'task19'))
    from p3 import natural_groups
    models = P2_MODELS if split == 'P2' else P3_MODELS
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
                rec.append({'split': split, 'group': g, 'model': models[k][0], 'seed': models[k][1], 'model_key': k, 'level': LVTXT[lv],
                            'licit_rows': int(gm.sum()), 'flagged': int(fl.sum()), 'false_alarm_rate': float(fl.mean())})
    r = pd.DataFrame(rec)
    r.to_csv(out, index=False)
    print(r.pivot_table(index=['group', 'level'], columns='model_key', values='false_alarm_rate').round(4).to_string())


if __name__ == '__main__':
    if sys.argv[1] == 'natural':
        natural(sys.argv[2])
    else:
        far(sys.argv[1], sys.argv[2])

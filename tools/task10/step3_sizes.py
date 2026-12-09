# -*- coding: utf-8 -*-
# Task 10, step 3: virtual size and fee rate of the new and changed transactions of the successful saved attacks at K=10
# (data\robust\attacks and data\final\attacks; report only, the checker is not changed).
# Attacks: scope 'main' = the eight seed-1 models x S1, S2, S3; scope 'all' = every K=10 test run of the two folders (adds the
#   other seeds and the weighted RSE models). Successful = saved success flag (own threshold).
# Size in vB = 10 (overhead) + inputs + outputs:
#   input of a P2PKH address (1...) 148; of a P2SH address (3...) the redeem script is not in the data, so it is unknown and
#   P2PKH 148 is used (variant p2sh297: 297 vB, a 2-of-3 multisig input); new attacker address: type unknown, P2PKH 148 / 34
#   output to P2PKH 34, to P2SH 32. The data has no segwit (bc1) address.
#   Number of inputs / outputs: one per address for addresses the attacker added or whose edge is new; for an address that is
#   already in the original transaction, its real number of inputs / outputs in the raw BigQuery rows.
# Real transactions: the same estimator on the raw inputs / outputs, compared with the real size column of txs_features.
# Comparison of fee rates: every attack transaction is compared with the real transactions of the same step and shape
#   (distinct input / output addresses); each attack transaction has weight 1, shared equally by its matched real ones.
# Outputs: data\review\eval\step3_{sizes,compare,estimator}.csv and step3_tx.csv.gz (refuses to overwrite).
import glob
import os
import re
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from review.common import EVAL, FINAL, ROBUST, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

DATA = r'D:\BitcoinAML_SGNN\baseline\SGNN_work\data'
DUST, NEW = 546, 10_000_000_000
MAIN = [f'{m}_{s}_K10' for m in ('rse_main', 'rse_clean', 'v2r2', 'sgnn', 'csxgb', 'xgb', 'rf', 'sage')
        for s in ('S1', 'S2', 'S3')]


def wq(x, w, qs):
    o = np.argsort(x)
    c = np.cumsum(w[o]) / w.sum()
    return [float(x[o][min(np.searchsorted(c, q), len(x) - 1)]) for q in qs]


def main():
    outs = [os.path.join(EVAL, f'step3_{n}') for n in ('sizes.csv', 'compare.csv', 'estimator.csv', 'tx.csv.gz')]
    refuse_if_exists(*outs)
    tx = pd.read_csv(os.path.join(DATA, 'txs_features_new.csv'), usecols=['txId', 'txhash', 'Time step', 'size'])
    h = dict(zip(tx.txhash, tx.txId))
    raw = {}
    for d, f in (('in', 'input'), ('out', 'output')):
        q = pd.read_csv(os.path.join(DATA, 'process', {'in': 'input_sent_value.csv', 'out': 'output_recevied_value.csv'}[d]),
                        usecols=['txhash', f'{f}_address'])
        q.columns = ['txId', 'address']
        q['txId'] = q.txId.map(h)
        q = q.dropna(subset=['txId'])
        q['txId'] = q.txId.astype('int64')
        raw[d] = q.groupby(['txId', 'address']).size().rename('n').reset_index()
    # ---------------------------------------------------------------- real transactions
    from attack.data import load_edges
    from attack.market import tx_table
    t = tx_table(load_edges()).set_index('txId')
    real = t[['time_step', 'n_in', 'n_out', 'fee_sat']].join(tx.set_index('txId')['size'])
    p3 = raw['in'].address.str.startswith('3')
    real['i1'] = raw['in'][~p3].groupby('txId').n.sum()
    real['i3'] = raw['in'][p3].groupby('txId').n.sum()
    o3 = raw['out'].address.str.startswith('3')
    real['o1'] = raw['out'][~o3].groupby('txId').n.sum()
    real['o3'] = raw['out'][o3].groupby('txId').n.sum()
    real = real.fillna({c: 0 for c in ('i1', 'i3', 'o1', 'o3')})
    real['vsize'] = 10 + 148 * (real.i1 + real.i3) + 34 * real.o1 + 32 * real.o3
    real['vsize297'] = real.vsize + 149 * real.i3
    real['rate'] = real.fee_sat / real.vsize
    real['rate_real'] = real.fee_sat / real['size']
    est = []
    for g, m in (('all', slice(None)), ('test steps 35-49', real.time_step >= 35), ('no P2SH input', real.i3 == 0)):
        r = real.loc[m]
        for c in ('vsize', 'vsize297'):
            e = r[c] / r['size']
            est.append({'transactions': g, 'estimate': c, 'n': len(r), **{f'p{int(100 * q)}': e.quantile(q) for q in
                        (.01, .05, .25, .5, .75, .95, .99)}, 'within_5pct': ((e - 1).abs() < .05).mean()})
    pd.DataFrame(est).to_csv(outs[2], index=False)
    print(pd.DataFrame(est).round(3).to_string(), flush=True)
    # ---------------------------------------------------------------- attack transactions
    runs = []
    for base in (ROBUST, FINAL):
        for p in sorted(glob.glob(os.path.join(base, 'attacks', '*_K10'))):
            n = os.path.basename(p)
            if not n.startswith(('check', 'pilot')) and '_val_' not in n:
                runs.append((n, p))
    rawn = {d: raw[d].set_index(['txId', 'address']).n for d in raw}
    allE = []
    for n, p in runs:
        a = pd.read_csv(os.path.join(p, 'attacks.csv'))
        e = pd.read_csv(os.path.join(p, 'edges.csv'), dtype={'txId': 'int64', 'value_sat': 'int64'})
        e = e[e.attack_id.isin(a.attack_id[a.success])].copy()
        e['run'] = n
        e['attacked'] = e.attack_id.map(a.set_index('attack_id').address)
        allE.append(e)
    e = pd.concat(allE, ignore_index=True)
    e['new_tx'] = e.txId >= NEW
    k = pd.MultiIndex.from_arrays([e.txId, e.address])
    e['n'] = np.where(e.direction == 'in', rawn['in'].reindex(k).values, rawn['out'].reindex(k).values)
    e['n'] = np.where(e.new_tx | e.n.isna(), 1, e.n)
    e['atk'] = e.address.str.startswith('atk_')
    e['p2sh'] = e.address.str.startswith('3')
    isin = e.direction == 'in'
    e['vb'] = np.where(isin, 148 * e.n, np.where(e.p2sh, 32 * e.n, 34 * e.n))
    e['vb297'] = e.vb + np.where(isin & e.p2sh, 149 * e.n, 0)
    # an output the attacker created or changed: any output of a new transaction, or one whose (address, value) is not original
    ed = load_edges()
    ov = ed[ed.direction == 'out'].set_index(['txId', 'address']).value_sat
    e['orig_val'] = np.where(isin, np.nan, ov.reindex(k).values)
    e['made'] = ~isin & (e.new_tx | (e.orig_val != e.value_sat))
    key = ['run', 'attack_id', 'txId']
    g = e.groupby(key, sort=False)
    T = g.agg(step=('time_step', 'first'), status=('status', 'first'), other=('tx_out_other_sat', 'first'),
              vb=('vb', 'sum'), vb297=('vb297', 'sum'))
    T['vsize'], T['vsize297'] = T.vb + 10, T.vb297 + 10
    T['in_sat'] = e[isin].groupby(key).value_sat.sum()
    T['fee'] = T.in_sat - e[~isin].groupby(key).value_sat.sum() - T.other
    T['n_in'], T['n_out'] = e[isin].groupby(key).size(), e[~isin].groupby(key).size()
    T['rate'], T['rate297'] = T.fee / T.vsize, T.fee / T.vsize297
    T['real_rate'] = real.rate.reindex(T.index.get_level_values('txId')).values
    T = T.reset_index()
    T['scope_main'] = T.run.isin(MAIN)
    assert T.loc[T.scope_main, 'run'].nunique() <= 24
    # script types: share of inputs / outputs whose type is unknown
    em = e[e.run.isin(MAIN)]
    for nm, q in (('inputs', em[em.direction == 'in']), ('outputs', em[em.direction == 'out'])):
        print(f'{nm} (main scope): {q.n.sum():.0f}; new attacker address {q.n[q.atk].sum() / q.n.sum():.4f}; '
              f'P2SH {q.n[q.p2sh].sum() / q.n.sum():.4f}', flush=True)
    for st, q in em.groupby(em.new_tx.map({True: 'new tx', False: 'changed tx'})):
        x = q[q.direction == 'in']
        y = q[q.direction == 'out']
        print(st, f'inputs {x.n.sum():.0f}, of new attacker addresses {x.n[x.atk].sum() / x.n.sum():.4f}, P2SH '
              f'{x.n[x.p2sh].sum() / x.n.sum():.4f}; outputs {y.n.sum():.0f}, new attacker {y.n[y.atk].sum() / y.n.sum():.4f}')
    real_by = {kk: q.rate.values for kk, q in real.groupby(['time_step', 'n_in', 'n_out'])}
    T['matched'] = [len(real_by.get(kk, ())) for kk in zip(T.step, T.n_in, T.n_out)]
    T['pct_rank'] = [((real_by[kk] < r).mean() + (real_by[kk] <= r).mean()) / 2 if kk in real_by else np.nan
                     for kk, r in zip(zip(T.step, T.n_in, T.n_out), T.rate)]
    rows, cmp = [], []
    qs = (0.0, .01, .5, .99, 1.0)
    for scope in ('main', 'all'):
        S = T[T.scope_main] if scope == 'main' else T
        O = e[~isin & (e.run.isin(MAIN) if scope == 'main' else True)]
        sel = [('all', S, O)]
        sel += [(s, S[S.status == s], O[O.status == s]) for s in ('new', 'changed', 'relabelled')]
        if scope == 'main':
            sel += [(m, S[S.run.str.startswith(m + '_S')], O[O.run.str.startswith(m + '_S')]) for m in
                    ('rse_main', 'rse_clean', 'v2r2', 'sgnn', 'csxgb', 'xgb', 'rf', 'sage')]
        for nm, q, o in sel:
            if not len(q):
                continue
            r = {'scope': scope, 'group': nm, 'transactions': len(q), 'attacks': q.groupby(['run', 'attack_id']).ngroups}
            for c in ('vsize', 'rate', 'rate297'):
                r.update({f'{c}_{l}': q[c].quantile(v) for l, v in zip(('min', 'p1', 'median', 'p99', 'max'), qs)})
            r.update({'share_below_1satvb': (q.rate < 1).mean(), 'share_below_1satvb_297': (q.rate297 < 1).mean(),
                      'share_below_1_already_in_original': ((q.rate < 1) & (q.real_rate < 1)).mean(),
                      'share_above_100kvb': (q.vsize > 100_000).mean(),
                      'outputs': len(o), 'share_outputs_below_dust': (o.value_sat < DUST).mean(),
                      'attacker_made_outputs': int(o.made.sum()),
                      'share_made_outputs_below_dust': (o.value_sat[o.made] < DUST).mean() if o.made.any() else np.nan})
            rows.append(r)
            # comparison with the matched real transactions
            m = q[q.matched > 0]
            w = m.groupby(['step', 'n_in', 'n_out']).size()
            xs = np.concatenate([real_by[kk] for kk in w.index])
            ws = np.concatenate([np.full(len(real_by[kk]), c / len(real_by[kk])) for kk, c in w.items()])
            z = wq(xs, ws, (0, .01, .1, .25, .5, .75, .9, .99, 1))
            at = [m.rate.quantile(v) for v in (0, .01, .1, .25, .5, .75, .9, .99, 1)]
            c = {'scope': scope, 'group': nm, 'matched_tx': len(m), 'no_real_tx_of_shape': (q.matched == 0).mean()}
            for l, v1, v2 in zip(('min', 'p1', 'p10', 'p25', 'p50', 'p75', 'p90', 'p99', 'max'), at, z):
                c[f'attack_{l}'], c[f'real_{l}'] = v1, v2
            c['real_share_below_1'] = ws[xs < 1].sum() / ws.sum()
            c['attack_share_inside_real_p1_p99'] = m.pct_rank.between(.01, .99).mean()
            c['attack_share_inside_real_p10_p90'] = m.pct_rank.between(.10, .90).mean()
            c['attack_share_below_real_min'] = (m.pct_rank == 0).mean()
            c['attack_share_above_real_max'] = (m.pct_rank == 1).mean()
            cmp.append(c)
    R, C = pd.DataFrame(rows), pd.DataFrame(cmp)
    R.to_csv(outs[0], index=False)
    C.to_csv(outs[1], index=False)
    T.drop(columns=['vb', 'vb297']).to_csv(outs[3], index=False)
    pd.set_option('display.width', 250)
    print(len(runs), 'runs;', T.run.nunique(), 'with successes')
    print(R.set_index(['scope', 'group']).T.round(4).to_string())
    print(C.set_index(['scope', 'group']).T.round(4).to_string())
    print('low-rate / large transactions (main):')
    q = T[T.scope_main & ((T.rate < 1) | (T.vsize > 100000))]
    print(q.groupby('status').size(), q.sort_values('rate').head(8).to_string())


if __name__ == '__main__':
    main()

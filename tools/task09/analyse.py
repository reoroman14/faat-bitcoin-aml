# -*- coding: utf-8 -*-
# Task 9: clean tables over seeds, attack tables of GraphSAGE and of the extra seeds.
# Usage: python analyse.py sage     GraphSAGE in the task-8 attack table and equal-FPR table (K=10)
#        python analyse.py seeds    clean metrics of every seed (own threshold and the three FPR levels) and the
#                                   extra-seed S2 attacks next to seed 1 on the same rows
# Definitions are those of tools\task08\analyse.py (flagged iff clean score >= t; evaded iff the lowest max score < t;
# recall after attack extrapolated per step to the whole test set; costs over successful attacks).
# Outputs in data\final\eval\ (refuses to overwrite):
#   sage:  sage_attack_table.csv, sage_op_usage.csv, attack_table_K10.csv (task-8 rows + GraphSAGE), eqfpr_table_K10.csv
#   seeds: seed_clean.csv, seed_clean_mean.csv, seed_attack.csv
import json
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from final.common import EVAL, ROBUST, TARGETS, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from final.evalcommon import Data, GROUPS, LEVELS, SEED_LABELS, clean_metrics, recall_after  # noqa: E402

OPS = ('A1', 'A2', 'A3', 'A4', 'A5', 'A6')


def attack_rows(d, label):
    sc, pr = d.test_score(label), d.attack_scores(label)
    t = d.thr[(label, 'own')]
    tab, ops = [], []
    for S in ('S1', 'S2', 'S3', 'best'):
        a = None
        if S != 'best':
            a = pd.read_csv(os.path.join(d.run_dir(label, S), 'attacks.csv'))
            a = a[a.flag_own]
        for g, (lo, hi) in GROUPS.items():
            rb, ra, succ, n, ras = recall_after(d, sc, pr, S, t, lo, hi)
            rec = {'model': label, 'K': 10, 'strategy': S, 'group': g, 'threshold': t, 'attacked_rows': n,
                   'attack_success': succ, 'recall_before': rb, 'recall_after': ra, 'recall_after_sample': ras}
            if a is not None:
                s = a[(a.step >= lo) & (a.step <= hi)]
                ok = s[s.success]
                na = ok.new_addresses.map(lambda v: len(json.loads(v)))
                fee = ok.extra_fee_sat / 1e8
                rec.update({'n_success': len(ok), 'mean_fee_BTC': fee.mean(), 'median_fee_BTC': fee.median(),
                            'mean_new_txs': ok.n_new_tx.mean(), 'median_new_txs': ok.n_new_tx.median(),
                            'mean_new_addr': na.mean(), 'median_new_addr': na.median(),
                            'mean_ops_applied': s.iterations.mean(), 'mean_queries': s.queries.mean(),
                            'mean_seconds': s.seconds.mean()})
                used = ok.ops.map(lambda v: {o['op'] for o in json.loads(v)})
                o = {'model': label, 'K': 10, 'strategy': S, 'group': g, 'n_success': len(ok)}
                o.update({op: float(used.map(lambda x: op in x).mean()) if len(ok) else np.nan for op in OPS})
                ops.append(o)
            tab.append(rec)
    return tab, ops


def eq_rows(d, label):
    sc, pr = d.test_score(label), d.attack_scores(label)
    val_lic = d.scores[label][split_val_licit(d)]
    out = []
    for lv in LEVELS:
        t = d.thr[(label, lv)]
        m = clean_metrics(d.y, sc, t)
        rec = {'model': label, 'K': 10, 'level': lv, 'threshold': t, 'val_FPR': float((val_lic >= t).mean()),
               'test_FPR': m['FPR_licit'], 'clean_precision': m['precision'], 'clean_recall': m['recall'],
               'clean_F1': m['F1']}
        for S in ('S1', 'S2', 'S3', 'best'):
            _, ra, succ, n, ras = recall_after(d, sc, pr, S, t)
            rec.update({f'recall_after_{S}': ra, f'success_{S}': succ, f'recall_after_{S}_sample': ras})
        rec['attacked_rows_flagged_at_t'] = n
        rec['sample_rows'] = len(d.sample)
        out.append(rec)
    return out


def split_val_licit(d):
    z = np.load(os.path.join(ROBUST, 'eval', 'base_scores.npz'), allow_pickle=True)
    return (z['split'] == 'val') & (z['y'] == 0)


def sage():
    outs = [os.path.join(EVAL, f) for f in ('sage_attack_table.csv', 'sage_op_usage.csv', 'attack_table_K10.csv',
                                            'eqfpr_table_K10.csv')]
    refuse_if_exists(*outs)
    d = Data()
    old = pd.read_csv(os.path.join(ROBUST, 'eval', 'attack_table.csv'))
    oldq = pd.read_csv(os.path.join(ROBUST, 'eval', 'eqfpr_table.csv'))
    # check: the same code reproduces the task-8 table for two task-8 models
    for lab in ('RSE main', 'SGNN'):
        t, _ = attack_rows(d, lab)
        x = pd.DataFrame(t).merge(old[old.K == 10], on=['model', 'K', 'strategy', 'group'], suffixes=('', '_old'))
        q = pd.DataFrame(eq_rows(d, lab)).merge(oldq[oldq.K == 10], on=['model', 'K', 'level'], suffixes=('', '_old'))
        dm = max(float((x[c] - x[c + '_old']).abs().max()) for c in ('attack_success', 'recall_after', 'mean_fee_BTC'))
        dq = max(float((q[c] - q[c + '_old']).abs().max()) for c in ('clean_F1', 'test_FPR', 'recall_after_best',
                                                                     'recall_after_S2_sample'))
        print(f'{lab}: max difference to the task-8 attack table {dm:.1e}, equal-FPR table {dq:.1e}')
        assert len(x) == 12 and len(q) == 4 and dm < 1e-12 and dq < 1e-12
    tab, ops = attack_rows(d, 'GraphSAGE')
    eq = eq_rows(d, 'GraphSAGE')
    pd.DataFrame(tab).to_csv(outs[0], index=False)
    pd.DataFrame(ops).to_csv(outs[1], index=False)
    pd.concat([old[old.K == 10], pd.DataFrame(tab)], ignore_index=True).to_csv(outs[2], index=False)
    pd.concat([oldq[oldq.K == 10], pd.DataFrame(eq)], ignore_index=True).to_csv(outs[3], index=False)
    print(pd.DataFrame(tab).to_string())
    print(pd.DataFrame(eq).to_string())
    print(pd.DataFrame(ops).to_string())


def seeds():
    outs = [os.path.join(EVAL, f) for f in ('seed_clean.csv', 'seed_clean_mean.csv', 'seed_attack.csv')]
    refuse_if_exists(*outs)
    d = Data()
    rows = []
    for fam, labs in SEED_LABELS.items():
        for s, lab in labs.items():
            sc = d.test_score(lab)
            for lv in LEVELS:
                for g, (lo, hi) in GROUPS.items():
                    m = (d.step >= lo) & (d.step <= hi)
                    r = clean_metrics(d.y[m], sc[m], d.thr[(lab, lv)])
                    rows.append({'family': fam, 'seed': s, 'level': lv, 'group': g, 'threshold': d.thr[(lab, lv)],
                                 **{k: r[k] for k in ('precision', 'recall', 'F1', 'AUPRC', 'FPR_licit')}})
    c = pd.DataFrame(rows)
    c.to_csv(outs[0], index=False)
    # mean and sample standard deviation (n - 1) over the three seeds
    cm = c.groupby(['family', 'level', 'group'], sort=False)[['threshold', 'precision', 'recall', 'F1', 'AUPRC',
                                                              'FPR_licit']].agg(['mean', 'std'])
    cm.columns = ['_'.join(x) for x in cm.columns]
    cm.reset_index().to_csv(outs[1], index=False)
    print(c[(c.group == 'all')].to_string())
    # extra-seed attacks: V2_r2 on the full 500-row sample; SGNN and RSE main on the 250-row sub-sample; S2, K=10
    sub = pd.read_csv(os.path.join(TARGETS, 'sub250.csv'))
    rec = []
    for fam in ('SGNN', 'V2_r2 alone', 'RSE main'):
        rset = None if fam == 'V2_r2 alone' else sub
        for s, lab in SEED_LABELS[fam].items():
            sc = d.test_score(lab)
            # seed-1 runs cover the whole 500-row sample: they are restricted to the same rows
            pr = d.attack_scores(lab, ('S2',), rset)
            for lv in LEVELS:
                t = d.thr[(lab, lv)]
                for g, (lo, hi) in GROUPS.items():
                    rb, ra, succ, n, ras = recall_after(d, sc, pr, 'S2', t, lo, hi)
                    q = pr[(pr.step >= lo) & (pr.step <= hi)]
                    rec.append({'family': fam, 'seed': s, 'level': lv, 'group': g, 'threshold': t,
                                'sample_rows': len(q), 'attacked_rows': n,
                                'evaded': int(((q.score_clean >= t) & (q.S2 < t)).sum()), 'success': succ,
                                'recall_before_test': rb, 'recall_after_test': ra,
                                'recall_before_sample': float((q.score_clean >= t).mean()),
                                'recall_after_sample': ras,
                                'test_FPR': float((sc[(d.y == 0)] >= t).mean())})
    a = pd.DataFrame(rec)
    a.to_csv(outs[2], index=False)
    print(a[a.group == 'all'].to_string())


if __name__ == '__main__':
    {'sage': sage, 'seeds': seeds}[sys.argv[1]]()

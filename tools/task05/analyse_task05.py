# -*- coding: utf-8 -*-
# Task 5, step 9: analyse the attack runs and write the report tables.
# Inputs: data\attacks\main_all (feasible attack, main threat model), data\attacks\unconstrained,
#   the sensitivity runs, models\p2_scores.csv, the fee table, and the task-4 tree data (for recall denominators).
# Outputs (tools\task05\out\, refuses to overwrite):
#   summary_main.csv            rows = model x budget; the columns of the step-9 main table
#   summary_steps_35_42.csv, summary_steps_43_49.csv   the same, restricted to the test step range
#   op_usage.csv                share of successful main attacks that use each operation, per model x budget
#   feature_changes.csv         features most often changed in successful main attacks (a's row)
#   transfer.csv                transfer of successful XGBoost attacks to RF and CS-XGB
#   sensitivity.csv             success rate of each variant (main, keep_changed_tx_features, strict_no_reserve)
#   donor_stats.csv             donor-shape exact-match share per run
#   examples.json               two worked successful attacks, transaction by transaction
# and reports\task_05_summary.csv (= summary_main.csv). All numbers are printed too (log task05_step9_analyse.log).
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from attack.data import load_tree_data, p2_selectors  # noqa: E402

ATT = r'D:\BitcoinAML_SGNN\data\attacks'
OUT = r'D:\BitcoinAML_SGNN\tools\task05\out'
REPORTS = r'D:\BitcoinAML_SGNN\reports'
BUDGETS = [(2, 50_000), (5, 200_000), (10, 1_000_000)]
MODELS = ['RF', 'XGB', 'CS-XGB']
MODEL_LABEL = {'RF': 'RF', 'XGB': 'XGBoost', 'CS-XGB': 'cost-sensitive XGBoost'}
os.makedirs(OUT, exist_ok=True)
for f in ['summary_main.csv', 'transfer.csv', 'op_usage.csv']:
    if os.path.exists(os.path.join(OUT, f)):
        sys.exit(f'refusing to run: {os.path.join(OUT, f)} exists')

d = load_tree_data()
sel = p2_selectors(d)
steps_test = d['step'][sel['test']]
y_test = d['y'][sel['test']].astype(int)
tree_index_test = np.where(sel['test'])[0]
step_of = dict(zip(tree_index_test.tolist(), steps_test.tolist()))
# illicit test rows per step range (recall denominators)
ill_test = (y_test == 1)
N_ILL = {'all': int(ill_test.sum()), '35_42': int((ill_test & (steps_test <= 42)).sum()),
         '43_49': int((ill_test & (steps_test >= 43)).sum())}

main = pd.read_csv(os.path.join(ATT, 'main_all', 'attacks.csv'))
main['range'] = main['step'].map(lambda s: '35_42' if s <= 42 else '43_49')
unc = pd.read_csv(os.path.join(ATT, 'unconstrained', 'unconstrained.csv'))
unc['step'] = unc['tree_index'].map(step_of)
unc['range'] = unc['step'].map(lambda s: '35_42' if s <= 42 else '43_49')
p2 = pd.read_csv(os.path.join(ATT, 'models', 'p2_scores.csv'))
p2test = p2[p2.split == 'test']
# recall before the attack = flagged illicit / all illicit; after = (flagged illicit still flagged) / all illicit
flagged = {m: set(p2test[(p2test.y == 1) & (p2test[f'flag_{m}'] == 1)]['tree_index']) for m in MODELS}


def summary(rng):
    rows = []
    msub = main if rng == 'all' else main[main.range == rng]
    usub = unc if rng == 'all' else unc[unc.range == rng]
    nill = N_ILL[rng]
    for m in MODELS:
        flg = flagged[m] if rng == 'all' else {i for i in flagged[m] if step_of[i] in
                                               (range(35, 43) if rng == '35_42' else range(43, 50))}
        rec_before = len(flg) / nill
        u = usub[usub.model == m]
        for K, B in BUDGETS:
            a = msub[(msub.model == m) & (msub.K == K)]
            succ = a['success']
            n = len(a)
            # recall after: illicit rows still flagged = (flagged illicit not attacked) + (attacked but failed)
            n_evaded = int(succ.sum())
            rec_after = (len(flg) - n_evaded) / nill
            fee = a.loc[succ, 'extra_fee_sat'] / 1e8
            rows.append({'model': MODEL_LABEL[m], 'K': K, 'B_BTC': B / 1e8, 'attacked_rows': n,
                         'attack_success_rate': succ.mean() if n else np.nan,
                         'recall_before': rec_before, 'recall_after': rec_after,
                         'mean_extra_fee_BTC': fee.mean() if n_evaded else 0.0,
                         'median_extra_fee_BTC': fee.median() if n_evaded else 0.0,
                         'mean_new_txs': a.loc[succ, 'n_new_tx'].mean() if n_evaded else 0.0,
                         'mean_new_addresses': a.loc[succ, 'new_addresses'].map(lambda z: len(json.loads(z))).mean() if n_evaded else 0.0,
                         'unconstrained_succ_5feat': u['succ5'].mean(), 'unconstrained_succ_10feat': u['succ10'].mean(),
                         'unconstrained_succ_20feat': u['succ20'].mean()})
    return pd.DataFrame(rows)


s_all = summary('all')
s_all.to_csv(os.path.join(OUT, 'summary_main.csv'), index=False)
s_all.to_csv(os.path.join(REPORTS, 'task_05_summary.csv'), index=False)
summary('35_42').to_csv(os.path.join(OUT, 'summary_steps_35_42.csv'), index=False)
summary('43_49').to_csv(os.path.join(OUT, 'summary_steps_43_49.csv'), index=False)
print('=== main summary (all test steps) ===')
print(s_all.to_string(index=False))

# operation usage in successful attacks
op_rows = []
for m in MODELS:
    for K, B in BUDGETS:
        a = main[(main.model == m) & (main.K == K) & main.success]
        rec = {'model': MODEL_LABEL[m], 'K': K, 'n_success': len(a)}
        counts = {op: 0 for op in ['A1', 'A2', 'A3', 'A4', 'A5', 'A6']}
        for ops in a['ops']:
            for op in set(x['op'] for x in json.loads(ops)):
                counts[op] += 1
        for op in counts:
            rec[op] = counts[op] / len(a) if len(a) else 0.0
        op_rows.append(rec)
op = pd.DataFrame(op_rows)
op.to_csv(os.path.join(OUT, 'op_usage.csv'), index=False)
print('\n=== operation usage in successful attacks (share) ===')
print(op.to_string(index=False))

# features changed most in successful attacks (attacked address row): compare role -1 and role 0 in rows.npz
names = list(np.load(r'D:\BitcoinAML_SGNN\data\attacks\cache\tx_features.npz')['columns'])
sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from features.address_features import FEATURE_NAMES  # noqa: E402
feat_names = FEATURE_NAMES + names
r = np.load(os.path.join(ATT, 'main_all', 'rows.npz'))
aid, role, X = r['attack_id'], r['role'], r['X']
succ_ids = set(main.loc[main.success, 'attack_id'])
init = {i: X[k] for k, i in enumerate(aid) if role[k] == -1}
fin = {i: X[k] for k, i in enumerate(aid) if role[k] == 0}
chg = np.zeros(237)
nz = np.zeros(237)
for i in succ_ids:
    diff = init[i] != fin[i]
    chg += diff
    nz += np.abs(fin[i] - init[i]) > 1e-9
fc = pd.DataFrame({'feature': feat_names, 'changed_share': chg / max(1, len(succ_ids))})
fc = fc.sort_values('changed_share', ascending=False)
fc.to_csv(os.path.join(OUT, 'feature_changes.csv'), index=False)
print(f'\n=== features changed most in {len(succ_ids):,} successful attacks (a-row) ===')
print(fc.head(20).to_string(index=False))

# transfer: successful XGBoost attacks scored by RF and CS-XGB on the final rows (rows.npz of main_all)
from attack.models import load_models  # noqa: E402
models = load_models()
tr_rows = []
xgb_succ = main[(main.model == 'XGB') & main.success]
for K, B in BUDGETS:
    sub = xgb_succ[xgb_succ.K == K]
    ids = sub['attack_id'].values
    for tgt in ['RF', 'CS-XGB']:
        thr = models[tgt].threshold
        ev = 0
        flagged_by_tgt = 0
        for i in ids:
            fr = X[(aid == i) & (role >= 0)]
            # transfer success: every row of the attack is below the target model's threshold
            if (models[tgt].score(fr) < thr).all():
                ev += 1
            # was the attacked address flagged by the target model before the attack?
        tr_rows.append({'source': 'XGBoost', 'target': MODEL_LABEL[tgt], 'K': K, 'n_success_source': len(ids),
                        'transfer_success': ev / len(ids) if len(ids) else np.nan})
tr = pd.DataFrame(tr_rows)
tr.to_csv(os.path.join(OUT, 'transfer.csv'), index=False)
print('\n=== transfer of successful XGBoost attacks ===')
print(tr.to_string(index=False))

# sensitivity
sens_rows = []
for run in ['main_all', 'sens_keep_changed_tx_features', 'sens_strict_no_reserve']:
    a = pd.read_csv(os.path.join(ATT, run, 'attacks.csv'))
    for m in MODELS:
        for K, B in BUDGETS:
            sub = a[(a.model == m) & (a.K == K)]
            sens_rows.append({'run': run, 'model': MODEL_LABEL[m], 'K': K, 'success': sub['success'].mean()})
sens = pd.DataFrame(sens_rows)
sens.to_csv(os.path.join(OUT, 'sensitivity.csv'), index=False)
print('\n=== sensitivity (success rate) ===')
print(sens.pivot_table(index=['model', 'K'], columns='run', values='success').to_string())

# donor stats
don_rows = []
for run in ['main_all', 'sens_keep_changed_tx_features', 'sens_strict_no_reserve']:
    dd = pd.read_csv(os.path.join(ATT, run, 'donors.csv'))
    use = dd[dd.donor_txId >= 0]
    don_rows.append({'run': run, 'donor_tx_vectors': len(use), 'exact_shape_share': use['donor_exact_shape'].mean(),
                     'new': int((dd.status == 'new').sum()), 'changed': int((dd.status == 'changed').sum()),
                     'relabelled': int((dd.status == 'relabelled').sum())})
pd.DataFrame(don_rows).to_csv(os.path.join(OUT, 'donor_stats.csv'), index=False)
print('\n=== donor stats ===')
print(pd.DataFrame(don_rows).to_string(index=False))
print('\nanalysis done')

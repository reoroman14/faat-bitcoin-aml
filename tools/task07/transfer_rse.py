# -*- coding: utf-8 -*-
# Task 7, step 4: transfer evaluation. Every successful D1 attack saved in task 6 (data\attacks_task06\trees_D1: RF,
# XGBoost, cost-sensitive XGBoost at K = 2, 5, 10; data\attacks_task06\direct_K2/K5/K10: the direct attacks on SGNN)
# is replayed from its tables and scored by RSE (main), the clean RSE and their XGBoost-meta variants
# (src\rse\replay_score: each attack alone on its own rebuilt step graph). An attack still evades a model if the
# attacked address and every new attacker address score below the model's threshold.
# Reported per source model and budget: attacks replayed, share that still evades each RSE model (also among the
# attacks whose clean row the RSE model flags), RSE recall on all illicit P2 test rows before and after removing the
# rows evaded. The replay also re-scores SGNN on the correctly rebuilt graph (old edges of touched original
# transactions removed) for EVERY task-6 direct attack and every replayed tree attack, and counts how many task-6 SGNN
# decisions (task-6 direct success, task-6 transfer evade) change: the effect of the task-6 edge-handling bug.
# Usage: python transfer_rse.py <main RSE name> ; output data\rse\transfer\ (refuses to overwrite).
import os
import sys
import time

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from rse.common import RSE_DATA, TASK06, SGNN_THR, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = os.path.join(RSE_DATA, 'transfer')


def main():
    main_name = sys.argv[1]
    refuse_if_exists(OUT)
    from attack.local_rebuild import GlobalData
    from rse.views import V3Scorer, load_booster
    from rse.rse_model import load_rse
    from rse.sgnn_fast import FastSGNN
    from rse.replay_score import SavedRun, score_saved
    from rse.rows import base, score_rows
    t0 = time.time()
    G = GlobalData()
    tz = np.load(os.path.join(RSE_DATA, 'v3', 'tx_scores.npz'))
    v3 = V3Scorer(load_booster(os.path.join(RSE_DATA, 'models', 'V3.json')),
                  pd.Series(tz['score'], index=tz['txId']).loc[G.tx_pos.index].values, G.tx_pos)
    sgnn = FastSGNN(max_steps=15)
    names = [main_name, 'RSE_clean', f'{main_name}_xgbmeta', 'RSE_clean_xgbmeta']
    rses = [load_rse(n, nthread=8) for n in names]
    c = base()
    test = (c['split'] == 'test')
    ill = test & (c['y'] == 1)
    n_ill = int(ill.sum())
    flag = {}
    for r in rses:
        s, thr = score_rows(f'rse:{r.name}', c)
        flag[r.name] = {(int(st), a) for st, a in zip(c['step'][ill & (s >= thr)], c['address'][ill & (s >= thr)])}
    print(f'illicit P2 test rows {n_ill}; flagged: ' + ', '.join(f'{k} {len(v)}' for k, v in flag.items()) +
          f' ({time.time()-t0:.0f}s)', flush=True)
    t6_transfer = pd.read_csv(os.path.join(TASK06, 'transfer', 'per_attack.csv'))
    t6_evade = dict(zip(t6_transfer.attack_id, t6_transfer.evade_sgnn))
    os.makedirs(OUT)
    per = []
    sources = [('trees_D1', True)] + [(f'direct_K{k}', False) for k in (2, 5, 10)]
    for run_name, success_only in sources:
        a = pd.read_csv(os.path.join(TASK06, run_name, 'attacks.csv'), usecols=['attack_id', 'success'])
        ids = a.attack_id[a.success].values if success_only else a.attack_id.values
        run = SavedRun(os.path.join(TASK06, run_name), ids)
        for k, aid in enumerate(ids):
            info = run.info.loc[aid]
            s = score_saved(G, sgnn, v3, rses, run, aid)
            rec = {'source_run': run_name, 'attack_id': int(aid), 'source_model': info['model'], 'K': int(info['K']),
                   'step': int(info['step']), 'address': info['address'], 'source_success': bool(info['success']),
                   'n_targets': len(s['sgnn_prob']), 'sgnn_max_prob_correct': float(s['sgnn_prob'].max()),
                   'sgnn_evade_correct': bool(s['sgnn_prob'].max() < SGNN_THR)}
            if run_name == 'trees_D1':
                rec['sgnn_evade_task6'] = bool(t6_evade[int(aid)])
            else:
                rec['sgnn_evade_task6'] = bool(info['success'])
            for r in rses:
                rec[f'{r.name}_max'] = float(s[r.name].max())
                rec[f'{r.name}_evade'] = bool(s[r.name].max() < r.threshold)
                rec[f'{r.name}_flag_clean'] = (int(info['step']), info['address']) in flag[r.name]
            per.append(rec)
            if (k + 1) % 2000 == 0:
                print(f'  {run_name}: {k+1}/{len(ids)} ({time.time()-t0:.0f}s)', flush=True)
        print(f'{run_name}: {len(ids)} attacks scored ({time.time()-t0:.0f}s)', flush=True)
    per = pd.DataFrame(per)
    per.to_csv(os.path.join(OUT, 'per_attack.csv'), index=False)
    # transfer table (successful source attacks only)
    rows = []
    sp = per[per.source_success]
    for (src, m, K), g in sp.groupby(['source_run', 'source_model', 'K'], sort=False):
        rec = {'source': 'SGNN (task 6 direct)' if src.startswith('direct') else m, 'K': K, 'replayed': len(g)}
        for r in rses:
            ev = g[f'{r.name}_evade']
            fl = g[f'{r.name}_flag_clean']
            removed = {(int(x.step), x.address) for x in g[ev & fl].itertuples()}
            rec[f'{r.name}_share_evade'] = float(ev.mean())
            rec[f'{r.name}_share_evade_among_flagged'] = float(ev[fl].mean()) if fl.any() else np.nan
            rec[f'{r.name}_recall_before'] = len(flag[r.name]) / n_ill
            rec[f'{r.name}_recall_after'] = (len(flag[r.name]) - len(removed)) / n_ill
        rows.append(rec)
    tr = pd.DataFrame(rows)
    tr.to_csv(os.path.join(OUT, 'transfer.csv'), index=False)
    # task-6 SGNN edge-bug effect
    bug = []
    for src, g in per.groupby('source_run', sort=False):
        for K, h in g.groupby('K'):
            bug.append({'source_run': src, 'K': K, 'attacks': len(h),
                        'sgnn_evade_task6': int(h.sgnn_evade_task6.sum()),
                        'sgnn_evade_correct_graph': int(h.sgnn_evade_correct.sum()),
                        'decisions_changed': int((h.sgnn_evade_task6 != h.sgnn_evade_correct).sum()),
                        'evade_to_flagged': int((h.sgnn_evade_task6 & ~h.sgnn_evade_correct).sum()),
                        'flagged_to_evade': int((~h.sgnn_evade_task6 & h.sgnn_evade_correct).sum())})
    bug = pd.DataFrame(bug)
    bug.to_csv(os.path.join(OUT, 'sgnn_edge_bug_effect.csv'), index=False)
    pd.set_option('display.width', 250)
    print(tr.to_string(index=False), flush=True)
    print(bug.to_string(index=False), flush=True)
    print(f'done ({time.time()-t0:.0f}s)', flush=True)


if __name__ == '__main__':
    main()

# -*- coding: utf-8 -*-
# Task 11, step 2: computational cost, read from saved files only (no run, no fit, no scoring).
# Attack time: column 'seconds' of attacks.csv = wall time of one attack inside its worker process, with other workers of the
# same and of other runs active. S1 runs to its end; S2 and S3 stop below the model's lowest threshold (one run serves all
# thresholds). Rows: those flagged at the 1% level. Queries: copied from data\review\eval\step5.csv and checked.
# Output: data\v13\compute_cost.csv (one line per model and item; 'not available' where nothing was logged).
import json
import os
import re

from common import FINAL, LOGS, MODELS, NA, REVIEW_EVAL, ROOT, RSE_DATA, out

import numpy as np
import pandas as pd
from final.evalcommon import Data, short

LEVEL = 'fpr0.01'
CPU = 'CPU (Intel Core i9-14900HX)'
GPU = 'GPU (NVIDIA GeForce RTX 4060 Laptop, 8 GB) + CPU (Intel Core i9-14900HX)'
GPU_MODELS = ('SGNN', 'RSE clean', 'RSE main')


def text(name):
    with open(os.path.join(LOGS, name), encoding='utf-8', errors='replace') as f:
        return f.read()


def grab(name, pat):
    r = re.findall(pat, text(name))
    assert r, (name, pat)
    return float(r[-1].replace(',', ''))


def run_log(m, S):
    sh = short(m)
    for f in (f'task08_{sh}_{S}_K10.log', f'task08_step2_{sh}_{S}_K10.log', f'task09_{sh}_{S}_K10.log'):
        if os.path.exists(os.path.join(LOGS, f)):
            return f
    raise FileNotFoundError((m, S))


def main():
    path = out('compute_cost.csv')
    d = Data()
    s5 = pd.read_csv(os.path.join(REVIEW_EVAL, 'step5.csv'))
    s5 = s5[s5.level == LEVEL].set_index(['model', 'setting'])
    rows = []

    def add(model, category, item, hardware, processes='', n='', mean=NA, median='', queries='', qs='', source='', note=''):
        rows.append({'model': model, 'category': category, 'item': item, 'n': n, 'seconds_mean_or_total': mean,
                     'seconds_median': median, 'mean_queries': queries, 'mean_queries_successful': qs, 'hardware': hardware,
                     'parallel_processes': processes, 'source': source, 'note': note})

    # ------------------------------------------------------------ attacks
    for m in MODELS:
        hw = GPU if m in GPU_MODELS else CPU
        t = d.thr[(m, LEVEL)]
        sc = pd.Series(d.scores[m], index=d.tree_index)
        for S in ('S1', 'S2', 'S3'):
            a = pd.read_csv(os.path.join(d.run_dir(m, S), 'attacks.csv'))
            a = a[sc.loc[a.tree_index].values >= t]
            q = s5.loc[(m, S), 'mean_queries']
            assert abs(a.queries.mean() - q) < 1e-9 and len(a) == s5.loc[(m, S), 'attacked_rows']
            lg = run_log(m, S)
            w = re.search(r'(\d+) workers', text(lg)).group(1)
            no_floor = S != 'S1' and not json.loads(a.search_params.iloc[0]).get('floor')
            add(m, 'attack', S, hw, w, len(a), a.seconds.mean(), a.seconds.median(), q, '',
                os.path.relpath(os.path.join(d.run_dir(m, S), 'attacks.csv'), ROOT) + '; logs\\' + lg,
                'run without the floor stop (slower than with it)' if no_floor else '')
        r = s5.loc[(m, 'S4 Q=1000')]
        add(m, 'attack', 'S4 (Q=1,000)', hw, '4' if m in GPU_MODELS else '7', int(r.attacked_rows), NA, NA,
            r.mean_queries, r.queries_success, 'data\\review\\eval\\step5.csv',
            'time per model not logged: S4 scored several models on the same changes; see the joint lines')
    for lab, f, hw, w, lg in (('V2_r2 alone, CS-XGB, XGBoost, RF, GraphSAGE together', 's4_v2r2-csxgb-xgb-rf-sage', CPU, '7',
                               'task10_step5_s4_cpu.log'),
                              ('SGNN, RSE main, RSE clean together', 's4_sgnn-rse_main-rse_clean', GPU, '4',
                               'task10_step5_s4_gpu.log')):
        s = np.load(os.path.join(REVIEW_EVAL, f + '_scores.npz'))['seconds']
        add(lab, 'attack', 'S4 (Q=1,000), joint run', hw, w, len(s), s.mean(), np.median(s), '', '',
            f'data\\review\\eval\\{f}_scores.npz; logs\\{lg}',
            'all listed models and all four thresholds at once, so an upper bound for one model')
    # ------------------------------------------------------------ training, clean models
    g = pd.read_csv(os.path.join(ROOT, 'tools', 'task04', 'out', 'tree_grid_causal.csv'))
    g = g[(g.protocol == 'P2') & (g.seed == 1)]
    best = json.load(open(os.path.join(ROOT, 'data', 'attacks', 'models', 'models.json'), encoding='utf-8'))['models']
    sgnn = grab('task04_step6_train_P2_causal.log', r't_total: ([\d.]+)')
    add('SGNN', 'training', 'clean model', GPU, '1', '', sgnn, source='logs\\task04_step6_train_P2_causal.log (t_total)',
        note='100 epochs, with the evaluation after every epoch; epoch 10 is used')
    tree = {}
    for m, k in (('RF', 'RF'), ('XGBoost', 'XGB'), ('CS-XGB', 'CS-XGB')):
        q = g[g.model == k]
        one = q[[eval(p) == best[k]['params'] for p in q.params]]
        assert len(q) == 4 and len(one) == 1
        tree[m] = float(one.fit_seconds.iloc[0])
        add(m, 'training', 'clean model', CPU, '1 (24 threads)' if m == 'RF' else '1 (16 threads)', '', tree[m],
            source='tools\\task04\\out\\tree_grid_causal.csv (fit_seconds, seed 1)',
            note=f'the chosen grid point, with scoring the validation rows; all four grid points: {q.fit_seconds.sum():.1f} s')
    info = json.load(open(os.path.join(FINAL, 'sage', 'seed1', 'info.json')))
    add('GraphSAGE', 'training', 'clean model', CPU, '3 (one per seed, 8 threads each)', '', info['seconds_total'],
        source='data\\final\\sage\\seed1\\info.json', note='200 epochs with data loading; three seeds trained at the same time')
    meta = grab('task07_step2_rse_clean.log', r'RSE_clean: .*\((\d+)s\)')
    v3 = grab('task07_step1_v2_v3.log', r'(?m)^V3: .*\((\d+)s\)') - grab('task07_step1_v2_v3.log', r'(?m)^V2: .*\((\d+)s\)')
    add('RSE clean', 'training', 'clean model: PCA and meta-learner only', CPU, '1', '', meta,
        source='logs\\task07_step2_rse_clean.log', note='whole seconds, with data loading')
    add('RSE clean', 'training', 'clean model: transaction view V3 only', CPU, '1', '', v3,
        source='logs\\task07_step1_v2_v3.log', note='whole seconds; two grid points and their evaluation')
    add('RSE clean', 'training', 'clean model: all parts (sum)', GPU, '1', '', sgnn + tree['CS-XGB'] + v3 + meta,
        note='sum of SGNN, CS-XGB, V3, PCA and meta-learner; almost all of it is SGNN')
    # ------------------------------------------------------------ FAAT
    att = {}
    for r in (1, 2):
        for k in ('v2_fit', 'rse_fit', 'v2_val', 'rse_val'):
            att[(r, k)] = grab(f'task07_r{r}_{k}.log', r'done: [\d,]+ attacks in (\d+) s wall')
    refit = {r: grab(f'task07_round{r}_build.log', rf'V2_r{r}: .*\((\d+)s\)') for r in (1, 2)}
    mref = {r: grab(f'task07_round{r}_build.log', rf'RSE_r{r}: .*\((\d+)s\)') - refit[r] for r in (1, 2)}
    for r in (1, 2):
        src = f'logs\\task07_r{r}_v2_fit.log, logs\\task07_r{r}_rse_fit.log'
        add('V2_r2 alone', 'training', f'FAAT round {r}: attacks on the V2 model (fit rows)', CPU, '3', '', att[(r, 'v2_fit')],
            source=f'logs\\task07_r{r}_v2_fit.log', note='wall time of the run; K = 5 and K = 10')
        add('V2_r2 alone', 'training', f'FAAT round {r}: attacks on the ensemble (fit rows)', GPU, '5', '', att[(r, 'rse_fit')],
            source=f'logs\\task07_r{r}_rse_fit.log', note='wall time of the run; K = 5 and K = 10')
        add('V2_r2 alone', 'training', f'FAAT round {r}: refit of V2', CPU, '1', '', refit[r],
            source=f'logs\\task07_round{r}_build.log', note='whole seconds, with reading the attacked rows')
        add('V2_r2 alone', 'training', f'FAAT round {r}: total (sum)', GPU, '', '', att[(r, 'v2_fit')] + att[(r, 'rse_fit')] +
            refit[r], source=src, note='sum of the run times; some runs overlapped in time'
            + ('; round 2 also needs the round-1 ensemble (RSE main, round 1)' if r == 2 else ''))
    for r in (1, 2):
        e = att[(r, 'v2_val')] + att[(r, 'rse_val')]
        add('RSE main', 'training', f'FAAT round {r}: attacks on validation rows', GPU, '5', '', e,
            source=f'logs\\task07_r{r}_v2_val.log, logs\\task07_r{r}_rse_val.log', note='sum of two run wall times')
        add('RSE main', 'training', f'FAAT round {r}: refit of the meta-learner', CPU, '1', '', mref[r],
            source=f'logs\\task07_round{r}_build.log', note='difference of two whole-second timers')
        add('RSE main', 'training', f'FAAT round {r}: total on top of V2 (sum)', GPU, '', '', e + mref[r],
            note=f'the V2 part of round {r} comes on top ({att[(r, "v2_fit")] + att[(r, "rse_fit")] + refit[r]:.0f} s)')
    tot = sum(att.values()) + sum(refit.values()) + sum(mref.values())
    add('RSE main', 'training', 'FAAT rounds 1 and 2: everything (sum)', GPU, '', '', tot,
        note='all attacks, V2 refits and meta-learner refits; without training the clean models')
    for r in (1, 2):
        i = json.load(open(os.path.join(ROOT, 'data', 'review', 'sage', f'faat_r{r}', 'info.json')))
        add('GraphSAGE-FAAT', 'training', f'FAAT round {r}: retraining', CPU, '1 (8 threads)', '', i['seconds_total'],
            source=f'data\\review\\sage\\faat_r{r}\\info.json',
            note='200 epochs with data loading; other runs were active; the attacks are those of V2_r2 (not repeated)')
    add('GraphSAGE-FAAT', 'training', 'both rounds: building the extra nodes', CPU, '1', '', grab('task10_step9b_aug_build.log',
        r'(?m)^(\d+) s\s*$'), source='logs\\task10_step9b_aug_build.log')
    # ------------------------------------------------------------ inference per 1,000 addresses
    b = np.load(os.path.join(RSE_DATA, 'v1', 'base_sgnn.npz'), allow_pickle=True)
    st = b['step']
    L = [x for x in text('task04_step6_train_P2_causal.log').replace('\r', '\n').split('\n') if x.startswith('batch_inference_times')]
    ms = np.array(json.loads(L[-1].split(': ', 1)[1].rstrip().removesuffix('ms')))
    assert len(ms) == 15 and len(L) == 100
    nt = int(((st >= 35) & (st <= 49)).sum())
    add('SGNN', 'inference', 'per 1,000 addresses, forward pass during training', GPU, '1', nt, ms.sum() / 100 / 1000 / nt * 1000,
        source='logs\\task04_step6_train_P2_causal.log (batch_inference_times)',
        note='GPU time of the 15 test-step graphs, mean of 100 epochs; features already built; memory was over 8 GB, so this is slow')
    sec = grab('task07_step1_v1_base.log', r'base outputs: .*\((\d+)s\)')
    add('SGNN', 'inference', 'per 1,000 addresses, full pass over all steps', GPU, '1', len(st), sec / len(st) * 1000,
        source='logs\\task07_step1_v1_base.log', note=f'{sec:.0f} s (whole seconds) for all addresses, with loading and saving; features already built')
    for m in MODELS[1:] + ['GraphSAGE-FAAT']:
        add(m, 'inference', 'per 1,000 addresses', GPU if m in GPU_MODELS else CPU, '', '', NA, source='',
            note='scoring of unchanged addresses was not timed on its own')
    r = pd.DataFrame(rows)
    r.to_csv(path, index=False)
    pd.set_option('display.width', 250)
    print(r.drop(columns=['source', 'note', 'hardware']).to_string())


if __name__ == '__main__':
    main()

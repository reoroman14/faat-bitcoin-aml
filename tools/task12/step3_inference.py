# -*- coding: utf-8 -*-
# Task 12, step 3: inference time of the 8 saved models on every address of test steps 35-49 (labelled or not, the same rows for every
# model), with features, scaled inputs and graphs already built and in memory. One untimed pass, then 3 timed passes; median reported.
#   RF, XGBoost, CS-XGB, V2_r2 alone   CPU, all rows in one call, 16 threads
#   GraphSAGE                          CPU, one step graph per call, 16 threads
#   SGNN                               GPU, one step graph per call, until the scores are in main memory
#   RSE clean, RSE main                everything they need: SGNN forward with the embedding (GPU), PCA, V2, V3 on the transactions of
#                                      the step and its max / mean per address, meta-learner (CPU, 16 threads)
# Scores are compared with the saved ones on the labelled test rows. Other processes: CPU time used by every other process during the
# timed passes of each model. Output: data\v13\inference_time.csv. No saved score is written.
import os
import statistics
import time

from t12 import FINAL, RSE_DATA, out

import numpy as np
import pandas as pd
import psutil
import scipy.sparse as sp
import torch

STEPS, NT, REP = range(35, 50), 16, 3
CPU = 'CPU (Intel Core i9-14900HX, 16 threads)'
GPU = 'GPU (NVIDIA GeForce RTX 4060 Laptop)'


def cpu_by_process():
    r = {}
    for p in psutil.process_iter(['pid', 'name', 'cpu_times']):
        c = p.info['cpu_times']
        if c and p.info['pid'] not in (0, os.getpid()):
            r[(p.info['pid'], p.info['name'])] = c.user + c.system
    return r


def busy(a, b, sec):
    # other processes that used more than 5% of one core during the timed passes
    u = sorted(((v - a[k]) / sec, k[1]) for k, v in b.items() if k in a and (v - a[k]) / sec > 0.05)[::-1]
    return u


def main():
    path = out('inference_time.csv')
    torch.set_num_threads(NT)
    from attack.data import load_edges, load_tx_features
    from attack.models import load_models
    from final.evalcommon import Data
    from final.sage import load_net, load_scaler, load_step, scale, torch_adj
    from rse.rse_model import load_rse
    from rse.sgnn_fast import FastSGNN
    from rse.views import load_booster
    d = Data()
    c = np.load(os.path.join(RSE_DATA, 'base_components.npz'), allow_pickle=False)
    assert (c['tree_index'] == d.tree_index).all()
    b = np.load(os.path.join(RSE_DATA, 'v1', 'base_sgnn.npz'), allow_pickle=False)
    first = int((b['step'] < 35).sum())
    # ---- inputs
    steps = {t: load_step(t) for t in STEPS}
    addr = np.concatenate([steps[t]['addr'] for t in STEPS])
    size = [len(steps[t]['addr']) for t in STEPS]
    N = len(addr)
    assert (addr == b['address'][first:]).all()
    X = np.concatenate([steps[t]['Xaddr'] for t in STEPS]).astype(np.float64)
    lab = c['node'][d.test].astype('int64') - first
    assert (addr[lab] == c['address'][d.test]).all()
    mn, sc = load_scaler()
    sage_in = [(torch.as_tensor(scale(steps[t]['Xaddr'], mn, sc)),
                torch_adj(sp.load_npz(os.path.join(FINAL, 'sage', 'graphs', f'step_{t:02d}.npz')))) for t in STEPS]
    S = FastSGNN(max_steps=1)
    sg_in = []
    for t in STEPS:
        q = S.step(t)
        sg_in.append(S._build(q.Xaddr_g, q.Xtx_g, q.in_addr, q.in_tx, q.out_addr, q.out_tx, q.hyper_w))
    S._steps.clear()
    torch.cuda.empty_cache()
    tf = load_tx_features()
    k = tf['time_step'].astype(int) >= 35
    Xtx, ids = tf['X'][k], tf['txId'][k]
    e = load_edges()
    e = e[e.time_step >= 35][['address', 'txId', 'time_step']].drop_duplicates(['address', 'txId'])
    pos = pd.Series(np.arange(N), index=pd.MultiIndex.from_arrays([addr, np.repeat(list(STEPS), size)]))
    en = pos.loc[pd.MultiIndex.from_frame(e[['address', 'time_step']])].values
    et = pd.Series(np.arange(len(ids)), index=ids).loc[e.txId.values].values
    o = np.argsort(en, kind='stable')
    en, et = en[o], et[o]
    starts = np.flatnonzero(np.r_[True, en[1:] != en[:-1]])
    assert len(starts) == N
    cnt = np.diff(np.r_[starts, len(en)])
    # ---- models
    trees = load_models(('RF', 'XGB'), n_jobs=NT)
    md = os.path.join(RSE_DATA, 'models')
    bo = {f: load_booster(os.path.join(md, f), NT) for f in ('V2_r0.json', 'V2_r2.json', 'V3.json')}
    net = load_net(1)
    rse = {m: load_rse(f, NT) for m, f in (('RSE clean', 'RSE_clean'), ('RSE main', 'RSE_r2'))}

    def sgnn(emb=False):
        P, E = [], []
        with torch.no_grad():
            for hd, hy in sg_in:
                P.append(torch.softmax(S.model(hetero_data=hd, hyper_data=hy), dim=1)[:, 1].cpu().numpy())
                if emb:
                    E.append(S._emb.cpu().numpy())
        p = np.concatenate(P).astype(np.float64)
        return (p, np.concatenate(E)) if emb else p

    def sage():
        with torch.no_grad():
            return np.concatenate([torch.softmax(net(x, a), dim=1)[:, 1].numpy() for x, a in sage_in]).astype(np.float64)

    def ensemble(m):
        r = rse[m]
        p, emb = sgnn(True)
        s = bo['V3.json'].inplace_predict(Xtx).astype(np.float64)[et]
        return r.predict(r.frame(p, emb, r.v2_score(X), np.maximum.reduceat(s, starts), np.add.reduceat(s, starts) / cnt))

    one = f'all {N:,} addresses in one call'
    per = f'one step graph per call ({min(size):,}-{max(size):,} addresses)'
    run = [('SGNN', sgnn, GPU, per), ('RF', lambda: trees['RF'].score(X), CPU, one), ('XGBoost', lambda: trees['XGB'].score(X), CPU, one),
           ('CS-XGB', lambda: bo['V2_r0.json'].inplace_predict(X).astype(np.float64), CPU, one), ('GraphSAGE', sage, CPU, per),
           ('RSE clean', lambda: ensemble('RSE clean'), GPU + ' for SGNN + ' + CPU, 'SGNN: ' + per + '; rest: ' + one),
           ('V2_r2 alone', lambda: bo['V2_r2.json'].inplace_predict(X).astype(np.float64), CPU, one),
           ('RSE main', lambda: ensemble('RSE main'), GPU + ' for SGNN + ' + CPU, 'SGNN: ' + per + '; rest: ' + one)]
    bat = psutil.sensors_battery()
    print(f'{N:,} addresses, {len(ids):,} transactions, {len(lab):,} labelled; on mains power: {bat.power_plugged if bat else "?"}')
    time.sleep(5)
    psutil.cpu_percent(None)
    time.sleep(5)
    print('whole-machine CPU use before the first run:', psutil.cpu_percent(None), '%', flush=True)
    rows = []
    for m, f, hw, batch in run:
        f()
        time.sleep(2)
        torch.cuda.synchronize()
        a, w0, ts = cpu_by_process(), time.perf_counter(), []
        for _ in range(REP):
            t0 = time.perf_counter()
            p = f()
            ts.append(time.perf_counter() - t0)
        u = busy(a, cpu_by_process(), time.perf_counter() - w0)
        assert len(p) == N and np.isfinite(p).all()
        saved = d.scores[m][d.test]
        df = np.abs(p[lab] - saved)
        t1 = d.thr[(m, 'fpr0.01')]
        med = statistics.median(ts)
        rows.append({'model': m, 'addresses_scored': N, 'seconds_run_1': ts[0], 'seconds_run_2': ts[1], 'seconds_run_3': ts[2],
                     'seconds_median': med, 'seconds_per_1000_addresses': med / N * 1000, 'hardware': hw, 'batch': batch,
                     'rows_compared': len(lab), 'max_abs_score_difference': df.max(),
                     'decisions_changed_at_1pct': int(((p[lab] >= t1) != (saved >= t1)).sum()),
                     'other_processes_cores': round(sum(x for x, _ in u), 2), 'busiest_other_processes':
                     '; '.join(f'{n} {x:.2f}' for x, n in u[:4]) or 'none above 0.05 of a core'})
        print(rows[-1], flush=True)
    print('GPU memory peak', torch.cuda.max_memory_allocated() / 2 ** 30, 'GiB; reserved', torch.cuda.max_memory_reserved() / 2 ** 30)
    pd.DataFrame(rows).to_csv(path, index=False)


if __name__ == '__main__':
    main()

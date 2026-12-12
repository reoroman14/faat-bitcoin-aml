# -*- coding: utf-8 -*-
# Task 19, part 3: false-alarm cost on licit addresses.
#   python p3.py sample          2,000 licit P2 test rows (steps 35-49), stratified by step (src\rse\rows.stratified, seed 1), drawn among the
#                                licit test rows that none of V2-FAAT, CS-XGBoost, XGBoost and RF flags at its 2% validation-FPR threshold.
#                                One sample for all models. Output: data\v19\p3_sample.csv
#   python p3.py run <workers> [--rows n] [--out name]
#                                three draws per address (seeds 1, 2, 3; RandomState([seed, step, crc32(address), 19])). A draw: the length L
#                                uniform in {1, 2, 3}; L operations one after the other, each drawn as in S4 (src\review\s4.stream): the
#                                operation type uniform among the types (A1-A6) with a candidate in the task-5 grid (src\attack\search.
#                                candidates) within the budget (K = 10 new transactions, B = 0.01 BTC), then one candidate of that type
#                                uniform; a candidate rejected by the task-5 checker (src\attack\feasibility.check, fee reserve B) is dropped
#                                and another is drawn. If no candidate is left before L operations, the draw starts again (L redrawn), at
#                                most 20 times; otherwise the draw has no feasible sequence and is counted. D1 donors. The row of the changed
#                                address is rebuilt (src\attack2\rebuild2.rebuild_rows) and scored by the four P2 models.
#                                Output: data\v19\<name>\draws.csv, rows.npz (unchanged and changed row per draw)
#   python p3.py analyse         false-alarm rate after the change at validation FPR 0.5%, 1%, 2% per model, overall and per operation (a draw
#                                counts under every operation it contains), 95% bootstrap intervals over addresses (the three draws of an
#                                address stay together; 10,000 resamples, RandomState(1)); natural comparison on the unchanged licit test rows.
#                                Output: data\v19\p3_far.csv, p3_natural.csv
import json
import os
import sys
import time
import zlib
from multiprocessing import Pool

for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task19')
from t19 import B_SAT, GUARD_GB, K, LV, LVTXT, MAX_WORKERS, REG, V19, MemWatch, free_ram, load_model, refuse_if_exists, thresholds  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

MODELS = ('v2r2', 'csxgb', 'xgb', 'rf')
N, SEEDS, MAX_TRIES = 2000, (1, 2, 3), 20
OPS = ('A1', 'A2', 'A3', 'A4', 'A5', 'A6')
_W = {}


def sample():
    out = os.path.join(V19, 'p3_sample.csv')
    refuse_if_exists(out)
    from ev19 import base, model_scores
    from rse.rows import stratified
    c = base()
    lic = (c['step'] >= 35) & (c['y'] == 0)
    flag = {k: model_scores(k) >= thresholds(k)['fpr0.02'] for k in MODELS}
    pool = lic & ~np.any([flag[k] for k in MODELS], axis=0)
    df = pd.DataFrame({'step': c['step'][pool].astype('int64'), 'address': c['address'][pool], 'tree_index': c['tree_index'][pool]})
    s = stratified(df, N, 1).reset_index(drop=True)
    s.to_csv(out, index=False)
    print(f'licit P2 test rows {int(lic.sum())}; flagged at 2% by V2-FAAT / CS-XGBoost / XGBoost / RF: '
          f'{[int((lic & flag[k]).sum()) for k in MODELS]}; by at least one: {int((lic & ~pool).sum())}; pool {int(pool.sum())}; sample {len(s)}')
    S = {k: model_scores(k) for k in MODELS}
    pos = pd.Series(np.arange(len(c['tree_index'])), index=c['tree_index']).loc[s.tree_index].values
    for k in MODELS:
        th = thresholds(k)
        print(REG[k][0], {LVTXT[lv]: int((S[k][pos] >= th[lv]).sum()) for lv in LV}, 'sampled addresses flagged before any change')


def init_worker():
    from attack.local_rebuild import GlobalData
    from attack.market import FeeTable
    from attack2.donors2 import VecDonor
    from review.common import FEE_TABLE
    G = GlobalData()
    G.fees = FeeTable(pd.read_csv(FEE_TABLE))
    G.vecdonor = VecDonor(G.edges, G.tx_class, G.tx_X, G.tx_pos, 'D1')
    G.keep_changed_features = False
    _W.update(G=G, models={k: load_model(k, 1) for k in MODELS})


def draw(s0, open_a, fees, rng):
    # (final state, tries) or (None, tries)
    from attack.feasibility import check
    from attack.search import candidates
    for tries in range(1, MAX_TRIES + 1):
        L = int(rng.randint(1, 4))
        cur = s0
        for _ in range(L):
            pool = {}
            for name, _, st in candidates(cur, fees):
                if st.n_new_tx <= K and st.extra_fee <= B_SAT:
                    pool.setdefault(name, []).append(st)
            nxt = None
            while pool:
                name = sorted(pool)[int(rng.randint(len(pool)))]
                st = pool[name].pop(int(rng.randint(len(pool[name]))))
                if not pool[name]:
                    del pool[name]
                if not check(s0, st, K, B_SAT, opening_a=open_a, reserve=None):
                    nxt = st
                    break
            if nxt is None:
                cur = None
                break
            cur = nxt
        if cur is not None:
            return cur, tries, L
    return None, MAX_TRIES, None


def one(rec):
    from attack.feasibility import opening_need, paid_fee
    from attack.local_rebuild import extract_state
    from attack.state import clear_frame_cache
    from attack2.rebuild2 import rebuild_rows
    while free_ram() < GUARD_GB:
        time.sleep(3)
    G = _W['G']
    a, t = rec['address'], int(rec['step'])
    t0 = time.time()
    clear_frame_cache()
    s0 = extract_state(G, a, t)
    open_a = opening_need(s0)
    x0 = rebuild_rows(G, [(s0, [a])])[0]
    out = []
    for seed in SEEDS:
        rng = np.random.RandomState([seed, t, zlib.crc32(a.encode('utf-8')), 19])
        st, tries, L = draw(s0, open_a, G.fees, rng)
        r = {'address': a, 'step': t, 'tree_index': rec['tree_index'], 'seed': seed, 'tries': tries, 'feasible': st is not None}
        if st is None:
            r.update(x=np.full(len(x0), np.nan), x0=x0)
        else:
            x = rebuild_rows(G, [(st, [a])])[0]
            ops = [dict(o) for o in st.ops]
            r.update(L=L, n_ops=len(ops), ops=json.dumps(ops, default=float), op_types=' '.join(o['op'] for o in ops),
                     n_new_tx=st.n_new_tx, extra_fee_sat=paid_fee(s0, st), net_fee_change_sat=st.extra_fee,
                     new_addresses=json.dumps(list(st.new_addresses)), x=x, x0=x0)
            for k, m in _W['models'].items():
                r['score_' + k] = float(m.score(x[None, :])[0])
        for k, m in _W['models'].items():
            r['score0_' + k] = float(m.score(x0[None, :])[0])
        r['seconds'] = time.time() - t0
        out.append(r)
    return out


def run(workers, nrows, name):
    assert workers <= MAX_WORKERS
    out = os.path.join(V19, name)
    refuse_if_exists(out)
    mem = MemWatch()
    s = pd.read_csv(os.path.join(V19, 'p3_sample.csv'))
    if nrows:
        s = s.iloc[np.sort(np.random.RandomState(1).choice(len(s), nrows, replace=False))]
    recs = s.to_dict('records')
    print(f'{name}: {len(recs)} addresses x {len(SEEDS)} draws; {workers} workers; {mem.txt()}', flush=True)
    t0, res = time.time(), []
    every = max(1, len(recs) // 40)
    with Pool(workers, initializer=init_worker) as p:
        for i, r in enumerate(p.imap(one, recs, chunksize=1)):
            res += r
            if (i + 1) % every == 0 or i + 1 == len(recs):
                e = time.time() - t0
                print(f'{i + 1}/{len(recs)} addresses, {e:.0f} s, estimate for all {e / (i + 1) * len(recs):.0f} s; {mem.txt()}', flush=True)
    os.makedirs(out)
    X = np.vstack([r.pop('x') for r in res])
    X0 = np.vstack([r.pop('x0') for r in res])
    d = pd.DataFrame(res)
    d.insert(0, 'draw_id', np.arange(len(d)))
    d.to_csv(os.path.join(out, 'draws.csv'), index=False)
    np.savez_compressed(os.path.join(out, 'rows.npz'), draw_id=d.draw_id.values, X=X, X0=X0)
    # check: the unchanged row rebuilt here is the saved row of the address
    from ev19 import base
    c = base()
    pos = pd.Series(np.arange(len(c['tree_index'])), index=c['tree_index']).loc[d.tree_index].values
    dx = np.abs(X0 - c['X'][pos]).max()
    print(f'done in {time.time() - t0:.0f} s; {len(d)} draws; no feasible sequence: {int((~d.feasible).sum())}; mean tries '
          f'{d.tries.mean():.2f}; {d.seconds.mean():.2f} s per address; largest |rebuilt unchanged row - saved row| {dx:.2e}; {mem.txt()}')


def natural_groups(c, m):
    # groups of unchanged licit test rows: two transactions only (total_txs = 2), one transaction with 3+ outputs, at least one output of
    # a step-t transaction spending from the address to an address first seen in that transaction ("new address"), all
    from attack.data import load_edges
    e = load_edges()
    first = e.sort_values(['block_number', 'txId'], kind='mergesort').drop_duplicates('address')[['address', 'txId']]
    first_tx = pd.Series(first.txId.values, index=first.address.values)
    X = c['X'][m]
    addr, step = c['address'][m], c['step'][m]
    key = pd.DataFrame({'address': addr, 'time_step': step, 'i': np.arange(len(addr))})
    ea = e.merge(key, on=['address', 'time_step'])
    one_tx = X[:, 5] == 1
    # transactions of the address in its step
    ntx_step = ea.groupby('i').txId.nunique().reindex(np.arange(len(addr)), fill_value=0).values
    nout = ea.groupby('i').tx_n_out.max().reindex(np.arange(len(addr)), fill_value=0).values
    spends = ea[ea.direction == 'in'][['i', 'txId']].drop_duplicates()
    outs = e[e.direction == 'out'][['txId', 'address']]
    so = spends.merge(outs, on='txId')
    so = so[so.address.map(first_tx).values == so.txId.values]
    new_out = np.zeros(len(addr), bool)
    new_out[so.i.unique()] = True
    return {'all licit addresses': np.ones(len(addr), bool), 'two transactions only': X[:, 5] == 2,
            'one transaction with 3+ outputs': one_tx & (ntx_step == 1) & (nout >= 3),
            'at least one output to a new address': new_out}


def analyse():
    outs = [os.path.join(V19, f) for f in ('p3_far.csv', 'p3_natural.csv')]
    refuse_if_exists(*outs)
    from ev19 import base, model_scores
    d = pd.read_csv(os.path.join(V19, 'p3_draws', 'draws.csv'))
    th = {k: thresholds(k) for k in MODELS}
    f = d[d.feasible].reset_index(drop=True)
    addr_code, addrs = pd.factorize(f.address + '|' + f.step.astype(str))
    n_addr = len(pd.unique(d.address + '|' + d.step.astype(str)))
    groups = {'all': np.ones(len(f), bool)}
    for o in OPS:
        groups[o] = f.op_types.str.split().apply(lambda v: o in v).values
    groups['1 operation'], groups['2 operations'], groups['3 operations'] = f.n_ops.values == 1, f.n_ops.values == 2, f.n_ops.values == 3
    flags = {(k, lv): (f['score_' + k].values >= th[k][lv]).astype(float) for k in MODELS for lv in LV}
    rng = np.random.RandomState(1)
    W = np.empty((10000, len(f)))
    na = len(addrs)
    for i in range(10000):
        W[i] = np.bincount(rng.randint(0, na, na), minlength=na)[addr_code]
    rec = []
    for g, gm in groups.items():
        Wg = W[:, gm]
        den = Wg.sum(axis=1)
        for k in MODELS:
            for lv in LV:
                v = flags[(k, lv)][gm]
                e = v.mean() if gm.any() else np.nan
                bs = (Wg @ v) / np.where(den > 0, den, np.nan)
                lo, hi = np.nanpercentile(bs, [2.5, 97.5]) if gm.any() else (np.nan, np.nan)
                rec.append({'group': g, 'model': REG[k][0], 'model_key': k, 'level': LVTXT[lv], 'threshold': th[k][lv], 'draws': int(gm.sum()),
                            'addresses': int(len(np.unique(addr_code[gm]))), 'flagged_draws': int(v.sum()), 'false_alarm_rate': e,
                            'ci_low': lo, 'ci_high': hi})
    r = pd.DataFrame(rec)
    r['sample_addresses'] = n_addr
    r['draws_total'] = len(d)
    r['draws_without_feasible_sequence'] = int((~d.feasible).sum())
    r['addresses_without_any_feasible_sequence'] = int((~d.groupby(['address', 'step']).feasible.any()).sum())
    r.to_csv(outs[0], index=False)
    # natural comparison
    c = base()
    m = (c['step'] >= 35) & (c['y'] == 0)
    G = natural_groups(c, m)
    nat = []
    for g, gm in G.items():
        for k in MODELS:
            s = model_scores(k)[m]
            for lv in LV:
                fl = s[gm] >= th[k][lv]
                nat.append({'group': g, 'model': REG[k][0], 'model_key': k, 'level': LVTXT[lv], 'licit_rows': int(gm.sum()),
                            'flagged': int(fl.sum()), 'false_alarm_rate': fl.mean()})
    pd.DataFrame(nat).to_csv(outs[1], index=False)
    pd.set_option('display.width', 250, 'display.max_columns', 30)
    print(r[r.group == 'all'].round(4).to_string())
    print(r[r.level == '1%'].pivot_table(index='group', columns='model', values='false_alarm_rate').round(4).to_string())
    print(pd.DataFrame(nat).pivot_table(index=['group', 'level'], columns='model', values='false_alarm_rate').round(4).to_string())


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'sample':
        sample()
    elif cmd == 'run':
        a = sys.argv
        run(int(a[2]), int(a[a.index('--rows') + 1]) if '--rows' in a else 0, a[a.index('--out') + 1] if '--out' in a else 'p3_draws')
    elif cmd == 'analyse':
        analyse()

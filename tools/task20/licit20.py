# -*- coding: utf-8 -*-
# Task 20, parts B and D: changes of licit test addresses.
#   python licit20.py rebuild <workers>
#       the 6,000 saved task-19 part-3 changes (data\v19\p3_draws\draws.csv, the 2,000 addresses of data\v19\p3_sample.csv) rebuilt from
#       their saved operations: starting state src\attack\local_rebuild.extract_state (read from the licit store, tools\task20\store20.py),
#       every operation applied with tools\task14\ops14.apply_op
#       (imported; it checks the fee and the new transactions and addresses of each operation), the task-5 checker rerun (K = 10, B = 0.01
#       BTC, fee reserve B), the row of the changed address recomputed (D1) and compared with the saved row (rows.npz).
#       Output: data\v20\p2_t19_rebuilt\ (draws.csv, rows.npz)
#   python licit20.py heldout <split> <workers>
#       held-out licit changes: for every address of the sample (P2: data\v19\p3_sample.csv; P3: data\v20\p3_sample.csv), three new
#       sequences with seeds 11, 12, 13 (RandomState([seed, step, crc32(address), 19]), as task 19), drawn as in task 19 part 3 but from the
#       extended operation values of tasks 14 and 15 (the grid of V2-FAAT-x, tools\task14\ops14.candidates_ext) instead of the task-5 grid:
#       only candidates whose value is outside the task-5 grid (operation record with key 'ext'). Same length rule (1-3), same checker and
#       fee reserve, up to 20 restarts, D1 donors. Output: data\v20\<split>_heldout\ (draws.csv, rows.npz)
#   python licit20.py sample_p3
#       2,000 licit P3 test addresses (steps 25-34) that none of CS-XGBoost-P3, V2-FAAT-P3 (V2-FAAT-solo on P3) and V2-FAAT-bal-P3 flags at
#       its 2% validation-FPR threshold, stratified by step (src\rse\rows.stratified, seed 1). Output: data\v20\p3_sample.csv
#   python licit20.py draws_p3 <workers>
#       three changes per P3 sample address with the task-19 generator (tools\task19\p3.draw, seeds 1, 2, 3, as task 19).
#       Output: data\v20\p3_draws\ (draws.csv, rows.npz)
# Refuses to overwrite.
import json
import os
import sys
import time
import zlib
from multiprocessing import Pool

for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task20')
from t20 import B_SAT, GUARD_GB, K, MAX_WORKERS, ROOT, V19, V20, MemWatch, free_ram, refuse_if_exists  # noqa: E402

sys.path.insert(1, os.path.join(ROOT, 'tools', 'task14'))
sys.path.insert(1, os.path.join(ROOT, 'tools', 'task19'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

MAX_TRIES = 20
_W = {}


def draw_ext(s0, open_a, fees, rng):
    # COPY of tools\task19\p3.draw; change: the candidates are those of ops14.candidates_ext whose value is outside the task-5 grid
    from attack.feasibility import check
    from ops14 import candidates_ext
    for tries in range(1, MAX_TRIES + 1):
        L = int(rng.randint(1, 4))
        cur = s0
        for _ in range(L):
            pool = {}
            for name, _, st in candidates_ext(cur, fees):
                if 'ext' in st.ops[-1] and st.n_new_tx <= K and st.extra_fee <= B_SAT:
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


def init_worker():
    # small worker: starting states from the licit store, transaction features memory-mapped (tools\task20\store20.py)
    import store20
    _W['G'] = store20.load()


def start(rec):
    from attack.feasibility import opening_need
    import store20
    from attack.state import clear_frame_cache
    from attack2.rebuild2 import rebuild_rows
    while free_ram() < GUARD_GB:
        time.sleep(3)
    G = _W['G']
    clear_frame_cache()
    G.vecdonor._ids_cache.clear()
    G.vecdonor._vec_cache.clear()
    s0 = store20.state(rec['tree_index'], G)
    assert s0.a == rec['address'] and s0.t == int(rec['step'])
    return G, s0, opening_need(s0), rebuild_rows(G, [(s0, [rec['address']])])[0]


def rebuild_one(rec):
    # rec: address, step, tree_index, draws = list of (draw_id, ops json, n_new_tx, extra_fee_sat)
    from attack.feasibility import check, paid_fee
    from attack2.rebuild2 import rebuild_rows
    from ops14 import apply_op
    t0 = time.time()
    G, s0, open_a, x0 = start(rec)
    out = []
    for draw_id, ops, n_new, fee in rec['draws']:
        cur, note = s0, ''
        try:
            for o in json.loads(ops):
                cur = apply_op(cur, G.fees, o)
        except Exception as e:  # noqa: BLE001
            cur, note = None, f'{type(e).__name__}: {e}'
        r = {'draw_id': draw_id, 'address': rec['address'], 'step': rec['step'], 'tree_index': rec['tree_index'], 'rebuilt': cur is not None,
             'note': note}
        if cur is not None:
            v = check(s0, cur, K, B_SAT, opening_a=open_a, reserve=None)
            r.update(checker_violations=len(v), new_tx_equal=cur.n_new_tx == n_new, fee_equal=paid_fee(s0, cur) == fee,
                     x=rebuild_rows(G, [(cur, [rec['address']])])[0])
        else:
            r['x'] = np.full(len(x0), np.nan)
        r['x0'] = x0
        r['seconds'] = time.time() - t0
        out.append(r)
    return out


def draw_one(rec):
    # rec: address, step, tree_index, seeds, gen ('ext' or 't19')
    from attack.feasibility import paid_fee
    from attack2.rebuild2 import rebuild_rows
    t0 = time.time()
    G, s0, open_a, x0 = start(rec)
    if rec['gen'] == 'ext':
        gen = draw_ext
    else:
        import p3 as P3MOD
        gen = P3MOD.draw
    a, t = rec['address'], int(rec['step'])
    out = []
    for seed in rec['seeds']:
        rng = np.random.RandomState([seed, t, zlib.crc32(a.encode('utf-8')), 19])
        st, tries, L = gen(s0, open_a, G.fees, rng)
        r = {'address': a, 'step': t, 'tree_index': rec['tree_index'], 'seed': seed, 'tries': tries, 'feasible': st is not None}
        if st is None:
            r.update(x=np.full(len(x0), np.nan), x0=x0)
        else:
            ops = [dict(o) for o in st.ops]
            r.update(L=L, n_ops=len(ops), ops=json.dumps(ops, default=float), op_types=' '.join(o['op'] for o in ops), n_new_tx=st.n_new_tx,
                     extra_fee_sat=paid_fee(s0, st), net_fee_change_sat=st.extra_fee, new_addresses=json.dumps(list(st.new_addresses)),
                     ext=' '.join(str(o.get('ext', '')) for o in ops), x=rebuild_rows(G, [(st, [a])])[0], x0=x0)
        r['seconds'] = time.time() - t0
        out.append(r)
    return out


def pool_run(fn, recs, workers, label):
    assert workers <= MAX_WORKERS
    mem = MemWatch()
    print(f'{label}: {len(recs)} addresses; {workers} workers; {mem.txt()}', flush=True)
    t0, res = time.time(), []
    every = max(1, len(recs) // 20)
    with Pool(workers, initializer=init_worker) as p:
        for i, r in enumerate(p.imap(fn, recs, chunksize=2)):
            res += r
            if (i + 1) % every == 0 or i + 1 == len(recs):
                e = time.time() - t0
                print(f'{i + 1}/{len(recs)} addresses, {e:.0f} s, estimate for all {e / (i + 1) * len(recs):.0f} s; {mem.txt()}', flush=True)
    return res, time.time() - t0, mem


def save(res, out):
    os.makedirs(out)
    X = np.vstack([r.pop('x') for r in res])
    X0 = np.vstack([r.pop('x0') for r in res])
    d = pd.DataFrame(res)
    if 'draw_id' not in d:
        d.insert(0, 'draw_id', np.arange(len(d)))
    d.to_csv(os.path.join(out, 'draws.csv'), index=False)
    np.savez_compressed(os.path.join(out, 'rows.npz'), draw_id=d.draw_id.values, X=X, X0=X0)
    return d, X, X0


def check_x0(d, X0):
    from rse.rows import base
    c = base()
    pos = pd.Series(np.arange(len(c['tree_index'])), index=c['tree_index']).loc[d.tree_index].values
    return float(np.abs(X0 - c['X'][pos]).max())


def rebuild(workers, nrows=0):
    out = os.path.join(V20, 'p2_t19_rebuilt' if not nrows else 'pilot_rebuilt')
    refuse_if_exists(out)
    d = pd.read_csv(os.path.join(V19, 'p3_draws', 'draws.csv'))
    z = np.load(os.path.join(V19, 'p3_draws', 'rows.npz'))
    assert (z['draw_id'] == d.draw_id.values).all()
    recs = []
    for (a, t, ti), g in d.groupby(['address', 'step', 'tree_index'], sort=False):
        recs.append({'address': a, 'step': int(t), 'tree_index': int(ti),
                     'draws': [(int(r.draw_id), r.ops, int(r.n_new_tx), int(r.extra_fee_sat)) for r in g.itertuples()]})
    if nrows:
        recs = recs[:nrows]
    res, sec, mem = pool_run(rebuild_one, recs, workers, 'rebuild of the task-19 changes')
    res.sort(key=lambda r: r['draw_id'])
    dd, X, X0 = save(res, out)
    Xs = z['X'][dd.draw_id.values]
    diff = np.abs(X - Xs)
    print(f'done in {sec:.0f} s; {len(dd)} draws; rebuilt {int(dd.rebuilt.sum())}; checker violations {int(dd.checker_violations.sum())}; '
          f'new tx equal {int(dd.new_tx_equal.sum())}; fee equal {int(dd.fee_equal.sum())}; rows identical to the saved rows '
          f'{int((diff == 0).all(axis=1).sum())}; largest |rebuilt - saved| {np.nanmax(diff):.2e}; largest |unchanged row - saved row| '
          f'{check_x0(dd, X0):.2e}; {mem.txt()}', flush=True)


def sample_file(split):
    return os.path.join(V19, 'p3_sample.csv') if split == 'P2' else os.path.join(V20, 'p3_sample.csv')


def heldout(split, workers, nrows=0):
    out = os.path.join(V20, f'{split.lower()}_heldout' if not nrows else f'pilot_{split.lower()}_heldout')
    refuse_if_exists(out)
    s = pd.read_csv(sample_file(split))
    if nrows:
        s = s.iloc[np.sort(np.random.RandomState(1).choice(len(s), nrows, replace=False))]
    recs = [{'address': r.address, 'step': int(r.step), 'tree_index': int(r.tree_index), 'seeds': (11, 12, 13), 'gen': 'ext'}
            for r in s.itertuples()]
    res, sec, mem = pool_run(draw_one, recs, workers, f'{split} held-out licit changes (extended grid, seeds 11-13)')
    d, X, X0 = save(res, out)
    print(f'done in {sec:.0f} s; {len(d)} draws; no feasible sequence {int((~d.feasible).sum())}; mean tries {d.tries.mean():.2f}; '
          f'largest |unchanged row - saved row| {check_x0(d, X0):.2e}; {mem.txt()}', flush=True)


def sample_p3():
    out = os.path.join(V20, 'p3_sample.csv')
    refuse_if_exists(out)
    from ev20 import P3_MODELS, base, model_scores, thresholds
    from rse.rows import stratified
    c = base()
    lic = (c['step'] >= 25) & (c['step'] <= 34) & (c['y'] == 0)
    flag = {k: model_scores(k) >= thresholds(k)['fpr0.02'] for k in P3_MODELS}
    pool = lic & ~np.any(list(flag.values()), axis=0)
    df = pd.DataFrame({'step': c['step'][pool].astype('int64'), 'address': c['address'][pool], 'tree_index': c['tree_index'][pool]})
    s = stratified(df, 2000, 1).reset_index(drop=True)
    s.to_csv(out, index=False)
    print(f'licit P3 test rows {int(lic.sum())}; flagged at 2%: ' + ', '.join(f'{P3_MODELS[k][0]} {int((lic & flag[k]).sum())}' for k in P3_MODELS)
          + f'; by at least one {int((lic & ~pool).sum())}; pool {int(pool.sum())}; sample {len(s)}')


def draws_p3(workers, nrows=0):
    out = os.path.join(V20, 'p3_draws' if not nrows else 'pilot_p3_draws')
    refuse_if_exists(out)
    s = pd.read_csv(sample_file('P3'))
    if nrows:
        s = s.iloc[np.sort(np.random.RandomState(1).choice(len(s), nrows, replace=False))]
    recs = [{'address': r.address, 'step': int(r.step), 'tree_index': int(r.tree_index), 'seeds': (1, 2, 3), 'gen': 't19'}
            for r in s.itertuples()]
    res, sec, mem = pool_run(draw_one, recs, workers, 'P3 licit changes (task-19 generator, seeds 1-3)')
    d, X, X0 = save(res, out)
    print(f'done in {sec:.0f} s; {len(d)} draws; no feasible sequence {int((~d.feasible).sum())}; mean tries {d.tries.mean():.2f}; '
          f'largest |unchanged row - saved row| {check_x0(d, X0):.2e}; {mem.txt()}', flush=True)


if __name__ == '__main__':
    a = sys.argv
    n = int(a[a.index('--rows') + 1]) if '--rows' in a else 0
    if a[1] == 'rebuild':
        rebuild(int(a[2]), n)
    elif a[1] == 'heldout':
        heldout(a[2], int(a[3]), n)
    elif a[1] == 'sample_p3':
        sample_p3()
    elif a[1] == 'draws_p3':
        draws_p3(int(a[2]), n)

# -*- coding: utf-8 -*-
# Task 20, part A: V2-FAAT-solo and V2-FAAT-bal (balanced FAAT), P2 seeds 1-3 and P3 seed 1.
#   python train20.py check
#       V2 round 0 refitted with the code below (seed 1, no augmentation) must give the CS-XGBoost scores (data\rse\models\V2_r0.json)
#       exactly: largest difference 0 on every labelled row. Output: data\v20\check_round0.csv
#   python train20.py targets <split> <r> <variant> <seed>
#       illicit fit rows that the round-(r-1) model flags at its own threshold (task 7). Round 0 is CS-XGBoost (P2) or CS-XGBoost-P3, the
#       same for both variants and all seeds, so round 1 has one target list per split (variant and seed are ignored for r = 1).
#       Output: data\v20\targets\<split>_r<r>[_<variant>_s<seed>].csv
#   python train20.py licit <split> <r> <seed> <workers>
#       licit augmentation of balanced FAAT, round r, seed s: licit fit rows (P2 steps 1-30, P3 steps 1-20; never test rows, never the task-19
#       sample), in a step-stratified random order (RandomState([seed, r, 20])); each address gets one random feasible sequence of 1 to 3
#       operations from the task-19 part-3 generator (tools\task19\p3.draw, imported unchanged: length uniform 1-3, operation type uniform
#       among the types with a candidate of the task-5 grid within K = 10 and B = 0.01 BTC, then a candidate uniform, rejected candidates
#       dropped by the task-5 checker with fee reserve B, up to 20 restarts), D1 donors; RandomState([seed, step, crc32(address), 20, r]).
#       Starting state: src\attack\local_rebuild.extract_state, read from the licit store (tools\task20\store20.py).
#       Rows added (label licit): the changed address and every new address of the final state (state.attackers). Addresses are taken in
#       order until the number of rows equals the number of illicit rows added in round r of the same balanced model (from its greedy run);
#       the rows of the last address are cut to reach the number exactly. Addresses used in an earlier round of the same seed are left out
#       (pass 0); if the unused addresses do not give enough rows, a second pass goes over every licit fit address again with a new order
#       and a new draw (column 'pass' of draws.csv).
#       Output: data\v20\augment\<split>_r<r>_s<seed>\ (draws.csv, rows.npz)
#   python train20.py fit <split> <r> <variant> <seed>
#       V2 round r: clean fit rows (rse.rows.base order) + the final rows (attacked address and every new address, label illicit) of every
#       greedy attack with at least one operation of rounds 1..r of this model (K = 5 and 10, D1) + (bal only) the licit rows of rounds 1..r.
#       Hyperparameters of V2 (src\rse\views.V2_PARAMS) with random_state = seed; scale_pos_weight = licit / illicit rows of the training
#       data; own threshold = validation F1; thresholds at validation FPR 0.5%, 1%, 2% on the clean licit validation rows (task 8).
#       Output: data\v20\models\V2_<variant>_r<r>_s<seed>[_P3].json, _info.json
# Greedy runs (tools\task20\run20.py): P2 round 1 data\v20\attacks\p2_r1 (on CS-XGBoost); P3 round 1 is the task-19 run
# data\v19\attacks\p3_r1 (the same attack on the same model, read only); round 2 <split>_r2_<variant>_s<seed>. Refuses to overwrite.
import json
import os
import sys
import time
import zlib

# XGBoost's row sampling depends on the number of threads: 16, as when the V2 models were trained
os.environ['OMP_NUM_THREADS'] = '16'
sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task20')
from t20 import (ATTACKS20, AUG20, GUARD_GB, LV, MAX_WORKERS, MODELS20, P2, P3, REG, ROOT, TARGETS20, V19, V20, MemWatch, free_ram,  # noqa: E402
                 info, key_of, model_file, refuse_if_exists)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SPLITS = {'P2': P2, 'P3': P3}
_W = {}


def fpr_threshold():
    import importlib.util
    sp = importlib.util.spec_from_file_location('thr8', os.path.join(ROOT, 'tools', 'task08', 'thresholds.py'))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m.fpr_threshold


def masks(c, split):
    s = SPLITS[split]
    return {k: (c['step'] >= a) & (c['step'] <= b) for k, (a, b) in s.items()}


def run_dir(split, r, variant, seed):
    if r == 1:
        return os.path.join(V19, 'attacks', 'p3_r1') if split == 'P3' else os.path.join(ATTACKS20, 'p2_r1')
    return os.path.join(ATTACKS20, f'{split.lower()}_r2_{variant}_s{seed}')


def aug_dir(split, r, seed):
    return os.path.join(AUG20, f'{split.lower()}_r{r}_s{seed}')


def final_rows(d):
    # final rows (attacked address and every new address) of every attack with at least one operation, in attack order
    a = pd.read_csv(os.path.join(d, 'attacks.csv'))
    z = np.load(os.path.join(d, 'rows.npz'))
    ids = a.loc[a.iterations >= 1, 'attack_id'].values
    m = (z['role'] >= 0) & np.isin(z['attack_id'], ids)
    return z['X'][m], a


def round0(split):
    # CS-XGBoost (P2) or CS-XGBoost-P3: the round-0 model of both variants
    return 'csxgb' if split == 'P2' else 'csxgb_p3'


def prev_key(split, r, variant, seed):
    return round0(split) if r == 1 else key_of(variant, r - 1, seed, split)


def thresholds_for(own, pv, yv):
    ft = fpr_threshold()
    lic = pv[yv == 0]
    thr = {'own': float(own)}
    for lv in LV:
        thr[lv] = ft(lic, float(lv[3:]))
    return thr, {k: float((lic >= t).mean()) for k, t in thr.items()}, {k: float((pv[yv == 1] >= t).mean()) for k, t in thr.items()}


def check():
    import xgboost as xgb
    from rse.rows import base
    from rse.views import V2_PARAMS, V2_SPW, load_booster
    out = os.path.join(V20, 'check_round0.csv')
    refuse_if_exists(out)
    os.makedirs(V20, exist_ok=True)
    c = base()
    fit = masks(c, 'P2')['fit']
    y = c['y'][fit].astype(int)
    spw = float((y == 0).sum()) / float((y == 1).sum())
    t0 = time.time()
    m = xgb.XGBClassifier(**{**V2_PARAMS, 'random_state': 1}, scale_pos_weight=spw)
    m.fit(c['X'][fit], y)
    s = m.get_booster().inplace_predict(c['X']).astype(np.float64)
    s0 = load_booster(REG['csxgb'][2], 16).inplace_predict(c['X']).astype(np.float64)
    d = np.abs(s - s0)
    r = {'fit_rows': int(fit.sum()), 'illicit': int(y.sum()), 'scale_pos_weight': spw, 'V2_SPW': V2_SPW, 'rows_compared': len(s),
         'rows_differ': int((d > 0).sum()), 'max_abs_diff': float(d.max()), 'seconds': time.time() - t0}
    pd.DataFrame([r]).to_csv(out, index=False)
    print(r)
    assert r['max_abs_diff'] == 0.0


def targets(split, r, variant, seed):
    from rse.rows import base
    from rse.views import load_booster
    from t19 import thresholds
    os.makedirs(TARGETS20, exist_ok=True)
    out = os.path.join(TARGETS20, f'{split.lower()}_r1.csv' if r == 1 else f'{split.lower()}_r{r}_{variant}_s{seed}.csv')
    refuse_if_exists(out)
    c = base()
    k = prev_key(split, r, variant, seed)
    s = load_booster(REG[k][2], 16).inplace_predict(c['X']).astype(np.float64)
    th = thresholds(k)['own']
    m = masks(c, split)['fit'] & (c['y'] == 1)
    f = m & (s >= th)
    df = pd.DataFrame({'step': c['step'][f].astype(int), 'address': c['address'][f], 'split': 'fit', 'tree_index': c['tree_index'][f],
                       'score': s[f]})
    df.to_csv(out, index=False)
    print(f'{split} round {r}: model {REG[k][0]} ({k}), own threshold {th:.6f}; illicit fit rows {int(m.sum())}, flagged {len(df)} -> {out}')


# ---- licit augmentation

def stratified_order(df, seed, r):
    # a random order in which every prefix is close to proportional by step: rank j of n_t inside step t (random permutation) gets the
    # key (j + u) / n_t, u uniform; rows sorted by key (ties by a random number)
    rng = np.random.RandomState([seed, r, 20])
    keys = np.empty(len(df))
    for t, idx in df.groupby('step').indices.items():
        p = rng.permutation(len(idx))
        keys[idx[p]] = (np.arange(len(idx)) + rng.uniform(size=len(idx))) / len(idx)
    tie = rng.uniform(size=len(df))
    return df.iloc[np.lexsort((tie, keys))].reset_index(drop=True)


def init_licit(gen):
    # small worker: starting states from the licit store, transaction features memory-mapped (tools\task20\store20.py)
    import store20
    _W.update(G=store20.load(), gen=gen)


def licit_one(rec):
    # one address, one draw: dict with the operations and the rows (changed address first, then the new addresses)
    from attack.feasibility import opening_need, paid_fee
    import store20
    from attack.state import clear_frame_cache
    from attack2.rebuild2 import rebuild_rows
    while free_ram() < GUARD_GB:
        time.sleep(3)
    G = _W['G']
    a, t = rec['address'], int(rec['step'])
    t0 = time.time()
    clear_frame_cache()
    G.vecdonor._ids_cache.clear()
    G.vecdonor._vec_cache.clear()
    s0 = store20.state(rec['tree_index'], G)
    assert s0.a == a and s0.t == t
    open_a = opening_need(s0)
    x0 = rebuild_rows(G, [(s0, [a])])[0]
    rng = np.random.RandomState(rec['rng'])
    st, tries, L = _W['gen'](s0, open_a, G.fees, rng)
    r = {k: rec[k] for k in ('order', 'address', 'step', 'tree_index', 'pass')}
    r.update(tries=tries, feasible=st is not None, x0=x0)
    if st is not None:
        addrs = list(st.attackers)
        assert addrs[0] == a, (a, addrs[:3])
        X = rebuild_rows(G, [(st, addrs)])
        ops = [dict(o) for o in st.ops]
        r.update(L=L, n_ops=len(ops), ops=json.dumps(ops, default=float), op_types=' '.join(o['op'] for o in ops), n_new_tx=st.n_new_tx,
                 extra_fee_sat=paid_fee(s0, st), net_fee_change_sat=st.extra_fee, row_addresses=json.dumps(addrs), n_rows=len(addrs), X=X)
    r['seconds'] = time.time() - t0
    return r


def task19_generator():
    sys.path.insert(0, os.path.join(ROOT, 'tools', 'task19'))
    import p3 as P3MOD
    return P3MOD.draw


def licit(split, r, seed, workers):
    from multiprocessing import Pool
    from rse.rows import base
    assert workers <= MAX_WORKERS
    out = aug_dir(split, r, seed)
    refuse_if_exists(out)
    mem = MemWatch()
    # number of licit rows = illicit rows added in round r of the balanced model (its greedy run)
    Xa, _ = final_rows(run_dir(split, r, 'bal', seed))
    target = len(Xa)
    c = base()
    m = masks(c, split)['fit'] & (c['y'] == 0)
    pool = pd.DataFrame({'step': c['step'][m].astype(int), 'address': c['address'][m], 'tree_index': c['tree_index'][m]})
    # never test rows; never the task-19 sample addresses
    s19 = pd.read_csv(os.path.join(V19, 'p3_sample.csv'))
    assert pool.step.max() <= SPLITS[split]['fit'][1] < 35
    n_s19 = int(pool.address.isin(set(s19.address)).sum())
    pool = pool[~pool.address.isin(set(s19.address))]
    print(f'licit fit rows whose address is in the task-19 sample (left out): {n_s19}', flush=True)
    used = set()
    for rr in range(1, r):
        d = pd.read_csv(os.path.join(aug_dir(split, rr, seed), 'draws.csv'))
        used |= set(d.tree_index)
    full = pool.reset_index(drop=True)
    pool = pool[~pool.tree_index.isin(used)].reset_index(drop=True)
    # pass 0: the addresses not used in an earlier round; if they do not give enough rows, pass k >= 1 goes over every licit fit address
    # again (a new step-stratified order, RandomState([seed, 10 r + k, 20]), and a new draw, RandomState([seed, step, crc32, 20, r, k]))
    parts = []
    for k in range(3):
        o = stratified_order(pool, seed, r) if k == 0 else stratified_order(full, seed, 10 * r + k)
        o['pass'] = k
        o['rng'] = [[seed, int(t), zlib.crc32(a.encode('utf-8')), 20, r] + ([k] if k else []) for a, t in zip(o.address, o.step)]
        parts.append(o)
    order = pd.concat(parts, ignore_index=True)
    order['order'] = np.arange(len(order))
    print(f'{split} licit augmentation round {r}, seed {seed}: target {target} rows; pool {len(pool)} licit fit addresses '
          f'(used in earlier rounds {len(used)}); {workers} workers; {mem.txt()}', flush=True)
    res, total, pos, t0 = [], 0, 0, time.time()
    gen = task19_generator()
    with Pool(workers, initializer=init_licit, initargs=(gen,)) as p:
        while total < target:
            assert pos < len(order), 'licit pool exhausted'
            n = int(np.ceil((target - total) / 3.0 * 1.1)) + 50
            batch = order.iloc[pos:pos + n].to_dict('records')
            pos += len(batch)
            for r_ in p.imap(licit_one, batch, chunksize=4):
                res.append(r_)
            res.sort(key=lambda z: z['order'])
            total = sum(z.get('n_rows', 0) for z in res)
            e = time.time() - t0
            print(f'  {len(res)} addresses drawn, {total} rows ({total / target:.1%} of the target), {e:.0f} s; {mem.txt()}', flush=True)
    # take addresses in order until the target is reached; cut the rows of the last one
    keep, rows, n = [], [], 0
    for z in res:
        if n >= target:
            break
        keep.append(z)
        if z['feasible']:
            k = min(z['n_rows'], target - n)
            z['rows_used'] = k
            rows.append(z['X'][:k])
            n += k
        else:
            z['rows_used'] = 0
    assert n == target
    os.makedirs(out)
    X = np.vstack(rows)
    draw_id = np.concatenate([[i] * z['rows_used'] for i, z in enumerate(keep) if z['rows_used']])
    role = np.concatenate([np.arange(z['rows_used']) for z in keep if z['rows_used']])
    X0 = np.vstack([z.pop('x0') for z in keep])
    for z in keep:
        z.pop('X', None)
    d = pd.DataFrame(keep)
    d.insert(0, 'draw_id', np.arange(len(d)))
    d['seed'] = seed
    d['round'] = r
    d.drop(columns=['rng'], errors='ignore').to_csv(os.path.join(out, 'draws.csv'), index=False)
    np.savez_compressed(os.path.join(out, 'rows.npz'), draw_id=draw_id, role=role, X=X, X0=X0)
    pos_ = pd.Series(np.arange(len(c['tree_index'])), index=c['tree_index']).loc[d.tree_index].values
    dx = np.abs(X0 - c['X'][pos_]).max()
    cut = int(sum(1 for z in keep if z['feasible'] and z['rows_used'] < z['n_rows']))
    print(f'done in {time.time() - t0:.0f} s; addresses used {len(d)} (drawn {len(res)}); no feasible sequence {int((~d.feasible).sum())}; '
          f'mean tries {d.tries.mean():.2f}; rows {n} = target {target}; changed-address rows {int((role == 0).sum())}, new-address rows '
          f'{int((role > 0).sum())}; addresses with rows cut {cut}; addresses of a second pass {int((d["pass"] > 0).sum())}; largest |rebuilt unchanged row - saved row| {dx:.2e}; '
          f'{d.seconds.mean():.3f} s per address; {workers} workers; {mem.txt()}', flush=True)


def pilot(split, n, workers):
    # time per address of the licit draw on the first n addresses of the round-1, seed-1 order; nothing is saved
    from multiprocessing import Pool
    from rse.rows import base
    mem = MemWatch()
    c = base()
    m = masks(c, split)['fit'] & (c['y'] == 0)
    pool = pd.DataFrame({'step': c['step'][m].astype(int), 'address': c['address'][m], 'tree_index': c['tree_index'][m]})
    order = stratified_order(pool, 1, 1).iloc[:n].copy()
    order['order'] = np.arange(len(order))
    order['pass'] = 0
    order['rng'] = [[1, int(t), zlib.crc32(a.encode('utf-8')), 20, 1] for a, t in zip(order.address, order.step)]
    t0 = time.time()
    with Pool(workers, initializer=init_licit, initargs=(task19_generator(),)) as p:
        t1 = time.time()
        res = list(p.imap(licit_one, order.to_dict('records'), chunksize=4))
    e = time.time() - t1
    rows = sum(z.get('n_rows', 0) for z in res)
    print(f'pilot {split}: {n} addresses in {e:.1f} s after {t1 - t0:.0f} s start-up ({workers} workers); {rows} rows ({rows / n:.2f} per '
          f'address); {np.mean([z["seconds"] for z in res]):.3f} s per address per process; infeasible {sum(not z["feasible"] for z in res)}; '
          f'{mem.txt()}', flush=True)


# ---- refit

def fit(split, r, variant, seed):
    import xgboost as xgb
    from rse.rows import base
    from rse.views import V2_PARAMS, best_threshold
    f = model_file(variant, r, seed, split)
    fi = os.path.splitext(f)[0] + '_info.json'
    refuse_if_exists(f, fi)
    os.makedirs(MODELS20, exist_ok=True)
    t0 = time.time()
    c = base()
    mk = masks(c, split)
    parts_X, parts_y, rec = [c['X'][mk['fit']]], [c['y'][mk['fit']].astype(int)], []
    for k in range(1, r + 1):
        d = run_dir(split, k, variant, seed)
        x, a = final_rows(d)
        parts_X.append(x)
        parts_y.append(np.ones(len(x), dtype=int))
        rr = {'round': k, 'run': os.path.relpath(d, ROOT), 'attacks': len(a), 'rows_attacked': int(a.tree_index.nunique()),
              'evaded_own_threshold': int((a.score_min < a.threshold).sum()), 'with_operations': int((a.iterations >= 1).sum()),
              'illicit_rows_added': len(x), 'new_address_rows_illicit': int(len(x) - (a.iterations >= 1).sum())}
        if variant == 'bal':
            g = aug_dir(split, k, seed)
            z = np.load(os.path.join(g, 'rows.npz'))
            dd = pd.read_csv(os.path.join(g, 'draws.csv'))
            parts_X.append(z['X'])
            parts_y.append(np.zeros(len(z['X']), dtype=int))
            rr.update({'licit_dir': os.path.relpath(g, ROOT), 'licit_rows_added': int(len(z['X'])), 'licit_addresses': int((dd.rows_used > 0).sum()),
                       'licit_changed_address_rows': int((z['role'] == 0).sum()), 'licit_new_address_rows': int((z['role'] > 0).sum())})
            assert rr['licit_rows_added'] == rr['illicit_rows_added']
        rec.append(rr)
    X, y = np.vstack(parts_X), np.concatenate(parts_y)
    spw = float((y == 0).sum()) / float((y == 1).sum())
    m = xgb.XGBClassifier(**{**V2_PARAMS, 'random_state': seed}, scale_pos_weight=spw)
    m.fit(X, y)
    m.save_model(f)
    yv = c['y'][mk['val']].astype(int)
    pv = m.get_booster().inplace_predict(c['X'][mk['val']]).astype(np.float64)
    own, f1 = best_threshold(yv, pv)
    thr, vfpr, vrec = thresholds_for(own, pv, yv)
    inf = {'model': key_of(variant, r, seed, split), 'variant': variant, 'split': split, 'round': r, 'seed': seed,
           'fit_rows_clean': int(mk['fit'].sum()), 'training_rows': len(y), 'training_illicit': int(y.sum()), 'scale_pos_weight': spw,
           'threshold': own, 'clean_val_F1': f1, 'thresholds': thr, 'val_FPR': vfpr, 'val_recall': vrec, 'rounds': rec,
           'seconds': time.time() - t0, 'params': {**V2_PARAMS, 'random_state': seed}}
    with open(fi, 'w', encoding='utf-8') as h:
        json.dump(inf, h, indent=1, default=str)
    print(json.dumps(inf, default=str))


if __name__ == '__main__':
    a = sys.argv
    cmd = a[1]
    if cmd == 'check':
        check()
    elif cmd == 'targets':
        targets(a[2], int(a[3]), a[4], int(a[5]))
    elif cmd == 'licit':
        licit(a[2], int(a[3]), int(a[4]), int(a[5]))
    elif cmd == 'fit':
        fit(a[2], int(a[3]), a[4], int(a[5]))
    elif cmd == 'pilot':
        pilot(a[2], int(a[3]), int(a[4]))

# -*- coding: utf-8 -*-
# Task 13, part 2b: the decision-only attacker S4 (src\review\s4: stream and JointScorer imported unchanged) with Q = 5,000.
# Copy of tools\task10\run_s4.py and of src\review\s4.attack_row; changes (reports\task_13_changes.md):
#   - Q = 5,000 by default, models V2_r2 alone and CS-XGB, output folder data\v14, CPU only, memory guard of task 13;
#   - attack_row clears two pure caches now and then (edge rows of src\attack\state, donor ids), because the stream is five times
#     longer; caches do not change results;
#   - every finished row is saved at once in data\v14\work\<run>\, so that a stopped run can be started again;
#   - rows are given to the workers one by one, in any order (the result of a row does not depend on the order).
# Usage: python run_s4.py <run prefix> <targets.csv> <workers> [--qmax 5000]
# Output: data\v14\attacks\<prefix>_<model>_K10\ (task-10 S4 format), data\v14\work\<prefix>_scores.npz. Refuses to overwrite.
import json
import os
import pickle
import sys
import time
import zlib
from multiprocessing import Pool

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task13')
from t13 import ATTACKS, B_SAT, K, MIN_GB, MODELS, MemWatch, V14, all_thresholds, free_ram, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SPEC = {sh: (lab, spec) for lab, (sh, spec) in MODELS.items()}
CLEAR_EVERY = 20
_W = {}


def init_worker(thr, qmax):
    from review.models import global_data
    from review.s4 import JointScorer
    G, v3 = global_data('D1')
    _W.update(J=JointScorer(G, v3, {m: SPEC[m][1] for m in SPEC}), thr=thr, qmax=qmax)


def attack_row(J, a, t, thr, clean, q_max, batch=16):
    # src\review\s4.attack_row with the cache clearing (marked NEW)
    from attack.feasibility import opening_need
    from attack.local_rebuild import extract_state
    from attack.state import clear_frame_cache
    from review.s4 import stream
    clear_frame_cache()
    J.G.vecdonor._ids_cache.clear()     # NEW
    s0 = extract_state(J.G, a, t)
    open_a = opening_need(s0)
    rng = np.random.RandomState([1, int(t), zlib.crc32(a.encode('utf-8')), 4])
    todo = {(m, lv) for m in thr for lv, x in thr[m].items() if clean[m] >= x}
    asked = set(todo)
    found = {}
    S = {m: [] for m in thr}
    n, nb = 0, 0
    it = stream(s0, open_a, K, B_SAT, J.G.fees, rng)
    end = False
    while todo and n < q_max and not end:
        states = []
        while len(states) < min(batch, q_max - n):
            st = next(it, None)
            if st is None:
                end = True
                break
            states.append(st)
        if not states:
            break
        act = [m for m in thr if any(k[0] == m for k in todo)]
        sc = J.score(s0, states, act)
        for m in thr:
            S[m].append(sc[m] if m in sc else np.full(len(states), np.nan))
        for m, lv in sorted(todo):
            hit = np.where(sc[m] < thr[m][lv])[0]
            if len(hit):
                found[(m, lv)] = (n + int(hit[0]) + 1, states[int(hit[0])], float(sc[m][hit[0]]))
                todo.discard((m, lv))
        n += len(states)
        nb += 1
        if nb % CLEAR_EVERY == 0:       # NEW
            clear_frame_cache()
            J.G.vecdonor._ids_cache.clear()
    mat = np.vstack([np.concatenate(S[m]) if S[m] else np.zeros(0) for m in thr]).T
    return s0, open_a, asked, found, mat, n, end


def run_task(rec):
    from attack.feasibility import paid_fee
    from attack2.rebuild2 import rebuild_rows
    from attack2.search2 import touched_edges
    t0 = time.time()
    J, G = _W['J'], _W['J'].G
    a, t = rec['address'], int(rec['step'])
    s0, open_a, asked, found, mat, n, end = attack_row(J, a, t, _W['thr'], rec['clean'], _W['qmax'])
    x0 = rebuild_rows(G, [(s0, [a])])
    out = []
    for m, lv in sorted(asked):
        q, st, sc = found.get((m, lv), (n, s0, None))
        X = rebuild_rows(G, [(st, st.attackers)])
        edges, donors = touched_edges(s0, st, G)
        out.append({'short': m, 'level': lv, 'address': a, 'step': t, 'tree_index': rec['tree_index'],
                    'threshold': _W['thr'][m][lv], 'score_initial': rec['clean'][m], 'success': (m, lv) in found,
                    'queries': q, 'stream_ended': bool(end and (m, lv) not in found),
                    'score_min': sc if sc is not None else rec['clean'][m],
                    'iterations': len(st.ops), 'n_new_tx': st.n_new_tx, 'extra_fee_sat': paid_fee(s0, st),
                    'net_fee_change_sat': st.extra_fee, 'new_addresses': list(st.new_addresses), 'reserve_sat': B_SAT,
                    'ops': [dict(o) for o in st.ops], 'opening_a_sat': open_a, 'edges': edges, 'donors': donors,
                    'x0': x0[0], 'X': X})
    r = {'tree_index': rec['tree_index'], 'mat': mat.astype(np.float32), 'n': n, 'seconds': time.time() - t0, 'att': out,
         'qmax': _W['qmax']}
    f = os.path.join(rec['work'], f'{rec["tree_index"]}.pkl')
    with open(f + '.tmp', 'wb') as h:
        pickle.dump(r, h)
    os.replace(f + '.tmp', f)
    return rec['tree_index'], n, r['seconds']


def main():
    pre, targets, workers = sys.argv[1], sys.argv[2], int(sys.argv[3])
    qmax = int(sys.argv[sys.argv.index('--qmax') + 1]) if '--qmax' in sys.argv else 5000
    from final.evalcommon import Data
    dirs = {m: os.path.join(ATTACKS, f'{pre}_{m}_K{K}') for m in SPEC}
    npz = os.path.join(V14, 'work', f'{pre}_scores.npz')
    refuse_if_exists(npz, *dirs.values())
    if free_ram() < MIN_GB:
        sys.exit(f'not started: only {free_ram():.1f} GB of RAM free')
    mem = MemWatch()
    work = os.path.join(V14, 'work', pre)
    os.makedirs(work, exist_ok=True)
    th = all_thresholds()
    thr = {m: dict(zip(g.level, g.threshold.astype(float))) for m in SPEC for g in [th[th.spec == SPEC[m][1]]]}
    assert all(len(v) == 4 for v in thr.values())
    d = Data()
    sc = {m: pd.Series(d.scores[SPEC[m][0]], index=d.tree_index) for m in SPEC}
    recs = []
    for r in pd.read_csv(targets).itertuples():
        cl = {m: float(sc[m][r.tree_index]) for m in SPEC}
        if any(cl[m] >= min(thr[m].values()) for m in SPEC):
            recs.append({'address': r.address, 'step': int(r.step), 'tree_index': int(r.tree_index), 'clean': cl, 'work': work})
    todo = [r for r in recs if not os.path.exists(os.path.join(work, f'{r["tree_index"]}.pkl'))]
    print(f'{pre}: {list(SPEC)}, {len(recs)} rows flagged by at least one model ({len(recs) - len(todo)} already done); Q max {qmax}; '
          f'{workers} workers; thresholds {thr}', flush=True)
    t0, ch, sec = time.time(), 0, 0.0
    if todo:
        with Pool(workers, initializer=init_worker, initargs=(thr, qmax)) as pool:
            for k, (_, n, s) in enumerate(pool.imap_unordered(run_task, todo)):
                ch, sec = ch + n, sec + s
                if (k + 1) % 10 == 0 or k + 1 == len(todo):
                    print(f'{k + 1}/{len(todo)} rows, {ch:,} changes, {time.time() - t0:.0f} s; {mem.txt()}', flush=True)
    res = []
    for r in recs:
        with open(os.path.join(work, f'{r["tree_index"]}.pkl'), 'rb') as h:
            res.append(pickle.load(h))
        assert res[-1]['qmax'] == qmax
    for m in SPEC:
        att, edges, donors, rid, role, X = [], [], [], [], [], []
        for r in res:
            for x in r['att']:
                if x['short'] != m:
                    continue
                aid = len(att) + 1
                edges += [(aid,) + tuple(e) for e in x['edges']]
                donors += [(aid,) + tuple(e) for e in x['donors']]
                rid += [aid] * (len(x['X']) + 1)
                role += [-1] + list(range(len(x['X'])))
                X += [x['x0'][None, :], x['X']]
                att.append({'attack_id': aid, 'model': SPEC[m][0], 'spec': SPEC[m][1], 'strategy': 'S4', 'K': K,
                            'B_sat': B_SAT, **{k: v for k, v in x.items() if k not in
                                               ('short', 'edges', 'donors', 'x0', 'X', 'ops', 'new_addresses')},
                            'new_addresses': json.dumps(x['new_addresses']), 'ops': json.dumps(x['ops'])})
        os.makedirs(dirs[m])
        a = pd.DataFrame(att)
        a.to_csv(os.path.join(dirs[m], 'attacks.csv'), index=False)
        pd.DataFrame(edges, columns=['attack_id', 'txId', 'address', 'direction', 'value_sat', 'block_number', 'time_step',
                                     'tx_out_other_sat', 'status']).to_csv(os.path.join(dirs[m], 'edges.csv'), index=False)
        pd.DataFrame(donors, columns=['attack_id', 'txId', 'status', 'donor_txId', 'donor_exact_shape', 'donor_txIds']).to_csv(
            os.path.join(dirs[m], 'donors.csv'), index=False)
        np.savez_compressed(os.path.join(dirs[m], 'rows.npz'), attack_id=np.array(rid), role=np.array(role), X=np.vstack(X))
        print(m, a.groupby('level').agg(n=('success', 'size'), success=('success', 'mean'), q=('queries', 'median'),
                                        ended=('stream_ended', 'sum')).round(3).to_dict('index'), flush=True)
    off = np.cumsum([0] + [len(r['mat']) for r in res])
    np.savez_compressed(npz, models=np.array(list(SPEC)), tree_index=np.array([r['tree_index'] for r in res]), offset=off,
                        scores=np.vstack([r['mat'].reshape(-1, len(SPEC)) for r in res]),
                        seconds=np.array([r['seconds'] for r in res]), n=np.array([r['n'] for r in res]))
    print(f'done in {time.time() - t0:.0f} s; mean {np.mean([r["seconds"] for r in res]):.1f} s per row (per process), max '
          f'{max(r["seconds"] for r in res):.0f}; {workers} workers; {mem.txt()}', flush=True)


if __name__ == '__main__':
    main()

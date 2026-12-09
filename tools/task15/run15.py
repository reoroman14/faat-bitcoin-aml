# -*- coding: utf-8 -*-
# Task 15: run one attack against one model on a list of rows. Modelled on tools\task14\run14.py and tools\task13\run_s4.py; the searches
# are imported unchanged. CPU only; no new row while free RAM is below 9.5 GB; finished chunks are saved at once in data\v16\work\<run>\,
# so a stopped run can be started again. Floor (all but S1, S4 and greedy) = the lowest of the model's own and three validation-FPR
# thresholds (task 8).
#   attack  greedy  src\rse\search_rse.attack_row (task-5/7 greedy, stops at the own threshold), extended generator ops14.candidates_ext
#           S1 S2 S3  src\robust\search.attack_row (task 8);   wide  S2 with width 32, patience 8, at most 40 depths (task 13)
#           S4      tools\task13\run_s4.attack_row, Q = 5,000 decisions, the three validation-FPR thresholds
#           p1 p2 p3  tools\task14\search14.attack_row, parts 1-3;   p2w8  part 2 with width 8 and patience 4 (training rounds)
# Usage: python run15.py <run> <model> <attack> <targets.csv> <workers> [--K 5,10] [--chunk n] [--rows n] [--gen 1|2] [--max-addr n]
#   --gen 2: generator ops15.candidates_ext2; --max-addr n: a change that leaves more than n new addresses is not a candidate
#   --rows n: the first n rows of RandomState(1).permutation
# Output: data\v16\attacks\<run>\ (attacks.csv, edges.csv, donors.csv, rows.npz, history.jsonl). Refuses to overwrite.
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task15')
from t15 import ATTACKS16, BUDGETS, LV, MIN_GB, MODELS, MemWatch, WORK16, booster, free_ram, refuse_if_exists, thresholds  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

_W = {}
GUARD = MIN_GB + 1.5


def opt(name, default, cast=int):
    a = sys.argv
    return cast(a[a.index(name) + 1]) if name in a else default


class JScorer:
    # the scorer interface of run_s4.attack_row for one tree model (max score of every state)
    def __init__(self, G, model):
        self.G, self.model = G, model

    def score(self, s0, states, active):
        from attack2.rebuild2 import rebuild_rows
        s = self.model.score(rebuild_rows(self.G, [(st, st.attackers) for st in states]))
        n = [len(st.attackers) for st in states]
        return {active[0]: np.maximum.reduceat(s, np.cumsum([0] + n[:-1]))}


def init_worker(short, attack, th, gen, cap, work):
    import ops14
    import attack.local_rebuild as LR
    import robust.search as RS
    import search14
    import rse.search_rse as SR
    import store
    from rse.rse_model import TreeScorer
    from rse.views import BoosterModel
    G = store.load()

    def s0_of(G_, a, t):
        return G.s0[(a, int(t))]

    # starting states from the store instead of the full edge table (in memory only, the files are not touched)
    for m in (RS, SR, LR):
        m.extract_state = s0_of
    cand = ops14.candidates_ext
    if gen == 2:
        from ops15 import candidates_ext2
        cand = candidates_ext2
    if cap is not None:
        full = cand

        def cand(s, fees):
            return [c for c in full(s, fees) if len(c[2].new_addresses) <= cap]
    search14.candidates_ext = cand      # generator of p2 and p3
    SR.candidates = ops14.candidates_ext  # generator of greedy
    b = booster(short)
    model = BoosterModel(f'V2[{os.path.basename(MODELS[short][1])}]', b, th['own'])
    sur = None
    if attack == 'p3':
        import sur15
        sur = sur15.load(short)
    _W.update(G=G, b=b, model=model, scorer=search14.ChunkScorer(TreeScorer(model)), th=th, floor=min(th.values()), attack=attack, sur=sur,
              work=work)


def contrib_of(a, t):
    import xgboost as xgb
    from attack2.rebuild2 import rebuild_rows
    x = rebuild_rows(_W['G'], [(_W['G'].s0[(a, t)], [a])])
    return _W['b'].predict(xgb.DMatrix(x, nthread=1), pred_contribs=True).astype(np.float64)[0, :237]


def s4(rec, B):
    import run_s4
    from attack.feasibility import paid_fee
    from attack.state import clear_frame_cache
    from attack2.rebuild2 import rebuild_rows
    from attack2.search2 import touched_edges
    t0 = time.time()
    G, a, t = _W['G'], rec['address'], rec['step']
    s0 = G.s0[(a, t)]
    x0 = rebuild_rows(G, [(s0, [a])])
    clean = float(_W['model'].score(x0)[0])
    thr = {'m': {lv: _W['th'][lv] for lv in LV}}
    s0, open_a, asked, found, _, n, end = run_s4.attack_row(JScorer(G, _W['model']), a, t, thr, {'m': clean}, 5000)
    out = []
    for _, lv in sorted(asked):
        q, st, sc = found.get(('m', lv), (n, s0, None))
        X = rebuild_rows(G, [(st, st.attackers)])
        e, dn = touched_edges(s0, st, G)
        out.append({'address': a, 'step': t, 'model': _W['model'].name, 'strategy': 'S4', 'level': lv, 'K': rec['K'], 'B_sat': B,
                    'threshold': thr['m'][lv], 'score_initial': clean, 'success': ('m', lv) in found,
                    'score_min': sc if sc is not None else clean, 'stop': 'success' if ('m', lv) in found else
                    'stream ended' if end else 'decisions used', 'iterations': len(st.ops), 'n_new_tx': st.n_new_tx,
                    'extra_fee_sat': paid_fee(s0, st), 'net_fee_change_sat': st.extra_fee, 'new_addresses': list(st.new_addresses),
                    'reserve_sat': B, 'ops': [dict(o) for o in st.ops], 'history': [], 'queries': q, 'seconds': time.time() - t0,
                    'opening_a_sat': open_a, 'search_params': {'qmax': 5000}, 'edges': e, 'donors': dn, 'row_initial': x0[0],
                    'rows_final': X})
    clear_frame_cache()
    return out


def one(rec):
    import search14
    G, k, B = _W['G'], _W['attack'], BUDGETS[rec['K']]
    import store
    a, t = rec['address'], rec['step']
    G.s0 = {(a, t): store.state(rec['tree_index'], G)}
    assert G.s0[(a, t)].a == a and G.s0[(a, t)].t == t
    if k == 'S4':
        rs = s4(rec, B)
    elif k == 'greedy':
        import rse.search_rse as SR
        r = SR.attack_row(G, _W['scorer'], a, t, rec['K'], B, reserve=None)
        r['score_min'] = r['score_final_max']
        rs = [r]
    elif k in ('S1', 'S2', 'S3', 'wide'):
        import robust.search as RS
        kw = dict(width=32, patience=8, max_depth=40) if k == 'wide' else {}
        rs = [RS.attack_row(G, _W['scorer'], a, t, rec['K'], B, 'S2' if k == 'wide' else k, floor=_W['floor'], **kw)]
    else:
        over = dict(width=8, patience=4) if k == 'p2w8' else {}
        rs = [search14.attack_row(G, _W['scorer'], a, t, rec['K'], B, int(k[1]), _W['floor'],
                                  contrib=contrib_of(a, t) if k[1] == '2' else None, sur=_W['sur'], **over)]
    for r in rs:
        r['tree_index'] = rec['tree_index']
    G.vecdonor._ids_cache.clear()
    return rs


def run_task(task):
    i, recs = task
    while free_ram() < GUARD:       # no new row while RAM is short
        time.sleep(3)
    out = [r for rec in recs for r in one(rec)]
    f = os.path.join(_W['work'], f'{i}.pkl')
    with open(f + '.tmp', 'wb') as h:
        pickle.dump(out, h)
    os.replace(f + '.tmp', f)
    return [(r['tree_index'], r['score_min'], r['stop'], r['queries'], len(r['ops']), r['seconds'], r['score_min'] < r['threshold'])
            for r in out]


def main():
    run, short, attack, targets, workers = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
    Ks, chunk = [int(x) for x in opt('--K', '10', str).split(',')], opt('--chunk', 1)
    gen, cap = opt('--gen', 1), opt('--max-addr', None)
    out = os.path.join(ATTACKS16, run)
    refuse_if_exists(out)
    if free_ram() < MIN_GB:
        sys.exit(f'not started: only {free_ram():.1f} GB of RAM free')
    mem = MemWatch()
    th = thresholds(short)
    s = pd.read_csv(targets)[['step', 'address', 'tree_index']]
    if '--rows' in sys.argv:
        s = s.iloc[np.random.RandomState(1).permutation(len(s))[:opt('--rows', len(s))]]
    s = s.sort_values(['step', 'address'], kind='mergesort')
    recs = [{'address': r.address, 'step': int(r.step), 'tree_index': int(r.tree_index), 'K': k} for k in Ks for r in s.itertuples()]
    work = os.path.join(WORK16, run)
    os.makedirs(work, exist_ok=True)
    tasks = [(i, recs[j:j + chunk]) for i, j in enumerate(range(0, len(recs), chunk))]
    todo = [x for x in tasks if not os.path.exists(os.path.join(work, f'{x[0]}.pkl'))]
    # a fixed random order, so that the progress lines estimate the run time (the result of a row does not depend on the order)
    todo = [todo[i] for i in np.random.RandomState(1).permutation(len(todo))]
    print(f'{run}: {attack} on {MODELS[short][0]}; {len(recs)} attacks ({len(tasks) - len(todo)} of {len(tasks)} chunks already done); '
          f'K {Ks}; generator {gen}; new addresses at most {cap}; thresholds {th}; {workers} workers; {mem.txt()}', flush=True)
    t0, done, low = time.time(), 0, 0.0
    every = max(1, len(todo) // 60)
    if todo:
        with Pool(workers, initializer=init_worker, initargs=(short, attack, th, gen, cap, work), maxtasksperchild=max(8, 200 // chunk)) as p:
            for k, x in enumerate(p.imap_unordered(run_task, todo)):
                done += len(x)
                if len(recs) <= 120:
                    ti, sc, stop, q, n, sec, _ = x[-1]
                    print(f'{k + 1}/{len(todo)} row {ti}: lowest score {sc:.4f}, {stop}, {q:,} queries, {n} operations, {sec:.0f} s; '
                          f'{time.time() - t0:.0f} s; {mem.txt()}', flush=True)
                elif (k + 1) % every == 0:
                    e = time.time() - t0
                    print(f'{k + 1}/{len(todo)} chunks, {e:.0f} s, estimate for all {e / (k + 1) * len(todo):.0f} s; {mem.txt()}', flush=True)
    os.makedirs(out)
    att, edges, donors, rid, role, X, aid = [], [], [], [], [], [], 0
    hist = open(os.path.join(out, 'history.jsonl'), 'w', encoding='utf-8')
    for i, _ in tasks:
        with open(os.path.join(work, f'{i}.pkl'), 'rb') as h:
            rs = pickle.load(h)
        for r in rs:
            aid += 1
            edges += [(aid,) + tuple(e) for e in r.pop('edges')]
            donors += [(aid,) + tuple(e) for e in r.pop('donors')]
            x0, xf = r.pop('row_initial'), r.pop('rows_final')
            rid += [aid] * (len(xf) + 1)
            role += [-1] + list(range(len(xf)))
            X += [x0[None, :], xf]
            hist.write(json.dumps({'attack_id': aid, 'history': r.pop('history')}, default=float) + '\n')
            for k in ('comp_final', 'comp_initial', 'scores_final'):
                r.pop(k, None)
            for k in ('ops', 'new_addresses', 'search_params'):
                if k in r:
                    r[k] = json.dumps(r[k])
            att.append({'attack_id': aid, 'label': MODELS[short][0], 'attack': attack, **r})
    hist.close()
    a = pd.DataFrame(att)
    a.to_csv(os.path.join(out, 'attacks.csv'), index=False)
    pd.DataFrame(edges, columns=['attack_id', 'txId', 'address', 'direction', 'value_sat', 'block_number', 'time_step', 'tx_out_other_sat',
                                 'status']).to_csv(os.path.join(out, 'edges.csv'), index=False)
    pd.DataFrame(donors, columns=['attack_id', 'txId', 'status', 'donor_txId', 'donor_exact_shape', 'donor_txIds']).to_csv(
        os.path.join(out, 'donors.csv'), index=False)
    np.savez_compressed(os.path.join(out, 'rows.npz'), attack_id=np.array(rid), role=np.array(role), X=np.vstack(X))
    print(f'done in {time.time() - t0:.0f} s; {len(a)} attacks; {a.seconds.mean():.1f} s per attack (per process), max {a.seconds.max():.0f}; '
          f'below the floor {int((a.score_min < min(th.values())).sum())}, below the own threshold {int((a.score_min < th["own"]).sum())}; '
          f'stop {a.stop.value_counts().head(6).to_dict()}; {workers} workers; {mem.txt()}', flush=True)


if __name__ == '__main__':
    main()

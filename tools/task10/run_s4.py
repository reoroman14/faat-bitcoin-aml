# -*- coding: utf-8 -*-
# Task 10, step 5: run the decision-only attacker S4 (src\review\s4) against several models at once.
# Usage: python run_s4.py <run prefix> <short model names, comma> <targets.csv> <workers> [--qmax 1000] [--check]
#   targets.csv: step, address, tree_index (e.g. the task-8 500-row sample); a row is attacked for a (model, level) pair if
#   the model flags its clean row at that level's threshold (own, 0.5%, 1%, 2% validation FPR).
#   --check: also score the first 8 states of every row with each model's own scorer and print the largest difference
# Output: data\review\attacks\<prefix>_<model>_K10\ in the task-5 format, one attack per (row, level): attacks.csv
#   (columns level, threshold, success, queries = decisions asked), edges.csv, donors.csv, rows.npz (role -1 = initial row of
#   the attacked address, 0.. = rows of the returned change; a failed attack returns no change); and
#   data\review\eval\<prefix>_<models>_scores.npz (per row the max score of every asked change, used only for checks and
#   tables). Refuses to overwrite.
import json
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from review.common import ATTACKS, BUDGETS, EVAL, all_thresholds, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

K = 10
SPEC = {'sgnn': ('SGNN', 'sgnn'), 'rse_main': ('RSE main', 'rse:RSE_r2'), 'rse_clean': ('RSE clean', 'rse:RSE_clean'),
        'v2r2': ('V2_r2 alone', 'v2:V2_r2.json'), 'csxgb': ('CS-XGB', 'v2:V2_r0.json'), 'xgb': ('XGBoost', 'tree:XGB'),
        'rf': ('RF', 'tree:RF'), 'sage': ('GraphSAGE', 'sage:1')}
_W = {}


def init_worker(shorts, thr, qmax, check):
    from review.models import global_data
    from review.s4 import JointScorer
    G, v3 = global_data('D1')
    _W.update(J=JointScorer(G, v3, {m: SPEC[m][1] for m in shorts}), thr=thr, qmax=qmax, check=check)


def run_task(rec):
    from attack.feasibility import paid_fee
    from attack2.rebuild2 import rebuild_rows
    from attack2.search2 import touched_edges
    from review import s4
    t0 = time.time()
    J, G = _W['J'], _W['J'].G
    a, t, B = rec['address'], int(rec['step']), BUDGETS[K]
    s0, open_a, asked, found, mat, n, end = s4.attack_row(J, a, t, K, B, _W['thr'], rec['clean'], q_max=_W['qmax'])
    diff = 0.0
    if _W['check']:
        rng = np.random.RandomState([1, t, s4.zlib.crc32(a.encode('utf-8')), 4])
        st = []
        for x in s4.stream(s0, open_a, K, B, G.fees, rng):
            st.append(x)
            if len(st) == 8:
                break
        if st:
            js = J.score(s0, st, list(J.sc))
            for m, sc in J.sc.items():
                o = np.array([det['score'].max() for _, det in sc.score(G, s0, st)])
                diff = max(diff, float(np.abs(o - js[m]).max()))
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
                    'net_fee_change_sat': st.extra_fee, 'new_addresses': list(st.new_addresses), 'reserve_sat': B,
                    'ops': [dict(o) for o in st.ops], 'opening_a_sat': open_a, 'edges': edges, 'donors': donors,
                    'x0': x0[0], 'X': X})
    return {'tree_index': rec['tree_index'], 'mat': mat.astype(np.float32), 'n': n, 'seconds': time.time() - t0,
            'diff': diff, 'att': out}


def main():
    pre, shorts, targets, workers = sys.argv[1], sys.argv[2].split(','), sys.argv[3], int(sys.argv[4])
    qmax = int(sys.argv[sys.argv.index('--qmax') + 1]) if '--qmax' in sys.argv else 1000
    from final.evalcommon import Data
    dirs = {m: os.path.join(ATTACKS, f'{pre}_{m}_K{K}') for m in shorts}
    npz = os.path.join(EVAL, f'{pre}_{"-".join(shorts)}_scores.npz')
    refuse_if_exists(npz, *dirs.values())
    th = all_thresholds()
    thr = {m: dict(zip(g.level, g.threshold.astype(float))) for m in shorts for g in [th[th.spec == SPEC[m][1]]]}
    d = Data()
    sc = {m: pd.Series(d.scores[SPEC[m][0]], index=d.tree_index) for m in shorts}
    tg = pd.read_csv(targets)
    recs = []
    for r in tg.itertuples():
        cl = {m: float(sc[m][r.tree_index]) for m in shorts}
        if any(cl[m] >= min(thr[m].values()) for m in shorts):
            recs.append({'address': r.address, 'step': int(r.step), 'tree_index': int(r.tree_index), 'clean': cl})
    print(f'{pre}: {shorts}, {len(recs)} of {len(tg)} rows flagged by at least one model; Q max {qmax}; {workers} workers; '
          f'thresholds {thr}', flush=True)
    t0 = time.time()
    res = []
    with Pool(workers, initializer=init_worker, initargs=(shorts, thr, qmax, '--check' in sys.argv)) as pool:
        for k, r in enumerate(pool.imap(run_task, recs, chunksize=2)):
            res.append(r)
            if (k + 1) % 20 == 0 or k + 1 == len(recs):
                print(f'{k + 1}/{len(recs)} rows, {sum(x["n"] for x in res):,} changes, {time.time() - t0:.0f} s', flush=True)
    if '--check' in sys.argv:
        print(f'largest |joint score - own scorer| {max(r["diff"] for r in res):.2e}', flush=True)
    for m in shorts:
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
                            'B_sat': BUDGETS[K], **{k: v for k, v in x.items() if k not in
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
    np.savez_compressed(npz, models=np.array(shorts), tree_index=np.array([r['tree_index'] for r in res]), offset=off,
                        scores=np.vstack([r['mat'].reshape(-1, len(shorts)) for r in res]),
                        seconds=np.array([r['seconds'] for r in res]))
    print(f'done in {time.time() - t0:.0f} s; mean {np.mean([r["seconds"] for r in res]):.1f} s per row', flush=True)


if __name__ == '__main__':
    main()

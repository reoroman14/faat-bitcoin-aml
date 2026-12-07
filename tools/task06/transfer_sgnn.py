# -*- coding: utf-8 -*-
# Task 6, step 5: transfer the successful feasible tree attacks (D1 donor) to SGNN. For each source tree model (RF,
# XGBoost, cost-sensitive XGBoost) and each budget, every successful attack is replayed on SGNN's step-t graph and
# scored. Attacks of one step are applied in ROUNDS: a round is a set of attacks of that step whose involved address
# sets are pairwise disjoint (this implies non-overlapping touched transactions, and - since SGNN has a 2-hop
# receptive field - makes a round score each attack exactly as if applied alone). An attack transfers (evades SGNN) if
# the attacked address and every new attacker address score below SGNN's threshold (prob_illicit < 0.5, i.e. argmax
# over the two logits is the licit class).
#
# Reports, per source model and budget: attacks replayed, the share that also evade SGNN, and SGNN recall on all
# illicit P2 test rows before and after removing the evaded rows. Also runs an agreement check: a random sample of
# attacks is scored alone (a one-attack round) and compared with its in-round decision.
# Output: data\attacks_task06\transfer\ (transfer.csv, per_attack.csv, agreement.csv, base_sgnn_scores.csv). Refuses
# to overwrite. Seeds: numpy RandomState(1) for the agreement sample.
import json
import os
import sys
import time

os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
os.environ.setdefault('SGNN_PROTOCOL', 'P2')
sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')

import numpy as np
import pandas as pd

from attack2.sgnn_rescore import load_model, StepBase, score_base, apply_and_score
from attack2.sgnn_build import build_delta, greedy_rounds

TREES = r'D:\BitcoinAML_SGNN\data\attacks_task06\trees_D1'
OUT = r'D:\BitcoinAML_SGNN\data\attacks_task06\transfer'
MODELS = ['RF', 'XGB', 'CS-XGB']
BUDGETS = [2, 5, 10]
THR = 0.5
N_AGREE = 300

if os.path.exists(OUT):
    sys.exit(f'refusing to run: {OUT} exists')


def main():
    t0 = time.time()
    model, device = load_model()
    print(f'device {device}; model loaded ({time.time()-t0:.0f}s)', flush=True)

    # base SGNN scores for every P2 test step (node -> prob); also address -> prob per step
    base_prob = {}
    base_rows = []
    for t in range(35, 50):
        b, prob = score_base(model, device, t)
        base_prob[t] = prob
        lab = np.where(b.y != 3)[0]
        base_rows.append(pd.DataFrame({'step': t, 'row': lab, 'address': b.addr[lab],
                                       'y': (b.y[lab] == 1).astype(int), 'prob': prob[lab]}))
    base_df = pd.concat(base_rows, ignore_index=True)
    os.makedirs(OUT)
    base_df.to_csv(os.path.join(OUT, 'base_sgnn_scores.csv'), index=False)
    # SGNN base flag of every illicit test row (by address+step)
    ill = base_df[base_df.y == 1].copy()
    ill['sgnn_flag'] = (ill['prob'] >= THR).astype(int)
    n_ill = len(ill)
    n_ill_flagged = int(ill['sgnn_flag'].sum())
    sgnn_base = {(int(r.step), r.address): float(r.prob) for r in ill.itertuples()}
    print(f'illicit P2 test rows {n_ill}; SGNN flags {n_ill_flagged} (recall_before {n_ill_flagged/n_ill:.4f}), '
          f'({time.time()-t0:.0f}s)', flush=True)

    # load the D1 tree attacks
    att = pd.read_csv(os.path.join(TREES, 'attacks.csv'))
    edges = pd.read_csv(os.path.join(TREES, 'edges.csv'))
    donors = pd.read_csv(os.path.join(TREES, 'donors.csv'))
    rz = np.load(os.path.join(TREES, 'rows.npz'))
    raid, rrole, rX = rz['attack_id'], rz['role'], rz['X']
    succ = att[att.success].copy()
    succ_ids = set(succ.attack_id)
    edges = edges[edges.attack_id.isin(succ_ids)]
    donors = donors[donors.attack_id.isin(succ_ids)]
    edge_by = {aid: g for aid, g in edges.groupby('attack_id')}
    donor_by = {aid: dict(zip(g.txId.astype('int64'), g.donor_txId.astype('int64')))
                for aid, g in donors[donors.donor_txId >= 0].groupby('attack_id')}
    # row rows.npz: role 0 = attacked a (final), role k>=1 = k-th new address; role -1 = initial a
    ridx = {}
    order = np.argsort(raid, kind='stable')
    for k in order:
        ridx.setdefault(int(raid[k]), {})[int(rrole[k])] = rX[k]
    print(f'successful D1 attacks: {len(succ):,} ({time.time()-t0:.0f}s)', flush=True)

    per = []
    alone_cache = {}   # attack_id -> delta (for the agreement check)
    rng = np.random.RandomState(1)
    for m in MODELS:
        for K in BUDGETS:
            sub = succ[(succ.model == m) & (succ.K == K)]
            if len(sub) == 0:
                continue
            # build deltas, grouped by step
            by_step = {}
            for r in sub.itertuples():
                aid = int(r.attack_id)
                new_addr = json.loads(r.new_addresses)
                rr = ridx[aid]
                a_row = rr[0]
                new_rows = [rr[j + 1] for j in range(len(new_addr))]
                t = int(r.step)
                base = StepBase.get(t)
                delta, involved = build_delta(base, edge_by[aid], donor_by.get(aid, {}), r.address,
                                              new_addr, a_row, new_rows)
                by_step.setdefault(t, []).append((aid, delta, involved))
                alone_cache[aid] = (t, delta)
            for t, lst in by_step.items():
                base = StepBase.get(t)
                members = greedy_rounds([(aid, inv) for aid, _d, inv in lst])
                dmap = {aid: d for aid, d, _ in lst}
                for round_ids in members:
                    deltas = [dmap[aid] for aid in round_ids]
                    res = apply_and_score(model, device, base, deltas)
                    for aid, scores in zip(round_ids, res):
                        r = sub[sub.attack_id == aid].iloc[0]
                        mx = max(scores.values())
                        per.append({'attack_id': aid, 'model': m, 'K': K, 'step': t, 'address': r.address,
                                    'sgnn_base_prob': sgnn_base.get((t, r.address), np.nan),
                                    'sgnn_prob_a': scores[r.address], 'sgnn_max_prob': mx,
                                    'evade_sgnn': bool(mx < THR)})
            print(f'  {m} K={K}: scored {len(sub):,} attacks ({time.time()-t0:.0f}s)', flush=True)
    per = pd.DataFrame(per)
    per.to_csv(os.path.join(OUT, 'per_attack.csv'), index=False)

    # agreement check: score a random sample alone and compare to the in-round decision
    pool = per['attack_id'].values
    pick = rng.choice(pool, size=min(N_AGREE, len(pool)), replace=False)
    agree = []
    for aid in pick:
        t, delta = alone_cache[int(aid)]
        base = StepBase.get(t)
        res = apply_and_score(model, device, base, [delta])[0]
        mx = max(res.values())
        row = per[per.attack_id == aid].iloc[0]
        agree.append({'attack_id': int(aid), 'alone_max': mx, 'round_max': row['sgnn_max_prob'],
                      'alone_evade': bool(mx < THR), 'round_evade': bool(row['evade_sgnn']),
                      'decision_same': bool((mx < THR) == row['evade_sgnn'])})
    agree = pd.DataFrame(agree)
    agree.to_csv(os.path.join(OUT, 'agreement.csv'), index=False)
    dmax = (agree['alone_max'] - agree['round_max']).abs().max()
    print(f'agreement sample {len(agree)}: decision same {agree.decision_same.mean()*100:.2f}%, '
          f'max |prob diff| {dmax:.2e}', flush=True)

    # transfer table + recall before/after
    rows = []
    for m in MODELS:
        for K in BUDGETS:
            p = per[(per.model == m) & (per.K == K)]
            n = len(p)
            if n == 0:
                continue
            evade = p[p.evade_sgnn]
            # rows removed from SGNN's flagged illicit set: attacked address SGNN-flagged before AND transfer-evaded
            removed = evade[evade.sgnn_base_prob >= THR]
            removed_rows = set((int(r.step), r.address) for r in removed.itertuples())
            rec_after = (n_ill_flagged - len(removed_rows)) / n_ill
            rows.append({'source_model': m, 'K': K, 'n_replayed': n, 'n_evade_sgnn': int(p.evade_sgnn.sum()),
                         'share_evade_sgnn': float(p.evade_sgnn.mean()),
                         'n_removed_from_flagged': len(removed_rows),
                         'recall_before': n_ill_flagged / n_ill, 'recall_after': rec_after})
    tr = pd.DataFrame(rows)
    tr.to_csv(os.path.join(OUT, 'transfer.csv'), index=False)
    print(tr.to_string(index=False), flush=True)
    print(f'done ({time.time()-t0:.0f}s)', flush=True)


if __name__ == '__main__':
    main()

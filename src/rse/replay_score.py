# -*- coding: utf-8 -*-
# Task 7: score a SAVED attack (task-5 table format: attacks.csv, edges.csv, donors.csv, rows.npz) with SGNN and the
# RSE variants, from its tables only (used for the transfer evaluation and the replay check).
#  - SGNN: the attack's step-t graph is rebuilt with src\attack2\sgnn_build.build_delta (touched/new transactions,
#    new addresses, the attacker rows) and scored by src\rse\sgnn_fast (correct removal of the old edges of touched
#    original transactions); returns probability and embedding of the attacked address and every new address.
#  - V2: the attacker rows (rows.npz roles 0.. = final row of the attacked address, then the new addresses).
#  - V3: for every target address, its step-t transactions after the attack = its original step-t transactions not
#    touched by the attack, plus the touched/new transactions in which it appears in the attack's edges; a new or
#    changed transaction is scored on its donor vector (donors.csv donor_txIds), a relabelled or untouched one on its
#    own features.
import json
import os

import numpy as np
import pandas as pd


class SavedRun:
    def __init__(self, run_dir, only_ids=None):
        self.dir = run_dir
        self.att = pd.read_csv(os.path.join(run_dir, 'attacks.csv'))
        ed = pd.read_csv(os.path.join(run_dir, 'edges.csv'))
        dn = pd.read_csv(os.path.join(run_dir, 'donors.csv'))
        if only_ids is not None:
            keep = set(int(x) for x in only_ids)
            self.att = self.att[self.att.attack_id.isin(keep)]
            ed = ed[ed.attack_id.isin(keep)]
            dn = dn[dn.attack_id.isin(keep)]
        self.edges_by = {int(a): g for a, g in ed.groupby('attack_id')}
        self.donor_single = {}
        self.donor_list = {}
        for a, g in dn.groupby('attack_id'):
            gg = g[g.donor_txId >= 0]
            self.donor_single[int(a)] = dict(zip(gg.txId.astype('int64'), gg.donor_txId.astype('int64')))
            lst = {}
            for r in gg.itertuples():
                ids = json.loads(r.donor_txIds) if 'donor_txIds' in gg.columns and isinstance(r.donor_txIds, str) \
                    else [int(r.donor_txId)]
                lst[int(r.txId)] = tuple(int(x) for x in ids) if ids else (int(r.donor_txId),)
            self.donor_list[int(a)] = lst
        rz = np.load(os.path.join(run_dir, 'rows.npz'))
        self.rows = {}
        ids = set(int(x) for x in self.att.attack_id)
        raid, rrole, rX = rz['attack_id'], rz['role'], rz['X']
        sel = np.isin(raid, list(ids))
        for k in np.where(sel)[0]:
            self.rows.setdefault(int(raid[k]), {})[int(rrole[k])] = rX[k]
        self.info = self.att.set_index('attack_id')

    def targets(self, aid):
        r = self.info.loc[aid]
        return [r['address']] + json.loads(r['new_addresses'])

    def attacker_rows(self, aid):
        n = len(self.targets(aid))
        return np.vstack([self.rows[int(aid)][j] for j in range(n)])

    def initial_row(self, aid):
        return self.rows[int(aid)][-1]


def v3_for_saved(G, v3, run, aid):
    # (n_targets, 2) V3 max/mean after the attack
    r = run.info.loc[aid]
    t = int(r['step'])
    ae = run.edges_by.get(int(aid))
    touched = set(ae.txId.astype('int64').tolist()) if ae is not None else set()
    dl = run.donor_list.get(int(aid), {})
    out = []
    for x in run.targets(aid):
        txs = []
        rows = G.addr_rows.get(x)
        if rows is not None:
            e = G.edges
            m = e['time_step'].values[rows] == t
            txs = [int(v) for v in pd.unique(e['txId'].values[rows][m]) if int(v) not in touched]
        if ae is not None:
            txs += [int(v) for v in pd.unique(ae.loc[ae.address == x, 'txId'].astype('int64'))]
        sc = []
        for tx in txs:
            if tx in dl:
                ids = dl[tx]
                vec = G.tx_X[G.tx_pos[np.asarray(ids, dtype=np.int64)].values].mean(axis=0)
                sc.append(v3.score_ids(ids, vec))
            else:
                sc.append(v3.score_ids((tx,), None))
        out.append((max(sc), float(np.mean(sc))) if sc else (np.nan, np.nan))
    return np.asarray(out, dtype=np.float64)


def sgnn_for_saved(sgnn, run, aid):
    from attack2.sgnn_build import build_delta
    r = run.info.loc[aid]
    t = int(r['step'])
    base = sgnn.step(t)
    tg = run.targets(aid)
    X = run.attacker_rows(aid)
    ae = run.edges_by.get(int(aid))
    if ae is None:
        ae = pd.DataFrame(columns=['txId', 'address', 'direction', 'value_sat', 'status'])
    delta, _ = build_delta(base, ae, run.donor_single.get(int(aid), {}), tg[0], tg[1:], X[0], list(X[1:]))
    sc = sgnn.score_deltas(t, [delta])[0]
    return np.array([sc[a][0] for a in tg]), np.vstack([sc[a][1] for a in tg])


def score_saved(G, sgnn, v3, rses, run, aid):
    # returns dict: sgnn_prob (n,), and per RSE name its scores (n,); X rows used
    X = run.attacker_rows(aid)
    p, e = sgnn_for_saved(sgnn, run, aid)
    v = v3_for_saved(G, v3, run, aid)
    out = {'sgnn_prob': p, 'v3': v, 'X': X}
    for r in rses:
        F = r.frame(p, e, r.v2_score(X), v[:, 0], v[:, 1])
        out[r.name] = r.predict(F)
    return out

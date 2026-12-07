# -*- coding: utf-8 -*-
# Task 6: build an apply_and_score delta (src\attack2\sgnn_rescore) for one saved attack, from the task-5 attack
# tables (edges.csv rows, donors.csv map, rows.npz feature rows) and the base step-t graph.
#
# Faithfulness of the SGNN scoring of an attack:
#  - the graph STRUCTURE is rebuilt exactly: new attacker addresses and new transactions become new nodes, the touched
#    transactions' flow edges and hyperedge memberships are replaced, hyperedge weights recomputed;
#  - the 237 features of the ATTACKER addresses (the attacked address a and every new attacker address) are the
#    attack's own recomputed rows (rows.npz), i.e. SGNN's address.x for them after the attack (55 causal wallet
#    features + 182 donor-imputed transaction means, exactly as the tree attack built them);
#  - a changed or new transaction NODE takes the donor transaction's raw Elliptic features (SGNN's transaction.x of
#    the donor); a relabelled transaction keeps its own;
#  - counterpart address feature ROWS are held at their pre-attack (base) values. The attack reroutes value through
#    the attacker's own new addresses/transactions (fully modelled as structure); a counterpart receives the same
#    value, so this affects only its own transaction-membership features, a second-order effect on a's score. This
#    choice is stated in the report and bounded by a full-recompute spot check (tools\task06\transfer_fullrecompute_check).
import json

import numpy as np

NEW_TX_BASE = 10_000_000_000


def build_delta(base, attack_edges, donors_map, a, new_addresses, a_row, new_rows):
    # attack_edges: DataFrame rows of this attack (txId, address, direction, value_sat, status) for step t
    # donors_map: {txId: donor_txId} (>=0) for new/changed txs; relabelled/own txs are absent
    orig, new = [], []
    for txId, g in attack_edges.groupby('txId', sort=True):
        txId = int(txId)
        ins = {r.address: int(r.value_sat) for r in g.itertuples() if r.direction == 'in'}
        outs = {r.address: int(r.value_sat) for r in g.itertuples() if r.direction == 'out'}
        donor = donors_map.get(txId)
        if txId >= NEW_TX_BASE:
            vec = base.Xtx[base.tx_pos[int(donor)]]            # new tx node: donor raw features
            new.append((vec, ins, outs))
        else:
            if donor is not None and int(donor) >= 0:
                vec = base.Xtx[base.tx_pos[int(donor)]]        # changed tx node: donor raw features
            else:
                vec = base.Xtx[base.tx_pos[txId]]              # relabelled: own features
            orig.append((txId, vec, ins, outs))
    addr_feat = {a: np.asarray(a_row, dtype=np.float64)}
    for j, na in enumerate(new_addresses):
        addr_feat[na] = np.asarray(new_rows[j], dtype=np.float64)
    involved = set(attack_edges['address'].tolist()) | set(new_addresses) | {a}
    delta = {'orig': orig, 'new': new, 'new_addrs': list(new_addresses), 'addr_feat': addr_feat,
             'targets': [a] + list(new_addresses)}
    return delta, involved


def greedy_rounds(items):
    # items: list of (key, involved_set); greedily pack into rounds with pairwise-disjoint involved sets
    rounds = []
    used = []           # list of (set_union) per round
    members = []        # list of lists of keys
    for key, inv in items:
        placed = False
        for r in range(len(used)):
            if used[r].isdisjoint(inv):
                used[r] |= inv
                members[r].append(key)
                placed = True
                break
        if not placed:
            used.append(set(inv))
            members.append([key])
    return members

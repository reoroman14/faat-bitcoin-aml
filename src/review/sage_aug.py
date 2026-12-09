# -*- coding: utf-8 -*-
# Task 10, step 9b: attacked addresses of FAAT as extra illicit nodes of the GraphSAGE train-step graphs.
#
# Every saved FAAT attack changes step t in its own way, so each attack's addresses (the attacked address and the new attacker
# addresses) are added as extra nodes with the links they have in THAT attack's modified step graph (link rule and incidence
# of src\final\sage: StepGraph, _pairs), and the clean nodes keep the links and the features of the clean graph: an extra
# node reads from its neighbours but is not read by any clean node (15,000 versions of one address would otherwise all
# be neighbours of the same clean node).
# A 2-layer GraphSAGE score needs, for every extra node, its own first-layer input (features and neighbour mean after the
# attack) and those of its neighbours. A neighbour whose own neighbourhood is changed by the attack is added as a copy
# (features and neighbour mean after the attack, not scored) if it has at most DEG_COPY = 50 links after the attack; a
# neighbour with more links changes very little and the clean node is used.
# layer_inputs(...) is the first part of src\final\sage.SageScorer.score_delta, copied, returning these inputs instead of
# the score (reports\task_10_changes.md).
import numpy as np

from final.sage import N_FEAT, _pairs, scale

DEG_COPY = 50


def layer_inputs(g, mn, sc, touched, attackers, rows, deg_copy=DEG_COPY):
    # g: final.sage.StepGraph; touched / attackers / rows as SageScorer.score_delta
    # returns (X (m, 237), M (m, 237): features and neighbour means of the extra nodes, the attackers first, then the copies;
    #          nbr: per attacker (list of extra-node indices, array of clean node indices)); all scaled
    n0 = g.n
    new_idx = {}

    def idx(x):
        p = g.addr_pos.get(x)
        if p is None:
            p = new_idx.setdefault(x, n0 + len(new_idx))
        return p

    tg = np.array([idx(x) for x in attackers], dtype=np.int64)
    after = [([idx(x) for x in ins], [idx(x) for x in outs]) for _, ins, outs in touched]
    old = [g.tx_pos[int(x)] for x, _, _ in touched if x is not None]
    before = [(g.I.indices[g.I.indptr[x]:g.I.indptr[x + 1]], g.O.indices[g.O.indptr[x]:g.O.indptr[x + 1]]) for x in old]
    U = np.unique(np.concatenate([tg] + [np.asarray(s, dtype=np.int64) for p in before + after for s in p]))
    m = len(U)

    def side(lists, j):
        M = np.zeros((len(lists), m))
        for k, p in enumerate(lists):
            M[k, np.searchsorted(U, np.asarray(p[j], dtype=np.int64))] = 1.0
        return M

    Cu = np.zeros((m, m))
    nb = int(np.searchsorted(U, n0))
    Cu[:nb, :nb] = g.C[U[:nb]][:, U[:nb]].toarray()
    Cm = Cu - _pairs(side(before, 0), side(before, 1)) + _pairs(side(after, 0), side(after, 1))
    Lb, La = Cu > 0.5, Cm > 0.5
    np.fill_diagonal(La, False)
    Xb = np.zeros((m, N_FEAT))
    Xb[:nb] = g.X[U[:nb]]
    Xn = Xb.copy()
    tpos = np.searchsorted(U, tg)
    Xn[tpos] = scale(rows, mn, sc)
    Sb = np.zeros((m, N_FEAT))
    Sb[:nb] = g.S[U[:nb]]
    db = np.zeros(m)
    db[:nb] = g.deg[U[:nb]]
    same = Lb & La
    only_b, only_a = (Lb & ~La).astype(np.float64), (La & ~Lb).astype(np.float64)
    S = Sb - only_b @ Xb + only_a @ Xn + same[:, tpos].astype(np.float64) @ (Xn[tpos] - Xb[tpos])
    deg = db + La.sum(1) - Lb.sum(1)
    X, M, pos = [], [], {}
    for k, p in enumerate(tpos):
        X.append(Xn[p])
        M.append(S[p] / max(deg[p], 1.0))
        pos[int(U[p])] = k
    nbr = []
    for k, v in enumerate(tg):
        ex, cl = [], []
        for u in np.where(La[tpos[k]])[0]:
            key = int(U[u])
            if key in pos:
                ex.append(pos[key])
            elif deg[u] <= deg_copy:
                pos[key] = len(X)
                X.append(Xn[u])
                M.append(S[u] / max(deg[u], 1.0))
                ex.append(pos[key])
            else:
                cl.append(key)
        if v < n0:
            # neighbours of the attacked address through untouched transactions
            nv = g.nbrs(v)
            for u in nv[~np.isin(nv, U[:nb])]:
                key = int(u)
                if key in pos:
                    ex.append(pos[key])
                elif g.deg[u] <= deg_copy:
                    d = g.S[u].copy()
                    for j, q in enumerate(tg):
                        if q < n0 and u in g.nbrs(q):
                            d += Xn[tpos[j]] - Xb[tpos[j]]
                    pos[key] = len(X)
                    X.append(g.X[u])
                    M.append(d / g.deg[u])
                    ex.append(pos[key])
                else:
                    cl.append(key)
        nbr.append((ex, np.array(cl, dtype=np.int64)))
    return np.array(X), np.array(M), nbr


def score_from_inputs(w, X, M, nbr, Xc, Mc):
    # illicit probability of the attackers from layer_inputs (numpy; Xc, Mc = clean features and means of the step), used
    # to compare with the attack-time rescorer
    def layer(name, mean, x):
        return np.maximum(mean @ w[f'{name}.lin_l.weight'].T + w[f'{name}.lin_l.bias'] + x @ w[f'{name}.lin_r.weight'].T, 0)
    H = layer('conv1', M, X)
    out = []
    for k, (ex, cl) in enumerate(nbr):
        parts = [H[ex]]
        if len(cl):
            parts.append(layer('conv1', Mc[cl], Xc[cl]))
        h = np.vstack(parts)
        mean = h.mean(0) if len(h) else np.zeros(H.shape[1])
        h2 = layer('conv2', mean[None, :], H[k][None, :])
        z = (h2 @ w['lin.weight'].T + w['lin.bias'])[0]
        out.append(1 / (1 + np.exp(z[0] - z[1])))
    return np.array(out)

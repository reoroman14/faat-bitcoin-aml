# -*- coding: utf-8 -*-
# Task 9, step 1: the GraphSAGE baseline.
#
# Graph: one homogeneous address graph per time step. Two addresses of a step are linked (undirected, no self-loop,
#   one edge however many transactions link them) if they appear in the same step-t transaction as an input and an
#   output of it, or as two inputs of it. Two outputs of the same transaction are not linked. The step-t transactions
#   are the causal edges of step t (the per-step cache of task 7, checked against data\attacks\cache\edges.pkl).
# Node features: the 237 causal address features, MinMax-scaled per column with the minimum and maximum over all
#   address rows of train steps 1-30 (labelled or not; no validation or test row). Values of later steps are not
#   clipped, so they may leave [0, 1].
# Model: SAGEConv(237, 128, mean) - ReLU - dropout 0.3 - SAGEConv(128, 128, mean) - ReLU - dropout 0.3 - Linear(128, 2).
#   score = softmax probability of the illicit class; decision score >= 0.5 (argmax, as SGNN).
#
# Two scoring paths:
#   full_scores(...)  the PyG model on a whole step graph rebuilt from an edge list (used for the saved predictions and
#                     for the independent replay check on the full modified edge table);
#   SageScorer        the attack-time rescorer: for every attack state it rebuilds the links of the addresses in the
#                     touched / new transactions and the 2-hop inputs of the attacked address and of every new attacker
#                     address, and evaluates the two layers for these addresses only. A 2-layer GraphSAGE score of a
#                     node depends only on its 2-hop neighbourhood and the scaler is fixed, so this is the same value
#                     as scoring the whole rebuilt step graph. As for SGNN in task 7, the 237-feature rows of the
#                     attacker addresses are recomputed and the feature rows of the other addresses keep their
#                     pre-attack values.
import os
from collections import OrderedDict

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

from final.common import SAGE, STEP_CACHE

N_FEAT = 237
HIDDEN = 128
DROPOUT = 0.3
SAGE_THR = 0.5


class SageNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        from torch_geometric.nn import SAGEConv
        self.conv1 = SAGEConv(N_FEAT, HIDDEN, aggr='mean')
        self.conv2 = SAGEConv(HIDDEN, HIDDEN, aggr='mean')
        self.lin = torch.nn.Linear(HIDDEN, 2)

    def forward(self, x, adj):
        h = F.dropout(F.relu(self.conv1(x, adj)), DROPOUT, self.training)
        h = F.dropout(F.relu(self.conv2(h, adj)), DROPOUT, self.training)
        return self.lin(h)


# ------------------------------------------------------------------------------------------------ graph
def incidence(tx, addr, n_tx, n_addr):
    # transaction x address 0/1 matrix of one side (an address counts once per transaction)
    m = sp.csr_matrix((np.ones(len(tx), dtype=np.int32), (tx, addr)), shape=(n_tx, n_addr))
    m.sum_duplicates()
    m.data[:] = 1
    return m


def link_counts(in_tx, in_addr, out_tx, out_addr, n_tx, n_addr):
    # symmetric count matrix: entry (u, v) > 0 iff u and v are linked (input-input or input-output); zero diagonal
    I = incidence(in_tx, in_addr, n_tx, n_addr)
    O = incidence(out_tx, out_addr, n_tx, n_addr)
    IO = (I.T @ O).tocsr()
    C = ((I.T @ I) + IO + IO.T).tocoo()
    keep = C.row != C.col
    C = sp.csr_matrix((C.data[keep], (C.row[keep], C.col[keep])), shape=C.shape)
    C.eliminate_zeros()
    C.sort_indices()
    return C


def torch_adj(C, device='cpu'):
    # 0/1 adjacency as a torch sparse CSR matrix; the matrix is symmetric, so adj = adj_t (the PyG convention)
    return torch.sparse_csr_tensor(torch.as_tensor(C.indptr.astype(np.int64)),
                                   torch.as_tensor(C.indices.astype(np.int64)),
                                   torch.ones(C.nnz, dtype=torch.float32), size=C.shape).to(device)


def load_step(t):
    z = np.load(os.path.join(STEP_CACHE, f'step_{int(t):02d}.npz'), allow_pickle=False)
    return {k: z[k] for k in ('addr', 'Xaddr', 'txid', 'in_tx', 'in_addr', 'out_tx', 'out_addr')}


def load_scaler():
    z = np.load(os.path.join(SAGE, 'scaler.npz'))
    return z['mn'], z['scale']


def scale(X, mn, sc):
    return ((np.asarray(X, dtype=np.float64) - mn) * sc).astype(np.float32)


def load_net(seed, device='cpu'):
    net = SageNet()
    net.load_state_dict(torch.load(os.path.join(SAGE, f'seed{seed}', 'model.pth'), map_location=device)['model'])
    return net.to(device).eval()


def full_scores(net, X, C, device='cpu'):
    # illicit probability of every node of a step graph
    with torch.no_grad():
        out = net(torch.as_tensor(X, device=device), torch_adj(C, device))
        return torch.softmax(out, dim=1)[:, 1].cpu().numpy().astype(np.float64)


# ------------------------------------------------------------------------------------------------ attack-time rescorer
class StepGraph:
    def __init__(self, t, mn, sc):
        d = load_step(t)
        self.t = int(t)
        self.n = len(d['addr'])
        self.addr_pos = {a: k for k, a in enumerate(d['addr'].tolist())}
        self.tx_pos = {int(x): k for k, x in enumerate(d['txid'].tolist())}
        ntx = len(d['txid'])
        self.I = incidence(d['in_tx'], d['in_addr'], ntx, self.n)
        self.O = incidence(d['out_tx'], d['out_addr'], ntx, self.n)
        self.C = link_counts(d['in_tx'], d['in_addr'], d['out_tx'], d['out_addr'], ntx, self.n)
        self.X = scale(d['Xaddr'], mn, sc).astype(np.float64)
        A = self.C.copy()
        A.data = np.ones(A.nnz, dtype=np.float64)
        self.S = A @ self.X
        self.deg = np.diff(A.indptr).astype(np.float64)

    def nbrs(self, v):
        return self.C.indices[self.C.indptr[v]:self.C.indptr[v + 1]]


def _pairs(I, O):
    # dense U x U number of touched transactions linking each pair (input-input, input-output, output-input)
    IO = I.T @ O
    return I.T @ I + IO + IO.T


class SageScorer:
    def __init__(self, seed, max_steps=3):
        net = load_net(seed)
        w = {k: v.numpy().astype(np.float64) for k, v in net.state_dict().items()}
        # SAGEConv: lin_l on the neighbour mean (with bias), lin_r on the node itself (without bias)
        assert 'conv1.lin_r.bias' not in w
        self.w = w
        self.mn, self.sc = load_scaler()
        self.seed, self.name, self.threshold = seed, f'SAGE_s{seed}', SAGE_THR
        self.max_steps = max_steps
        self._steps = OrderedDict()

    def step(self, t):
        t = int(t)
        if t not in self._steps:
            self._steps[t] = StepGraph(t, self.mn, self.sc)
            while len(self._steps) > self.max_steps:
                self._steps.popitem(last=False)
        self._steps.move_to_end(t)
        return self._steps[t]

    def _layer(self, name, mean, x):
        w = self.w
        h = mean @ w[f'{name}.lin_l.weight'].T + w[f'{name}.lin_l.bias'] + x @ w[f'{name}.lin_r.weight'].T
        return np.maximum(h, 0.0)

    def score_delta(self, g, touched, attackers, rows):
        # touched: [(txId or None for a new transaction, input addresses, output addresses)] final versions of every
        # changed / new step-t transaction; attackers: [attacked address] + new addresses; rows: their raw 237 rows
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
        before = [(g.I.indices[g.I.indptr[x]:g.I.indptr[x + 1]], g.O.indices[g.O.indptr[x]:g.O.indptr[x + 1]])
                  for x in old]
        # U: every address of a touched / new transaction (before or after) and the attacker addresses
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
        Xn[tpos] = scale(rows, self.mn, self.sc)
        # neighbour sums and degrees of U after the attack
        Sb = np.zeros((m, N_FEAT))
        Sb[:nb] = g.S[U[:nb]]
        db = np.zeros(m)
        db[:nb] = g.deg[U[:nb]]
        Lbf, Laf = Lb.astype(np.float64), La.astype(np.float64)
        same = Lb & La
        only_b, only_a = (Lb & ~La).astype(np.float64), (La & ~Lb).astype(np.float64)
        S = Sb - only_b @ Xb + only_a @ Xn + same[:, tpos].astype(np.float64) @ (Xn[tpos] - Xb[tpos])
        deg = db + Laf.sum(1) - Lbf.sum(1)
        # base attacker addresses (the attacked address): neighbours outside U, linked through untouched transactions
        out = np.empty(len(tg))
        H1u = self._layer('conv1', S / np.maximum(deg, 1.0)[:, None], Xn)
        for k, v in enumerate(tg):
            H = H1u[La[tpos[k]]]
            if v < n0:
                nv = g.nbrs(v)
                ext = nv[~np.isin(nv, U[:nb])]
                if len(ext):
                    # their own neighbour sums change only by the attackers' new feature rows
                    Se = g.S[ext].copy()
                    for j, q in enumerate(tg):
                        if q < n0:
                            lk = np.isin(ext, g.nbrs(q))
                            Se[lk] += Xn[tpos[j]] - Xb[tpos[j]]
                    He = self._layer('conv1', Se / g.deg[ext][:, None], g.X[ext])
                    H = np.vstack([H, He])
            mean = H.mean(0) if len(H) else np.zeros(HIDDEN)
            h2 = self._layer('conv2', mean[None, :], H1u[tpos[k]][None, :])
            z = (h2 @ self.w['lin.weight'].T + self.w['lin.bias'])[0]
            out[k] = 1.0 / (1.0 + np.exp(z[0] - z[1]))
        return out

    def score(self, G, s0, states):
        # same interface as the scorers of src\rse\rse_model
        from attack2.rebuild2 import rebuild_rows
        X = rebuild_rows(G, [(st, st.attackers) for st in states])
        g = self.step(s0.t)
        res, k = [], 0
        for st in states:
            n = len(st.attackers)
            touched = []
            for txId, tx in st.txs.items():
                o = s0.txs.get(txId)
                if o is not None and (tx is o or tx.same_as(o)):
                    continue
                assert tx.step == s0.t
                touched.append((None if tx.kind == 'new' else int(txId), list(tx.ins), list(tx.outs)))
            s = self.score_delta(g, touched, st.attackers, X[k:k + n])
            res.append((dict(zip(st.attackers, (s - self.threshold).tolist())), {'rows': X[k:k + n], 'score': s}))
            k += n
        return res


def sage_for_saved(scorer, run, aid):
    # scores of a saved attack (src\rse\replay_score.SavedRun) from its tables, with the fast rescorer
    from attack2.sgnn_build import NEW_TX_BASE
    r = run.info.loc[aid]
    ae = run.edges_by.get(int(aid))
    touched = []
    if ae is not None:
        for txId, q in ae.groupby('txId', sort=True):
            touched.append((None if int(txId) >= NEW_TX_BASE else int(txId),
                            q.loc[q.direction == 'in', 'address'].tolist(),
                            q.loc[q.direction == 'out', 'address'].tolist()))
    return scorer.score_delta(scorer.step(int(r['step'])), touched, run.targets(aid), run.attacker_rows(aid))


def full_scores_from_edges(net, mod_step_edges, t, targets, rows, mn, sc):
    # independent check: the whole step graph rebuilt from a modified edge table (rows of step t only), scored with
    # the PyG model; address order = original step order, then new addresses
    d = load_step(t)
    X = scale(d['Xaddr'], mn, sc)
    pos = {a: k for k, a in enumerate(d['addr'].tolist())}
    extra = []
    for a in targets:
        if a not in pos:
            pos[a] = len(pos)
            extra.append(a)
    X = np.vstack([X, np.zeros((len(extra), N_FEAT), dtype=np.float32)])
    for a, r in zip(targets, rows):
        X[pos[a]] = scale(np.asarray(r)[None, :], mn, sc)[0]
    e = mod_step_edges
    txs, txc = np.unique(e['txId'].values.astype(np.int64), return_inverse=True)
    ad = np.array([pos[a] for a in e['address'].values], dtype=np.int64)
    isin = (e['direction'].values == 'in')
    C = link_counts(txc[isin], ad[isin], txc[~isin], ad[~isin], len(txs), len(X))
    p = full_scores(net, X, C)
    return np.array([p[pos[a]] for a in targets])

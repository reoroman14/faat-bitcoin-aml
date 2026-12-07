# -*- coding: utf-8 -*-
# Task 7, view V1: the frozen task-4 causal SGNN (epoch 10) as a scorer that returns, for address nodes of one time
# step, the illicit probability AND the address embedding of the last hidden layer before the classifier (the 64-d
# input of SGNN's final nn.Linear, model.fcs.out).
#
# Two paths, both on the step-t graph (SGNN scores every step as its own graph; task 6, src\attack2\sgnn_rescore):
#  full_forward(t)        the standard model forward on the unmodified step graph, built exactly as
#                         src\attack2\sgnn_rescore.score_graph builds it (imported); the embedding is read with a
#                         forward pre-hook on model.fcs.out. Used for the base scores of every P2 row and the check
#                         against the task-4 predictions.
#  score_deltas(t, deltas) the fast path for attacks. A delta is the task-6 format (src\attack2\sgnn_rescore):
#                         touched original txs, new txs, new attacker addresses, recomputed 237-feature rows of the
#                         attacker addresses, and the target addresses. Every delta is scored ALONE on its own full
#                         modified step graph (no rounds needed). The graph-level blocks that mix nodes (the HAN block,
#                         whose semantic attention averages over all nodes of the step, and the hypergraph block) run
#                         on the full modified graph; the per-node blocks (projection, 6-layer transformer over the
#                         node's three tokens, FC layers with eval-mode BatchNorm, classifier) run only on the target
#                         rows. This is the same computation as the model forward restricted to the rows that are read
#                         back (the per-node blocks do not mix rows), about 4x faster. The per-step MinMax scaling is
#                         done on the GPU in float64 (identical IEEE operations to the numpy path), then cast to
#                         float32 as SGNN does. FCLayer skips BatchNorm when it sees a single row (x.shape[0] > 1),
#                         so the head is always run on at least two rows (the first target is repeated as padding).
# Nothing in baseline\ is modified: the model is built and loaded by src\attack2\sgnn_rescore.load_model and its
# sub-modules are called as they are.
import os
from collections import OrderedDict

import numpy as np
import torch

from rse.common import STEP_CACHE

N_FEAT = 237
N_TX = 182
EMB_DIM = 64


class StepData:
    # the unmodified step-t inputs of SGNN (same arrays as src\attack2\sgnn_rescore.StepBase, from the per-step cache
    # written by tools\task07\build_step_cache.py), plus float64 copies of the raw features on the GPU
    def __init__(self, t, device):
        z = np.load(os.path.join(STEP_CACHE, f'step_{int(t):02d}.npz'), allow_pickle=False)
        self.t = int(t)
        for k in ('addr', 'Xaddr', 'y', 'txid', 'Xtx', 'in_tx', 'in_addr', 'in_val', 'out_tx', 'out_addr', 'hyper_w'):
            setattr(self, k, z[k])
        self.n_addr, self.n_tx = len(self.addr), len(self.txid)
        self.addr_pos = {a: k for k, a in enumerate(self.addr.tolist())}
        self.tx_pos = {int(x): k for k, x in enumerate(self.txid.tolist())}
        self.Xaddr_g = torch.as_tensor(self.Xaddr, dtype=torch.float64, device=device)
        self.Xtx_g = torch.as_tensor(self.Xtx, dtype=torch.float64, device=device)


_EPS10 = 10 * np.finfo(np.float64).eps


def _minmax_gpu(x):
    # exactly sklearn 1.3.1 MinMaxScaler().fit_transform on a float64 array, then float32 (torch.Tensor in SGNN):
    #   range = max - min; a NEAR-constant column (range < 10 * float64 eps) gets range 1 (sklearn
    #   _handle_zeros_in_scale); scale = 1 / range; min_ = 0 - min * scale; X * scale, then + min_ (two separate
    #   operations, as numpy does them, so no fused multiply-add changes the rounding).
    # Note: src\attack2\sgnn_rescore.minmax computes (x - min) / range and only maps an EXACTLY constant column; it
    # differs from sklearn on near-constant columns (found at step 34, column 69; reported in task 7).
    mn = x.min(dim=0).values
    mx = x.max(dim=0).values
    rng = mx - mn
    rng = torch.where(rng < _EPS10, torch.ones_like(rng), rng)
    scale = 1.0 / rng
    min_ = 0.0 - mn * scale
    y = x * scale
    y = y + min_
    return y.to(torch.float32)


def sk_minmax(x):
    # sklearn MinMaxScaler().fit_transform itself (CPU; used for the 1-column hyperedge weights)
    from sklearn.preprocessing import MinMaxScaler
    return MinMaxScaler().fit_transform(np.asarray(x, dtype=np.float64))


class FastSGNN:
    def __init__(self, device=None, max_steps=8):
        from attack2.sgnn_rescore import load_model
        self.model, self.device = load_model(device)
        self.max_steps = max_steps
        self._steps = OrderedDict()
        self._emb = None
        self.model.fcs.out.register_forward_pre_hook(self._hook)

    def _hook(self, module, inputs):
        self._emb = inputs[0].detach()

    def step(self, t):
        t = int(t)
        s = self._steps.get(t)
        if s is None:
            s = StepData(t, self.device)
            self._steps[t] = s
            while len(self._steps) > self.max_steps:
                self._steps.popitem(last=False)
        else:
            self._steps.move_to_end(t)
        return s

    # ---------------------------------------------------------------- full forward on the unmodified step graph
    def full_forward(self, t):
        # the model's own forward (all nodes) on the unmodified step graph, built with sklearn-exact scaling
        b = self.step(t)
        hd, hyper = self._build(b.Xaddr_g, b.Xtx_g, b.in_addr, b.in_tx, b.out_addr, b.out_tx, b.hyper_w)
        with torch.no_grad():
            out = self.model(hetero_data=hd, hyper_data=hyper)
            prob = torch.softmax(out, dim=1)[:, 1].cpu().numpy().astype(np.float64)
        emb = self._emb.cpu().numpy().astype(np.float64)
        return prob, emb

    def _build(self, Xa, Xt, in_a, in_t, out_a, out_t, hyper_w):
        # HeteroData (insertion order as src\attack2\sgnn_rescore.build_hetero) and the hypergraph Data
        from attack2.sgnn_rescore import _import_sgnn
        _import_sgnn()
        from torch_geometric.data import HeteroData, Data
        dev = self.device
        hd = HeteroData()
        hd['address'].x = _minmax_gpu(Xa)
        hd['transaction'].x = _minmax_gpu(Xt)
        ia = torch.as_tensor(in_a, device=dev)
        it = torch.as_tensor(in_t, device=dev)
        oa = torch.as_tensor(out_a, device=dev)
        ot = torch.as_tensor(out_t, device=dev)
        hd['address', 'flow_reverse', 'transaction'].edge_index = torch.stack((oa, ot))
        hd['transaction', 'flow_reverse', 'address'].edge_index = torch.stack((it, ia))
        hd['address', 'flow', 'transaction'].edge_index = torch.stack((ia, it))
        hd['transaction', 'flow', 'address'].edge_index = torch.stack((ot, oa))
        hw = torch.as_tensor(sk_minmax(np.asarray(hyper_w).reshape(-1, 1)), dtype=torch.float32, device=dev)
        hyper = Data(hyperedge_index=torch.stack((ia, it)), hyperedge_weight=hw)
        return hd, hyper

    # ---------------------------------------------------------------- fast path for modified graphs
    def _graph(self, b, d, task6_edges=False):
        # assemble the modified step graph of one delta; returns raw feature tensors, edges, hyper weights, node index
        # map. task6_edges=True reproduces src\attack2\sgnn_rescore.apply_and_score, which compares transaction NODE
        # indices with txIds when it drops the old edges of touched original transactions, so it never drops them
        # (used only to confirm this diagnosis in tools\task07\v1_base.py).
        n_addr0, n_tx0 = b.n_addr, b.n_tx
        new_addr_idx = {a: n_addr0 + k for k, a in enumerate(d['new_addrs'])}

        def aidx(a):
            p = b.addr_pos.get(a)
            return p if p is not None else new_addr_idx[a]

        dev = self.device
        # address features: base rows, replaced rows of the involved addresses, appended rows of new addresses
        n_new = len(new_addr_idx)
        if n_new:
            Xa = torch.cat([b.Xaddr_g, torch.zeros((n_new, N_FEAT), dtype=torch.float64, device=dev)])
        else:
            Xa = b.Xaddr_g.clone()
        if d['addr_feat']:
            idx = [aidx(a) for a in d['addr_feat']]
            vals = np.asarray([d['addr_feat'][a] for a in d['addr_feat']], dtype=np.float64)
            Xa[torch.as_tensor(idx, device=dev)] = torch.as_tensor(vals, device=dev)
        # transaction features: base rows, donor rows of touched originals, appended rows of new transactions
        n_newtx = len(d['new'])
        if n_newtx:
            Xt = torch.cat([b.Xtx_g, torch.as_tensor(np.asarray([v for v, _, _ in d['new']], dtype=np.float64),
                                                     device=dev)])
        else:
            Xt = b.Xtx_g.clone()
        if d['orig']:
            tidx = [b.tx_pos[int(x)] for x, _, _, _ in d['orig']]
            tv = np.asarray([v for _, v, _, _ in d['orig']], dtype=np.float64)
            Xt[torch.as_tensor(tidx, device=dev)] = torch.as_tensor(tv, device=dev)
        # edges: the base edges minus those of touched originals, plus the final edges (same order as task 6)
        rm = [] if task6_edges else [b.tx_pos[int(x)] for x, _, _, _ in d['orig']]
        hyper_w = np.empty(n_tx0 + n_newtx, dtype=np.float64)
        hyper_w[:n_tx0] = b.hyper_w
        if rm:
            keep_in = ~np.isin(b.in_tx, rm)
            keep_out = ~np.isin(b.out_tx, rm)
            in_a, in_t = [b.in_addr[keep_in]], [b.in_tx[keep_in]]
            out_a, out_t = [b.out_addr[keep_out]], [b.out_tx[keep_out]]
        else:
            in_a, in_t, out_a, out_t = [b.in_addr], [b.in_tx], [b.out_addr], [b.out_tx]
        txs = [(b.tx_pos[int(x)], ins, outs) for x, _, ins, outs in d['orig']]
        txs += [(n_tx0 + k, ins, outs) for k, (_, ins, outs) in enumerate(d['new'])]
        for node, ins, outs in txs:
            hyper_w[node] = sum(ins.values())
            if ins:
                in_a.append(np.fromiter((aidx(a) for a in ins), dtype=np.int64, count=len(ins)))
                in_t.append(np.full(len(ins), node, dtype=np.int64))
            if outs:
                out_a.append(np.fromiter((aidx(a) for a in outs), dtype=np.int64, count=len(outs)))
                out_t.append(np.full(len(outs), node, dtype=np.int64))
        in_a, in_t = np.concatenate(in_a), np.concatenate(in_t)
        out_a, out_t = np.concatenate(out_a), np.concatenate(out_t)
        return Xa, Xt, in_a, in_t, out_a, out_t, hyper_w, aidx

    def _forward_targets(self, Xa, Xt, in_a, in_t, out_a, out_t, hyper_w, tidx):
        dev, m = self.device, self.model
        hd, hyper = self._build(Xa, Xt, in_a, in_t, out_a, out_t, hyper_w)
        xa = hd['address'].x
        rows = list(tidx) if len(tidx) > 1 else [tidx[0], tidx[0]]
        r = torch.as_tensor(rows, device=dev)
        with torch.no_grad():
            h_han = m.hans(hd.x_dict, hd.edge_index_dict)
            h_hg = m.hgs(xa, hyper.hyperedge_index, hyper.hyperedge_weight)
            x0 = xa[r]
            z = m.proj(x0)
            z = m.tfe(torch.stack((z, h_han[r], h_hg[r]), dim=1))
            for lin in m.fcs.fcs:
                z = lin(z)
            logits = m.fcs.out(z)
            prob = torch.softmax(logits, dim=1)[:, 1]
        prob = prob.cpu().numpy().astype(np.float64)[:len(tidx)]
        emb = z.cpu().numpy().astype(np.float64)[:len(tidx)]
        return prob, emb

    def score_deltas(self, t, deltas):
        # every delta alone on its own modified full step graph; returns [{addr: (prob, emb64)} per delta]
        b = self.step(t)
        out = []
        for d in deltas:
            Xa, Xt, in_a, in_t, out_a, out_t, hyper_w, aidx = self._graph(b, d)
            tidx = [aidx(a) for a in d['targets']]
            prob, emb = self._forward_targets(Xa, Xt, in_a, in_t, out_a, out_t, hyper_w, tidx)
            out.append({a: (float(prob[k]), emb[k]) for k, a in enumerate(d['targets'])})
        return out

    def score_deltas_full(self, t, deltas, task6_edges=False):
        # reference: the model's own forward over ALL nodes of each modified graph, targets read back
        b = self.step(t)
        out = []
        for d in deltas:
            Xa, Xt, in_a, in_t, out_a, out_t, hyper_w, aidx = self._graph(b, d, task6_edges)
            hd, hyper = self._build(Xa, Xt, in_a, in_t, out_a, out_t, hyper_w)
            with torch.no_grad():
                o = self.model(hetero_data=hd, hyper_data=hyper)
                prob = torch.softmax(o, dim=1)[:, 1].cpu().numpy().astype(np.float64)
            emb = self._emb.cpu().numpy().astype(np.float64)
            out.append({a: (float(prob[aidx(a)]), emb[aidx(a)]) for a in d['targets']})
        return out

    def score_nodes_fast(self, t, rows):
        # fast path on the UNMODIFIED step graph for the given node rows (used to check fast == full)
        b = self.step(t)
        d = {'orig': [], 'new': [], 'new_addrs': [], 'addr_feat': {}, 'targets': []}
        Xa, Xt, in_a, in_t, out_a, out_t, hyper_w, _ = self._graph(b, d)
        return self._forward_targets(Xa, Xt, in_a, in_t, out_a, out_t, hyper_w, list(rows))

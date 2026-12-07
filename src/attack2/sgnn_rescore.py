# -*- coding: utf-8 -*-
# Task 6, step 4: fast SGNN rescoring of a single time step.
#
# SGNN scores every time step as its own graph (one HeteroData + one hypergraph Data per step; the model forward runs
# on one step). So a modified edge table that touches only step t changes only the step-t inputs. This module rebuilds
# the step-t inputs and scores the step-t address rows, including the rows of new attacker addresses.
#
# The four step-t inputs that depend on the step's edges (confirmed in baseline\SGNN_causal, see the task-6 report):
#   1. address.x       = MinMaxScaler().fit_transform(addr_features[:, 2:])   (237 features, per-step column scaling)
#   2. transaction.x   = MinMaxScaler().fit_transform(txs_features[:, 5:])    (182 Elliptic tx features)
#   3. flow / flow_reverse edges  address<->transaction  (inputs = addrTxValue, outputs = txAddrValue)
#   4. hyperedge_index + hyperedge_weight  (an address is in hyperedge <tx> iff it is an INPUT of tx; the weight of
#      hyperedge <tx> is the sum of its input values, MinMaxScaler per step)
# addr_edge_index and tx_edge_index exist in the hypergraph Data but are NOT read by the model forward.
#
# The scored probability of a node is invariant to the node ordering (per-column MinMaxScaler; permutation-equivariant
# HAN and hypergraph convolutions; a per-node transformer; eval-mode BatchNorm running statistics). So for an attack
# the graph may be built in any consistent order and the scores read back by address; only the clean check builds the
# step in SGNN's exact order to match the saved predictions row by row.
import os
import sys

os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
os.environ.setdefault('SGNN_PROTOCOL', 'P2')

import numpy as np
import torch

SGNN_ATTACK = r'D:\BitcoinAML_SGNN\baseline\SGNN_attack'
SGNN_CAUSAL = r'D:\BitcoinAML_SGNN\baseline\SGNN_causal'
NP_DIR = os.path.join(SGNN_ATTACK, 'data', 'np', 'addr0_tx_mean')
CAUSAL_NPZ = r'D:\BitcoinAML_SGNN\data\causal_features\addr_feature_np_list.npz'
SUB = '128128_128128_128128_128_12864_t3549_sTrue5.0_f1r1_P2tr1-30v31-34_val_loss'
STEM = 'd0.3b1_t1000_112819262641st_0edge_cw0.50.5l0.0010.2e100'
PTH = os.path.join(SGNN_CAUSAL, 'results', 'addr', 'SGNN_addr_att', 'paras', SUB, f'{STEM}_10.pth')

N_WALLET = 55
N_TXMEAN = 182
N_FEAT = N_WALLET + N_TXMEAN  # 237


def _import_sgnn():
    if SGNN_ATTACK not in sys.path:
        sys.path.insert(0, SGNN_ATTACK)


def load_model(device=None):
    # build SGNN_addr_att exactly as training did and load the validation-selected epoch-10 weights
    _import_sgnn()
    from train.train_config import creat_SGNN_addr_att, device as cfg_device
    dev = cfg_device if device is None else device
    model = creat_SGNN_addr_att()
    state = torch.load(PTH, map_location=dev)
    model.load_state_dict(state['model'])
    model.to(dev)
    model.eval()
    return model, dev


def minmax(x):
    # sklearn MinMaxScaler().fit_transform on a 2-d float array, column by column; a constant column maps to 0
    x = np.asarray(x, dtype=np.float64)
    mn = x.min(axis=0)
    mx = x.max(axis=0)
    rng = mx - mn
    rng[rng == 0] = 1.0  # sklearn: constant column -> 0 (because X - min = 0)
    return (x - mn) / rng


class StepBase:
    # the unmodified step-t graph of SGNN, assembled from the cached per-step arrays SGNN uses (addr order = SGNN
    # order). t is 1-based. The per-key lists are decoded from the npz files once (NpzFile re-unpickles the whole
    # ragged object array on every key access, which is slow); StepBase instances are cached per step.
    _list_cache = {}
    _causal_lists = None
    _inst = {}

    @staticmethod
    def get(t):
        t = int(t)
        if t not in StepBase._inst:
            StepBase._inst[t] = StepBase(t)
        return StepBase._inst[t]

    def __init__(self, t):
        self.t = int(t)
        i = self.t - 1
        np_ = StepBase._np
        if StepBase._causal_lists is None:
            cz = np.load(CAUSAL_NPZ, allow_pickle=True)
            StepBase._causal_lists = {'train': list(cz['addr_features_train_list']),
                                      'test': list(cz['addr_features_test_list'])}
        # address features (237) in SGNN order, from the causal npz (train steps 1-34, test steps 35-49)
        if self.t <= 34:
            ca = StepBase._causal_lists['train'][i]
        else:
            ca = StepBase._causal_lists['test'][i - 34]
        self.addr = np.asarray(ca[:, 0], dtype=str)                 # address id per node
        self.Xaddr = np.asarray(ca[:, 2:], dtype=np.float64)        # (n_addr, 237) raw
        self.addr_pos = {a: k for k, a in enumerate(self.addr)}
        acl = np_('addr_class_np_list.npz')['addr_classes_list'][i]
        self.y = np.asarray(acl[:, 1], dtype=int)                   # 3 = unknown
        # transaction features (182) in SGNN order
        txf = np_('tx_np_list.npz')['txs_features_list'][i]
        self.txid = np.asarray(txf[:, 0], dtype=np.int64)
        self.Xtx = np.asarray(txf[:, 5:], dtype=np.float64)         # (n_tx, 182) raw
        self.tx_pos = {int(x): k for k, x in enumerate(self.txid)}
        # flow edges (already node-indexed): addrTxValue = inputs [tx, addr, hash, value, ...]; txAddrValue = outputs
        ae = np_('addr_edge_np_list.npz')
        atv = ae['addrTxValue_list'][i]
        tav = ae['txAddrValue_list'][i]
        self.in_tx = np.asarray(atv[:, 0], dtype=np.int64)          # input edge: tx node
        self.in_addr = np.asarray(atv[:, 1], dtype=np.int64)        # input edge: addr node
        self.in_val = np.asarray(atv[:, 3], dtype=np.float64)       # input value (satoshi)
        self.out_tx = np.asarray(tav[:, 0], dtype=np.int64)
        self.out_addr = np.asarray(tav[:, 1], dtype=np.int64)
        # hyperedge weight per tx (sum of input values), from the cache (float64)
        self.hyper_w = np.asarray(np_('hyperedge_np_list.npz')['hyperedge_weight_list'][i], dtype=np.float64)
        self.n_addr = len(self.addr)
        self.n_tx = len(self.txid)

    @staticmethod
    def _np(name):
        # returns {key: decoded list over 49 steps}; decoded once per file
        c = StepBase._list_cache
        if name not in c:
            z = np.load(os.path.join(NP_DIR, name), allow_pickle=True)
            c[name] = {k: list(z[k]) for k in z.files}
        return c[name]


def _edge_dicts(in_addr, in_tx, out_addr, out_tx):
    # hetero edge_index tensors (long) for the forward; forward = flow, reverse = flow_reverse
    f_at = torch.as_tensor(np.vstack((in_addr, in_tx)), dtype=torch.long)      # address-flow->transaction
    f_ta = torch.as_tensor(np.vstack((out_tx, out_addr)), dtype=torch.long)    # transaction-flow->address
    r_at = torch.as_tensor(np.vstack((out_addr, out_tx)), dtype=torch.long)    # address-flow_reverse->transaction
    r_ta = torch.as_tensor(np.vstack((in_tx, in_addr)), dtype=torch.long)      # transaction-flow_reverse->address
    return f_at, f_ta, r_at, r_ta


def build_hetero(Xaddr_scaled, Xtx_scaled, in_addr, in_tx, out_addr, out_tx, device):
    _import_sgnn()
    from torch_geometric.data import HeteroData
    d = HeteroData()
    d['address'].x = torch.as_tensor(Xaddr_scaled, dtype=torch.float32)
    d['transaction'].x = torch.as_tensor(Xtx_scaled, dtype=torch.float32)
    f_at, f_ta, r_at, r_ta = _edge_dicts(in_addr, in_tx, out_addr, out_tx)
    d['address', 'flow_reverse', 'transaction'].edge_index = r_at
    d['transaction', 'flow_reverse', 'address'].edge_index = r_ta
    d['address', 'flow', 'transaction'].edge_index = f_at
    d['transaction', 'flow', 'address'].edge_index = f_ta
    return d.to(device)


def build_hyper(n_addr, n_tx, hyper_addr, hyper_tx, hyper_w, device):
    _import_sgnn()
    from torch_geometric.data import Data
    hyperedge_index = torch.as_tensor(np.vstack((hyper_addr, hyper_tx)), dtype=torch.long)
    w = minmax(np.asarray(hyper_w, dtype=np.float64).reshape(-1, 1))
    data = Data(hyperedge_index=hyperedge_index, hyperedge_weight=torch.as_tensor(w, dtype=torch.float32))
    return data.to(device)


def score_graph(model, device, Xaddr_raw, Xtx_raw, in_addr, in_tx, out_addr, out_tx, hyper_w, n_addr=None, n_tx=None):
    # scale, build the two graphs, run the forward, return prob_illicit (softmax column 1) for every address node
    n_addr = Xaddr_raw.shape[0] if n_addr is None else n_addr
    n_tx = Xtx_raw.shape[0] if n_tx is None else n_tx
    hd = build_hetero(minmax(Xaddr_raw), minmax(Xtx_raw), in_addr, in_tx, out_addr, out_tx, device)
    # the hyperedges are exactly the input edges: an address is in hyperedge <tx> iff it is an input of tx
    yd = build_hyper(n_addr, n_tx, in_addr, in_tx, hyper_w, device)
    with torch.no_grad():
        out = model(hetero_data=hd, hyper_data=yd)
        prob = torch.softmax(out, dim=1)[:, 1].detach().cpu().numpy()
    return prob


def score_base(model, device, t):
    b = StepBase.get(t)
    return b, score_graph(model, device, b.Xaddr, b.Xtx, b.in_addr, b.in_tx, b.out_addr, b.out_tx, b.hyper_w,
                          b.n_addr, b.n_tx)


# ----------------------------------------------------------------------------------------------------------------
# Scoring a modified step-t graph. A "delta" is one attack applied to the base step-t graph of StepBase:
#   orig:       [(txId, vec182, ins{addr:sat}, outs{addr:sat}), ...]  touched original txs (node kept, edges/features
#               replaced; relabelled txs keep their own vec182)
#   new:        [(vec182, ins{addr:sat}, outs{addr:sat}), ...]        new attacker txs (tx node appended)
#   new_addrs:  [addr, ...]                                           new attacker addresses (addr node appended)
#   addr_feat:  {addr: vec237}                                        recomputed 237 features of every involved address
#               (the attacked address, new addresses, and any counterpart in a touched tx)
#   targets:    [addr, ...]                                           addresses whose score is wanted
# Several deltas can be applied together (a round) when their touched transactions (and, for an exact alone==round
# match, their involved addresses) do not overlap; apply_and_score returns one {addr: prob} dict per delta.

def apply_and_score(model, device, base, deltas):
    n_addr0, n_tx0 = base.n_addr, base.n_tx
    # assign node indices for new addresses and new txs across all deltas
    new_addr_idx = {}
    new_addr_rows = []
    rm_tx = set()
    for d in deltas:
        for a in d['new_addrs']:
            if a not in new_addr_idx:
                new_addr_idx[a] = n_addr0 + len(new_addr_idx)
                new_addr_rows.append(a)
        for (txId, _vec, _i, _o) in d['orig']:
            rm_tx.add(int(txId))

    def aidx(a):
        p = base.addr_pos.get(a)
        return p if p is not None else new_addr_idx[a]

    n_addr = n_addr0 + len(new_addr_idx)
    # address features
    Xaddr = np.empty((n_addr, N_FEAT), dtype=np.float64)
    Xaddr[:n_addr0] = base.Xaddr
    for d in deltas:
        for a, vec in d['addr_feat'].items():
            Xaddr[aidx(a)] = vec
    # transaction features and new tx nodes
    extra_tx_vecs = []
    new_tx_node = {}   # id(delta-tx tuple) not needed; we assign sequentially while building edges
    # base tx features, override touched originals
    Xtx = np.empty((n_tx0 + sum(len(d['new']) for d in deltas), N_TXMEAN), dtype=np.float64)
    Xtx[:n_tx0] = base.Xtx
    for d in deltas:
        for (txId, vec, _i, _o) in d['orig']:
            Xtx[base.tx_pos[int(txId)]] = vec
    # weights per tx node (hyperedge weight = sum of input values); start from base
    hyper_w = np.empty(Xtx.shape[0], dtype=np.float64)
    hyper_w[:n_tx0] = base.hyper_w
    # edges: drop base edges of touched original txs, then add final edges
    keep_in = ~np.isin(base.in_tx, list(rm_tx)) if rm_tx else np.ones(len(base.in_tx), dtype=bool)
    keep_out = ~np.isin(base.out_tx, list(rm_tx)) if rm_tx else np.ones(len(base.out_tx), dtype=bool)
    in_addr = [base.in_addr[keep_in]]
    in_tx = [base.in_tx[keep_in]]
    out_addr = [base.out_addr[keep_out]]
    out_tx = [base.out_tx[keep_out]]
    nxt = n_tx0
    for d in deltas:
        for (txId, _vec, ins, outs) in d['orig']:
            node = base.tx_pos[int(txId)]
            hyper_w[node] = sum(ins.values())
            if ins:
                in_addr.append(np.fromiter((aidx(a) for a in ins), dtype=np.int64, count=len(ins)))
                in_tx.append(np.full(len(ins), node, dtype=np.int64))
            if outs:
                out_addr.append(np.fromiter((aidx(a) for a in outs), dtype=np.int64, count=len(outs)))
                out_tx.append(np.full(len(outs), node, dtype=np.int64))
        for (vec, ins, outs) in d['new']:
            node = nxt
            nxt += 1
            extra_tx_vecs.append(vec)
            hyper_w[node] = sum(ins.values())
            if ins:
                in_addr.append(np.fromiter((aidx(a) for a in ins), dtype=np.int64, count=len(ins)))
                in_tx.append(np.full(len(ins), node, dtype=np.int64))
            if outs:
                out_addr.append(np.fromiter((aidx(a) for a in outs), dtype=np.int64, count=len(outs)))
                out_tx.append(np.full(len(outs), node, dtype=np.int64))
    if extra_tx_vecs:
        Xtx[n_tx0:] = np.asarray(extra_tx_vecs, dtype=np.float64)
    in_addr = np.concatenate(in_addr) if len(in_addr) else np.zeros(0, np.int64)
    in_tx = np.concatenate(in_tx) if len(in_tx) else np.zeros(0, np.int64)
    out_addr = np.concatenate(out_addr) if len(out_addr) else np.zeros(0, np.int64)
    out_tx = np.concatenate(out_tx) if len(out_tx) else np.zeros(0, np.int64)
    prob = score_graph(model, device, Xaddr, Xtx, in_addr, in_tx, out_addr, out_tx, hyper_w, n_addr, Xtx.shape[0])
    return [{a: float(prob[aidx(a)]) for a in d['targets']} for d in deltas]

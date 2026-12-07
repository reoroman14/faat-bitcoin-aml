# -*- coding: utf-8 -*-
# The local edge table of one attack, kept per transaction so that operations can copy and change it cheaply.
#
# An AttackState holds, for the attacked address a and step t, every transaction of T(a) with time step <= t (all of
# their edges, also those of other addresses) plus the attacker's new transactions. A transaction (Tx) is
#   ins   {address: satoshi spent by that address}       (direction 'in' edges)
#   outs  {address: satoshi received by that address}    (direction 'out' edges)
#   other satoshi of outputs outside Elliptic++ (tx_out_other; 0 for all but 21 transactions)
#   block, step, kind ('orig' or 'new'), changed (an original transaction whose shape, a value or the fee changed)
# fee = sum(ins) - sum(outs) - other. Shape = (len(ins), len(outs)).
# to_frame() turns a state into the edge-table format of src\features\raw_edges.py (value_btc = satoshi / 1e8).
# Operations never modify a Tx in place: AttackState.copy() is shallow and mutable_tx() copies a Tx before a change
# (copy on write), so the original state stays intact and can be compared with by the feasibility checker.
import numpy as np
import pandas as pd

SAT = 100_000_000
NEW_TX_BASE = 10_000_000_000


class Tx:
    __slots__ = ('txId', 'block', 'step', 'ins', 'outs', 'other', 'kind', 'changed')

    def __init__(self, txId, block, step, ins, outs, other=0, kind='orig', changed=False):
        self.txId, self.block, self.step = int(txId), int(block), int(step)
        self.ins, self.outs, self.other = dict(ins), dict(outs), int(other)
        self.kind, self.changed = kind, changed

    def copy(self):
        return Tx(self.txId, self.block, self.step, self.ins, self.outs, self.other, self.kind, self.changed)

    @property
    def in_sat(self):
        return sum(self.ins.values())

    @property
    def out_sat(self):
        return sum(self.outs.values()) + self.other

    @property
    def fee(self):
        return self.in_sat - self.out_sat

    @property
    def shape(self):
        return len(self.ins), len(self.outs)

    def same_as(self, o):
        return (self.block == o.block and self.step == o.step and self.ins == o.ins and self.outs == o.outs
                and self.other == o.other)


class AttackState:
    def __init__(self, a, t, txs, block_range, pair_order):
        self.a, self.t = a, int(t)
        self.txs = txs                       # {txId: Tx}
        self.block_range = block_range       # (first block, last block) of step t
        self.pair_order = pair_order         # {txId: SGNN order} of a's original (a, tx) pairs
        self.new_addresses = []
        self.n_addr_created = 0              # counter for new address names (an address removed by A2 is not reused)
        self.new_txs = []
        self.n_new_tx = 0
        self.extra_fee = 0                   # satoshi; total fee change over all transactions (new + changed)
        self.ops = []                        # list of dicts describing the applied operations

    @property
    def attackers(self):
        return [self.a] + self.new_addresses

    def copy(self):
        s = AttackState.__new__(AttackState)
        s.a, s.t, s.block_range, s.pair_order = self.a, self.t, self.block_range, self.pair_order
        s.txs = dict(self.txs)
        s.new_addresses = list(self.new_addresses)
        s.n_addr_created = self.n_addr_created
        s.new_txs = list(self.new_txs)
        s.n_new_tx, s.extra_fee = self.n_new_tx, self.extra_fee
        s.ops = list(self.ops)
        return s

    def mutable_tx(self, txId):
        tx = self.txs[txId].copy()
        self.txs[txId] = tx
        return tx

    def new_address(self):
        self.n_addr_created += 1
        name = f'atk_{self.t}_{self.a}_n{self.n_addr_created}'
        self.new_addresses.append(name)
        return name

    def add_tx(self, block, ins, outs):
        txId = NEW_TX_BASE + len(self.new_txs) + 1
        self.txs[txId] = Tx(txId, block, self.t, ins, outs, 0, kind='new')
        self.new_txs.append(txId)
        self.n_new_tx += 1
        return txId

    def step_txs(self, address=None):
        # transactions of step t (optionally only those with `address` as input or output)
        return [tx for tx in self.txs.values()
                if tx.step == self.t and (address is None or address in tx.ins or address in tx.outs)]

    def to_frame(self):
        # edge table (src\features\raw_edges.py format; per-transaction fields computed from the satoshi values)
        rec = []
        for tx in self.txs.values():
            tin, fee = tx.in_sat, tx.fee
            nin, nout = tx.shape
            for d, side in (('in', tx.ins), ('out', tx.outs)):
                for addr, v in side.items():
                    rec.append((addr, tx.txId, d, v, tx.block, tx.step, tin, tin - fee, fee, nin, nout, tx.other))
        f = pd.DataFrame(rec, columns=['address', 'txId', 'direction', 'value_sat', 'block_number', 'time_step',
                                       'tx_in_sat', 'tx_out_sat', 'tx_fee_sat', 'tx_n_in', 'tx_n_out', 'tx_out_other_sat'])
        for c in ('value', 'tx_in', 'tx_out', 'tx_fee', 'tx_out_other'):
            f[c + '_btc'] = f[c + '_sat'].values / SAT
        return f


_FRAME_CACHE = {}
FRAME_COLUMNS = ['address', 'txId', 'direction', 'value_btc', 'block_number', 'time_step', 'tx_fee_btc', 'tx_in_btc']


def clear_frame_cache():
    _FRAME_CACHE.clear()


def _tx_rows_for(tx, targets):
    # edge rows of tx that the builder needs for the addresses in `targets`: all edges of the targets; the other
    # outputs if a target is an input; the other inputs if a target is an output. Pairs (input, output) between two
    # non-targets are never counted for a target, so dropping them leaves every feature of every target unchanged.
    in_t = [k for k in tx.ins if k in targets]
    out_t = [k for k in tx.outs if k in targets]
    if not in_t and not out_t:
        return []
    key = (id(tx), tuple(in_t), tuple(out_t))
    hit = _FRAME_CACHE.get(key)
    if hit is not None and hit[0] is tx:
        return hit[1]
    tin, fee = tx.in_sat / SAT, tx.fee / SAT
    rows = []
    for k, v in tx.ins.items():
        if k in targets or out_t:
            rows.append((k, tx.txId, 'in', v / SAT, tx.block, tx.step, fee, tin))
    for k, v in tx.outs.items():
        if k in targets or in_t:
            rows.append((k, tx.txId, 'out', v / SAT, tx.block, tx.step, fee, tin))
    _FRAME_CACHE[key] = (tx, rows)
    return rows


def frame_for(state, targets):
    # pruned edge table (columns FRAME_COLUMNS) with everything the builder needs for the addresses `targets`
    targets = set(targets)
    rec = []
    for tx in state.txs.values():
        if tx.step <= state.t:
            rec.extend(_tx_rows_for(tx, targets))
    return rec


def state_from_edges(edges, rows, a, t, block_range, pair_order):
    # build an AttackState from the edge-table rows `rows` (positions into `edges`) = all edges of the transactions
    # of T(a) with step <= t. `edges` needs value_sat, txId, address, direction, block_number, time_step and
    # tx_out_other_btc.
    sub = edges.iloc[rows]
    txs = {}
    for txId, g in sub.groupby('txId', sort=True):
        # the edge table has one row per (address, transaction, direction)
        assert not g.duplicated(['address', 'direction']).any(), f'duplicate edge in tx {txId}'
        ins =dict(zip(g.loc[g['direction'] == 'in', 'address'], g.loc[g['direction'] == 'in', 'value_sat'].astype(np.int64)))
        outs = dict(zip(g.loc[g['direction'] == 'out', 'address'], g.loc[g['direction'] == 'out', 'value_sat'].astype(np.int64)))
        other = int(round(float(g['tx_out_other_btc'].iloc[0]) * SAT))
        txs[int(txId)] = Tx(txId, g['block_number'].iloc[0], g['time_step'].iloc[0],
                            {k: int(v) for k, v in ins.items()}, {k: int(v) for k, v in outs.items()}, other)
    return AttackState(a, t, txs, block_range, pair_order)

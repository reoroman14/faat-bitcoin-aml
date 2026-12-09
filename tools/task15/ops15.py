# -*- coding: utf-8 -*-
# Task 15, part 4: the second extension of the operations A1-A6: values outside both the task-5 grid and the task-14 grid, and
# candidates_ext2() = the task-14 generator (all task-5 and task-14 values, unchanged, first) + these values. Every result still has to
# pass src\attack\feasibility.check with the same K and B. Added operations carry 'ext' (which value is new) and 'gen': 2.
# The functions marked COPY are copies of tools\task14\ops14.py with the change stated. Values: reports\task_15_changes.md.
import os
import pickle
import sys

sys.path.insert(0, r"D:BitcoinAML_SGNN	ools	ask15")
import t15  # noqa: E402,F401

from attack import operations as O
from attack.operations import DUST_SAT, _cost
from ops14 import FeeAlt, a4_parts, candidates_ext, parts_of
from ops14 import apply_op as apply_op14
from t15 import STORE

A2_M = (12, 16, 20)                                     # equal parts
A2_RATIOS = ((60, 40), (95, 5), (50, 30, 15, 5))        # percent, the first part takes the remainder
A4_AMOUNTS = (50_000, 500_000, 5_000_000)               # satoshi: 0.0005, 0.005, 0.05 BTC
A4_M = (4, 6, 10)                                       # new addresses (0.001 and 0.01 BTC each, as in task 14)
A4_BLOCK_AMOUNTS = (50_000, 5_000_000)                  # at 1/8, 3/8, 5/8 and 7/8 of the step
FEE_PCT = ('p25', 'p75')                                # A1, A3: fee of the hop; A5: fee level
FILE = os.path.join(STORE, 'fees_quartiles.pkl')
_Q = []


def build_quartiles():
    # the fee table of task 5 (src\attack\market: same shapes, same rules) with p25 and p75 in the columns p10_sat and p90_sat
    import numpy as np
    import pandas as pd
    from attack.data import load_edges
    from attack.market import FeeTable, tx_table
    if os.path.exists(FILE):
        raise SystemExit(f'refusing to run: {FILE} exists')
    rows = []
    for (s, i, o), g in tx_table(load_edges()).groupby(['time_step', 'n_in', 'n_out']):
        p = np.ceil(np.percentile(g['fee_sat'].values.astype(np.float64), [25, 50, 75])).astype(np.int64)
        rows.append((s, i, o, len(g), p[0], p[1], p[2]))
    t = pd.DataFrame(rows, columns=['time_step', 'n_in', 'n_out', 'n_txs', 'p10_sat', 'median_sat', 'p90_sat'])
    with open(FILE, 'wb') as f:
        pickle.dump(FeeTable(t), f, protocol=5)
    print('quartile fee table:', len(t), 'shapes')


def quartiles():
    if not _Q:
        with open(FILE, 'rb') as f:
            _Q.append(pickle.load(f))
    return _Q[0]


def fee_alt(pct):
    return FeeAlt(quartiles(), {'p25': 'p10', 'p75': 'p90'}[pct])


def a2_parts2(state, fees, txId, out_addr, ratios):
    # COPY of ops14.a2_parts: up to 20 parts instead of 10
    a, t = state.a, state.t
    z = state.txs.get(txId)
    if z is None or z.step != t or a not in z.ins or out_addr not in z.outs or out_addr not in state.attackers:
        return None
    m = ratios if isinstance(ratios, int) else len(ratios)
    if m < 2 or m > 20:
        return None
    w = z.outs[out_addr]
    if isinstance(ratios, int):
        parts = [w // m] * m
        parts[0] += w - sum(parts)
    else:
        parts = parts_of(w, ratios)
    if min(parts) < DUST_SAT:
        return None
    q = None
    if out_addr != a:
        spenders = [tx for tx in state.txs.values() if tx.step == t and out_addr in tx.ins]
        if len(spenders) > 1:
            return None
        if spenders:
            q = spenders[0]
            if q.ins[out_addr] != w or any(out_addr in tx.outs for tx in state.txs.values()
                                           if tx.step == t and tx.txId not in (z.txId,)):
                return None
    s = state.copy()
    news = [s.new_address() for _ in range(m)]
    nin, nout = z.shape
    dfee_z = max(z.fee, fees.median(t, nin, nout - 1 + m)) - z.fee
    dfee_q = 0
    if q is not None:
        qin, qout = q.shape
        dfee_q = max(q.fee, fees.median(t, qin - 1 + m, qout)) - q.fee
    z2 = s.mutable_tx(txId)
    del z2.outs[out_addr]
    for n, p in zip(news, parts):
        z2.outs[n] = p
    z2.outs[news[0]] += dfee_q
    z2.ins[a] += dfee_z + dfee_q
    if z2.kind == 'orig':
        z2.changed = True
    if q is not None:
        q2 = s.mutable_tx(q.txId)
        del q2.ins[out_addr]
        for n, p in zip(news, parts):
            q2.ins[n] = p
        q2.ins[news[0]] += dfee_q
        if q2.kind == 'orig':
            q2.changed = True
    s.extra_fee += dfee_z + dfee_q
    if out_addr != a and not any(out_addr in tx.ins or out_addr in tx.outs for tx in s.txs.values()):
        s.new_addresses.remove(out_addr)
    s.ops.append({'op': 'A2', 'tx': txId, 'output': out_addr, 'm': m, 'ratios': ratios if isinstance(ratios, int) else list(ratios),
                  'spender': None if q is None else q.txId, 'new_addr': news, 'fee_sat': dfee_z + dfee_q})
    return s, _cost(0, dfee_z + dfee_q, news)


def a5_quartile(state, txId, pct):
    # COPY of ops14.a5_between: the fee goes to p25 or p75 of the real transactions of the same step and shape
    a, t = state.a, state.t
    z = state.txs.get(txId)
    if z is None or z.step != t or a not in z.ins:
        return None
    own = [k for k in z.outs if k in state.attackers]
    if not own:
        return None
    q = quartiles().lookup(t, *z.shape)
    d = q[{'p25': 0, 'p75': 2}[pct]] - z.fee
    if d == 0:
        return None
    o = max(own, key=lambda k: (z.outs[k], k))
    if z.outs[o] - d < DUST_SAT:
        return None
    s = state.copy()
    z2 = s.mutable_tx(txId)
    z2.outs[o] -= d
    if z2.kind == 'orig':
        z2.changed = True
    s.extra_fee += d
    s.ops.append({'op': 'A5', 'tx': txId, 'percentile': pct, 'output': o, 'fee_sat': d})
    return s, _cost(0, d, [])


def candidates_ext2(s, fees):
    out = list(candidates_ext(s, fees))
    a, t = s.a, s.t
    att = set(s.attackers)
    lo, hi = s.block_range
    step = [tx for tx in s.txs.values() if tx.step == t]

    def add(name, ext, res, **more):
        if res is not None:
            st = res[0]
            st.ops[-1].update({'ext': ext, 'gen': 2, **more})
            out.append((name, {'ext': ext, 'gen': 2}, st))

    recv = sorted([tx for tx in step if tx.kind == 'orig' and a in tx.outs and a not in tx.ins], key=lambda tx: (-tx.outs[a], tx.txId))
    spend = sorted([tx for tx in step if tx.kind == 'orig' and a in tx.ins], key=lambda tx: (-tx.ins[a], tx.txId))
    for fn, txs in ((O.a1_receive_hop, recv), (O.a1_spend_hop, spend)):
        for tx in txs[:3]:
            for p in FEE_PCT:
                add('A1', 'fee', fn(s, fee_alt(p), tx.txId), fee_pct=p)
    with_own, more = [], []
    for tx in step:
        if a in tx.ins:
            own = sorted((k for k in tx.outs if k in att), key=lambda k: (tx.outs[k], k), reverse=True)
            if own:
                with_own.append((tx, own[0]))
                more += [(tx, o) for o in dict.fromkeys((own[-1], own[len(own) // 2])) if o != own[0]]
    with_own.sort(key=lambda p: (-p[0].outs[p[1]], p[0].txId))
    for tx, o in with_own[:3]:
        for m in A2_M:
            add('A2', 'm', a2_parts2(s, fees, tx.txId, o, m))
        for r in A2_RATIOS:
            add('A2', 'ratio', a2_parts2(s, fees, tx.txId, o, r))
    for tx, o in with_own[3:6] + more[:6]:
        add('A2', 'output+m', a2_parts2(s, fees, tx.txId, o, A2_M[0]))
        add('A2', 'output+ratio', a2_parts2(s, fees, tx.txId, o, A2_RATIOS[0]))
    pays = sorted([(tx, c) for tx in spend for c in tx.outs if c not in att], key=lambda p: (-p[0].outs[p[1]], p[0].txId, p[1]))
    for tx, c in pays[:3]:
        for p in FEE_PCT:
            add('A3', 'fee', O.a3_hop(s, fee_alt(p), tx.txId, c), fee_pct=p)
    a_blocks = [tx.block for tx in step if tx.kind == 'orig' and (a in tx.ins or a in tx.outs)] or [lo]
    b_first, b_last = min(a_blocks), max(a_blocks)
    for v in A4_AMOUNTS:
        for b in dict.fromkeys((b_first, b_last)):
            add('A4', 'amount', O.a4_decoy(s, fees, v, 1, b))
    for m in A4_M:
        for v in (100_000, 1_000_000):
            add('A4', 'm', a4_parts(s, fees, [v] * m, b_first))
    old = {lo, lo + (hi - lo) // 4, (lo + hi) // 2, lo + 3 * (hi - lo) // 4, hi, b_first, b_last}
    for b in dict.fromkeys(lo + k * (hi - lo) // 8 for k in (1, 3, 5, 7)):
        if b not in old:
            for v in A4_BLOCK_AMOUNTS:
                add('A4', 'block', O.a4_decoy(s, fees, v, 1, b))
    for tx, o in with_own[:3]:
        for p in FEE_PCT:
            add('A5', 'fee', a5_quartile(s, tx.txId, p))
    grid = {lo, (lo + hi) // 2, hi}
    for txId in s.new_txs[::-1][3:10]:      # task 14 used every block for the 3 newest only
        for b in range(lo, hi + 1):
            if b not in grid:
                add('A6', 'block', O.a6_move(s, fees, txId, b))
    return out


def apply_op(s, fees, op):
    # one saved operation (any generation) applied to a state; raises if it does not apply
    if op.get('gen') != 2:
        return apply_op14(s, fees, op)
    k = op['op']
    f = fee_alt(op['fee_pct']) if op.get('fee_pct') else fees
    if k == 'A1':
        r = (O.a1_receive_hop if op['variant'] == 'receive' else O.a1_spend_hop)(s, f, op['tx'])
    elif k == 'A2':
        r = a2_parts2(s, f, op['tx'], op['output'], op['ratios'])
    elif k == 'A3':
        r = O.a3_hop(s, f, op['tx'], op['counterpart'])
    elif k == 'A4':
        r = a4_parts(s, f, op['amounts'], op['block']) if 'amounts' in op else O.a4_decoy(s, f, op['amount_sat'], op['m'], op['block'])
    elif k == 'A5':
        r = a5_quartile(s, op['tx'], op['percentile'])
    elif k == 'A6':
        r = O.a6_move(s, f, op['tx'], op['to_block'])
    else:
        raise ValueError(k)
    if r is None:
        raise ValueError(f'operation does not apply: {op}')
    n = r[0].ops[-1]
    assert n['fee_sat'] == op['fee_sat'] and n.get('new_addr') == op.get('new_addr') and n.get('new_tx') == op.get('new_tx'), (n, op)
    return r[0]


if __name__ == '__main__':
    build_quartiles()

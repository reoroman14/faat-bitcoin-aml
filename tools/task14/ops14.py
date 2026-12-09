# -*- coding: utf-8 -*-
# Task 14: the operations A1-A6 with parameter values outside the task-5 grid, the extended candidate generator, and apply_op()
# (one saved operation applied to a state; replay check). src\attack is imported unchanged; every result still has to pass
# src\attack\feasibility.check with the same K and B. The functions marked COPY are copies of src\attack\operations with the
# change stated; every added value is listed in reports\task_14_changes.md.
from attack import operations as O
from attack.operations import DUST_SAT, _cost
from attack.search import candidates

# ---- values that the task-5 grid does not have
A2_M = (5, 6, 8, 10)                                                         # equal parts
A2_RATIOS = ((90, 10), (75, 25), (99, 1), (70, 20, 10), (40, 30, 20, 10))    # percent, the first part takes the remainder
A4_AMOUNTS = (30_000, 300_000, 3_000_000, 10_000_000, 100_000_000)           # satoshi, plus the largest step-t amount of a
A4_M = (3, 5, 8)
A4_BLOCK_AMOUNTS = (100_000, 10_000_000)
FEE_PCT = ('p10', 'p90')                                                     # A1, A3: fee of the hop; A2: fee of the new shape
A5_LEVELS = ('p10-p50', 'p50-p90')                                           # half way between two percentiles of the fee table


class FeeAlt:
    # the fee table with another percentile in place of the median (the operations ask for .median)
    def __init__(self, fees, pct):
        self.fees, self.k = fees, {'p10': 0, 'p50': 1, 'p90': 2}[pct]

    def lookup(self, *a):
        return self.fees.lookup(*a)

    def median(self, *a):
        return self.fees.lookup(*a)[self.k]


def parts_of(w, ratios):
    p = [w * r // 100 for r in ratios]
    p[0] += w - sum(p)
    return p


def a2_parts(state, fees, txId, out_addr, ratios):
    # COPY of a2_split: the parts follow `ratios` (percent) or are equal (an integer m); 2 to 10 parts instead of 2 to 4
    a, t = state.a, state.t
    z = state.txs.get(txId)
    if z is None or z.step != t or a not in z.ins or out_addr not in z.outs or out_addr not in state.attackers:
        return None
    m = ratios if isinstance(ratios, int) else len(ratios)
    if m < 2 or m > 10:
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


def a4_parts(state, fees, amounts, block):
    # COPY of a4_decoy: one amount per new address (they may differ), 1 to 10 addresses instead of 1 or 2
    a, t = state.a, state.t
    lo, hi = state.block_range
    m = len(amounts)
    if min(amounts) < DUST_SAT or not 1 <= m <= 10 or not lo <= block <= hi:
        return None
    f1 = fees.median(t, 1, m)
    f2 = fees.median(t, m, 1)
    tot = sum(amounts)
    if tot - f2 < DUST_SAT:
        return None
    s = state.copy()
    news = [s.new_address() for _ in range(m)]
    y1 = s.add_tx(block, {a: tot + f1}, dict(zip(news, amounts)))
    y2 = s.add_tx(block, dict(zip(news, amounts)), {a: tot - f2})
    s.extra_fee += f1 + f2
    s.ops.append({'op': 'A4', 'amounts': list(amounts), 'm': m, 'block': block, 'new_tx': [y1, y2], 'new_addr': news,
                  'fee_sat': f1 + f2})
    return s, _cost(2, f1 + f2, news)


def a5_between(state, fees, txId, level):
    # COPY of a5_fee: the fee goes half way between two percentiles of the fee table, so it stays inside p10..p90
    a, t = state.a, state.t
    z = state.txs.get(txId)
    if z is None or z.step != t or a not in z.ins:
        return None
    own = [k for k in z.outs if k in state.attackers]
    if not own:
        return None
    p10, p50, p90, _, _ = fees.lookup(t, *z.shape)
    target = {'p10-p50': (p10 + p50) // 2, 'p50-p90': (p50 + p90) // 2}[level]
    d = target - z.fee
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
    s.ops.append({'op': 'A5', 'tx': txId, 'percentile': level, 'output': o, 'fee_sat': d})
    return s, _cost(0, d, [])


def candidates_ext(s, fees):
    # the task-5 candidates (unchanged, first) and the candidates with values outside the task-5 grid; format of
    # src\attack\search.candidates. Every added operation has a key 'ext' in its record (which value is new).
    out = list(candidates(s, fees))
    a, t = s.a, s.t
    att = set(s.attackers)
    lo, hi = s.block_range
    step = [tx for tx in s.txs.values() if tx.step == t]
    alt = {p: FeeAlt(fees, p) for p in FEE_PCT}

    def add(name, ext, res, **more):
        if res is not None:
            st = res[0]
            st.ops[-1].update({'ext': ext, **more})
            out.append((name, {'ext': ext}, st))

    recv = sorted([tx for tx in step if tx.kind == 'orig' and a in tx.outs and a not in tx.ins],
                  key=lambda tx: (-tx.outs[a], tx.txId))
    spend = sorted([tx for tx in step if tx.kind == 'orig' and a in tx.ins], key=lambda tx: (-tx.ins[a], tx.txId))
    for fn, txs in ((O.a1_receive_hop, recv), (O.a1_spend_hop, spend)):
        for tx in txs[3:6]:
            add('A1', 'rank', fn(s, fees, tx.txId))
        for tx in txs[:3]:
            for p in FEE_PCT:
                add('A1', 'fee', fn(s, alt[p], tx.txId), fee_pct=p)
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
            add('A2', 'm', a2_parts(s, fees, tx.txId, o, m))
        for r in A2_RATIOS:
            add('A2', 'ratio', a2_parts(s, fees, tx.txId, o, r))
        for m in (2, 3, 4):
            add('A2', 'fee', O.a2_split(s, alt['p90'], tx.txId, o, m), fee_pct='p90')
    for tx, o in with_own[3:6] + more[:6]:
        for m in (2, 4):
            add('A2', 'output', O.a2_split(s, fees, tx.txId, o, m))
        add('A2', 'output+m', a2_parts(s, fees, tx.txId, o, 8))
    pays = sorted([(tx, c) for tx in spend for c in tx.outs if c not in att],
                  key=lambda p: (-p[0].outs[p[1]], p[0].txId, p[1]))
    for tx, c in pays[3:6]:
        add('A3', 'rank', O.a3_hop(s, fees, tx.txId, c))
    for tx, c in pays[:3]:
        for p in FEE_PCT:
            add('A3', 'fee', O.a3_hop(s, alt[p], tx.txId, c), fee_pct=p)
    a_blocks = [tx.block for tx in step if tx.kind == 'orig' and (a in tx.ins or a in tx.outs)] or [lo]
    b_first, b_last = min(a_blocks), max(a_blocks)
    big = max([max(tx.ins.get(a, 0), tx.outs.get(a, 0)) for tx in step] or [0])
    for v in A4_AMOUNTS + ((big,) if big >= 10_000 and big not in A4_AMOUNTS else ()):
        for b in dict.fromkeys((b_first, b_last)):
            add('A4', 'amount', O.a4_decoy(s, fees, v, 1, b))
    for m in A4_M:
        for v in (100_000, 1_000_000):
            add('A4', 'm', a4_parts(s, fees, [v] * m, b_first))
    for b in dict.fromkeys((lo, lo + (hi - lo) // 4, (lo + hi) // 2, lo + 3 * (hi - lo) // 4, hi)):
        if b not in (b_first, b_last):
            for v in A4_BLOCK_AMOUNTS:
                add('A4', 'block', O.a4_decoy(s, fees, v, 1, b))
    for v in (100_000, 1_000_000):
        add('A4', 'ratio', a4_parts(s, fees, parts_of(2 * v, (90, 10)), b_first))
    for tx, o in with_own[:3]:
        for lv in A5_LEVELS:
            add('A5', 'fee', a5_between(s, fees, tx.txId, lv))
    grid = {lo, (lo + hi) // 2, hi}
    for txId in s.new_txs[::-1][:3]:
        for b in range(lo, hi + 1):
            if b not in grid:
                add('A6', 'block', O.a6_move(s, fees, txId, b))
    return out


def apply_op(s, fees, op):
    # one saved operation applied to a state; raises if it does not apply
    f = FeeAlt(fees, op['fee_pct']) if op.get('fee_pct') else fees
    k = op['op']
    if k == 'A1':
        r = (O.a1_receive_hop if op['variant'] == 'receive' else O.a1_spend_hop)(s, f, op['tx'])
    elif k == 'A2':
        if 'ratios' in op:
            r = a2_parts(s, f, op['tx'], op['output'], op['ratios'])
        else:
            r = O.a2_split(s, f, op['tx'], op['output'], op['m'])
    elif k == 'A3':
        r = O.a3_hop(s, f, op['tx'], op['counterpart'])
    elif k == 'A4':
        if 'amounts' in op:
            r = a4_parts(s, f, op['amounts'], op['block'])
        else:
            r = O.a4_decoy(s, f, op['amount_sat'], op['m'], op['block'])
    elif k == 'A5':
        r = (a5_between if op['percentile'] in A5_LEVELS else O.a5_fee)(s, f, op['tx'], op['percentile'])
    elif k == 'A6':
        r = O.a6_move(s, f, op['tx'], op['to_block'])
    else:
        raise ValueError(k)
    if r is None:
        raise ValueError(f'operation does not apply: {op}')
    n = r[0].ops[-1]
    assert n['fee_sat'] == op['fee_sat'] and n.get('new_addr') == op.get('new_addr') and n.get('new_tx') == op.get('new_tx'), (n, op)
    return r[0]

# -*- coding: utf-8 -*-
# The attack operations A1-A6. Each takes the attack's local edge table (an AttackState, src\attack\state.py: the
# edge table of T(a) up to step t kept per transaction, see AttackState.to_frame()) and returns
# (modified AttackState, cost) or None if the operation does not apply. The input state is never changed.
# cost = {'new_txs': number of new transactions, 'extra_fee_sat': fee change in satoshi (may be negative only for A5),
#         'new_addresses': list of new attacker addresses}.
# Amounts are integer satoshi. Fees come from the fee table (src\attack\market.FeeTable, median of real transactions
# of the same step and shape). New transactions get a new txId, time step t and a block inside step t's range
# (the block of the transaction they hop from or a chosen block of a; A6 moves them). An operation only checks what
# it needs to construct a well-formed change (dust, positive amounts); every result is checked afterwards by
# src\attack\feasibility.check (value preservation, balances, funding, blocks, budget).
#
# Ownership: the attacker controls a and every new address he creates (state.attackers). Other output addresses of
# a's transactions (for example the second output of a 1-input-2-output payment) are treated as other parties,
# because their owner is not known.
#
#   A1 fresh-address hopping
#     A1 receive (a1_receive_hop, tx x): in a step-t transaction x where a receives v and is not an input (a payment
#       from another party), a gives the payer a new address n instead: x's output a -> n with the same value (x is
#       otherwise unchanged, so its transaction features stay). New tx y: n -> a, value v - fee(1x1).
#     A1 spend (a1_spend_hop, tx z): in a step-t transaction z where a spends u, a first moves u to a new address n:
#       new tx y: a -> n (a pays u + fee(1x1)); z's input a -> n with the same value u (z otherwise unchanged).
#   A2 output splitting (a2_split, tx z, output o, m in 2..4): in a step-t transaction z where a is an input, the
#       output of value w to an attacker address o is replaced by m outputs to new addresses with the same total w
#       (equal parts, the remainder on the first). z's fee becomes max(old fee, median fee of its new shape) and a
#       pays the difference through a larger input. If o is a hop address that is spent in exactly one later step-t
#       transaction q (o != a), q's input o is replaced by the m new addresses (same total); q's fee becomes
#       max(old fee, median of its new shape) and that difference is also paid by a (through z, then the first new
#       address); o then has no transaction left and is no longer an attacker address. If o = a, a's change simply
#       goes to the new addresses.
#   A3 hop insertion (a3_hop, tx z, counterpart c): in a step-t transaction z where a pays w to another party c, the
#       output goes to a new attacker address h instead (value w + fee(1x1), a pays the extra through a larger
#       input), and a new tx y: h -> c pays exactly w. c receives the same amount in step t.
#   A4 decoy self-transactions (a4_decoy, amount v, m in {1, 2}, block): new tx y1: a -> m new addresses (v each,
#       a pays m*v + fee(1xm)); new tx y2: the m addresses -> a (a receives m*v - fee(mx1)). Two new transactions.
#   A5 fee adjustment (a5_fee, tx z, percentile p in {p10, p50, p90}): for a step-t transaction z where a is an
#       input and an attacker address receives an output (change), the fee is set to the p-th percentile of the fees
#       of same-shape transactions of step t (so it stays within p10..p90); the difference comes from (goes to) the
#       largest attacker output.
#   A6 temporal spreading (a6_move, new tx y, block b): a new transaction of the attacker is moved to block b inside
#       step t's block range (first, middle or last block of the step). Never outside step t.
DUST_SAT = 546
OP_NAMES = ('A1', 'A2', 'A3', 'A4', 'A5', 'A6')


def _cost(new_txs=0, fee=0, new_addresses=()):
    return {'new_txs': int(new_txs), 'extra_fee_sat': int(fee), 'new_addresses': list(new_addresses)}


def a1_receive_hop(state, fees, txId):
    a, t = state.a, state.t
    x = state.txs.get(txId)
    if x is None or x.kind != 'orig' or x.step != t or a not in x.outs or a in x.ins:
        return None
    v = x.outs[a]
    f = fees.median(t, 1, 1)
    if v - f < DUST_SAT:
        return None
    s = state.copy()
    n = s.new_address()
    x2 = s.mutable_tx(txId)
    x2.outs = {(n if k == a else k): val for k, val in x2.outs.items()}
    y = s.add_tx(x2.block, {n: v}, {a: v - f})
    s.extra_fee += f
    s.ops.append({'op': 'A1', 'variant': 'receive', 'tx': txId, 'new_tx': [y], 'new_addr': [n], 'fee_sat': f})
    return s, _cost(1, f, [n])


def a1_spend_hop(state, fees, txId):
    a, t = state.a, state.t
    z = state.txs.get(txId)
    if z is None or z.kind != 'orig' or z.step != t or a not in z.ins:
        return None
    u = z.ins[a]
    f = fees.median(t, 1, 1)
    s = state.copy()
    n = s.new_address()
    z2 = s.mutable_tx(txId)
    z2.ins = {(n if k == a else k): val for k, val in z2.ins.items()}
    y = s.add_tx(z2.block, {a: u + f}, {n: u})
    s.extra_fee += f
    s.ops.append({'op': 'A1', 'variant': 'spend', 'tx': txId, 'new_tx': [y], 'new_addr': [n], 'fee_sat': f})
    return s, _cost(1, f, [n])


def a2_split(state, fees, txId, out_addr, m):
    a, t = state.a, state.t
    z = state.txs.get(txId)
    if z is None or z.step != t or a not in z.ins or out_addr not in z.outs or out_addr not in state.attackers:
        return None
    if m < 2 or m > 4:
        return None
    w = z.outs[out_addr]
    if w // m < DUST_SAT:
        return None
    # the later transaction that spends o (only for a hop address o != a spent in exactly one step-t transaction)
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
    parts = [w // m] * m
    parts[0] += w - sum(parts)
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
    # a hop address whose coins were split away no longer exists: it is no longer an attacker address to be scored
    if out_addr != a and not any(out_addr in tx.ins or out_addr in tx.outs for tx in s.txs.values()):
        s.new_addresses.remove(out_addr)
    s.ops.append({'op': 'A2', 'tx': txId, 'output': out_addr, 'm': m, 'spender': None if q is None else q.txId,
                  'new_addr': news, 'fee_sat': dfee_z + dfee_q})
    return s, _cost(0, dfee_z + dfee_q, news)


def a3_hop(state, fees, txId, counterpart):
    a, t = state.a, state.t
    z = state.txs.get(txId)
    if (z is None or z.kind != 'orig' or z.step != t or a not in z.ins or counterpart not in z.outs
            or counterpart in state.attackers):
        return None
    w = z.outs[counterpart]
    if w < DUST_SAT:
        return None
    f = fees.median(t, 1, 1)
    s = state.copy()
    h = s.new_address()
    z2 = s.mutable_tx(txId)
    z2.outs = {(h if k == counterpart else k): (val + f if k == counterpart else val) for k, val in z2.outs.items()}
    z2.ins[a] += f
    z2.changed = True
    y = s.add_tx(z2.block, {h: w + f}, {counterpart: w})
    s.extra_fee += f
    s.ops.append({'op': 'A3', 'tx': txId, 'counterpart': counterpart, 'new_tx': [y], 'new_addr': [h], 'fee_sat': f})
    return s, _cost(1, f, [h])


def a4_decoy(state, fees, amount_sat, m, block):
    a, t = state.a, state.t
    lo, hi = state.block_range
    if amount_sat < DUST_SAT or m not in (1, 2) or not lo <= block <= hi:
        return None
    f1 = fees.median(t, 1, m)
    f2 = fees.median(t, m, 1)
    if m * amount_sat - f2 < DUST_SAT:
        return None
    s = state.copy()
    news = [s.new_address() for _ in range(m)]
    y1 = s.add_tx(block, {a: m * amount_sat + f1}, {n: amount_sat for n in news})
    y2 = s.add_tx(block, {n: amount_sat for n in news}, {a: m * amount_sat - f2})
    s.extra_fee += f1 + f2
    s.ops.append({'op': 'A4', 'amount_sat': amount_sat, 'm': m, 'block': block, 'new_tx': [y1, y2], 'new_addr': news,
                  'fee_sat': f1 + f2})
    return s, _cost(2, f1 + f2, news)


def a5_fee(state, fees, txId, pct):
    a, t = state.a, state.t
    z = state.txs.get(txId)
    if z is None or z.step != t or a not in z.ins:
        return None
    own = [k for k in z.outs if k in state.attackers]
    if not own:
        return None
    nin, nout = z.shape
    p10, p50, p90, _, _ = fees.lookup(t, nin, nout)
    target = {'p10': p10, 'p50': p50, 'p90': p90}[pct]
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
    s.ops.append({'op': 'A5', 'tx': txId, 'percentile': pct, 'output': o, 'fee_sat': d})
    return s, _cost(0, d, [])


def a6_move(state, fees, txId, block):
    lo, hi = state.block_range
    y = state.txs.get(txId)
    if y is None or y.kind != 'new' or not lo <= block <= hi or block == y.block:
        return None
    s = state.copy()
    y2 = s.mutable_tx(txId)
    old = y2.block
    y2.block = int(block)
    s.ops.append({'op': 'A6', 'tx': txId, 'from_block': old, 'to_block': int(block), 'fee_sat': 0})
    return s, _cost(0, 0, [])

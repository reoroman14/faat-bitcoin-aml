# -*- coding: utf-8 -*-
# Feasibility checker for a modified local edge table (AttackState) against the original one.
# check(orig, s, K, B_sat) returns a list of violations (empty list = feasible). Checks:
#   C1 earlier steps unchanged: every transaction of a step < t is identical to the original, none was added there.
#   C2 nothing removed: every original transaction is still present (with at least one input and one output).
#   C3 blocks: every new transaction has time step t and a block inside step t's block range; original transactions
#      keep their block and step.
#   C4 inputs >= outputs: no transaction has a negative fee; new transactions pay a positive fee.
#   C5 dust: every output the attacker created or changed (any output of a new transaction, any output of an
#      original transaction whose (address, value) is not in the original) is at least 546 satoshi.
#   C6 value preservation for every non-attacker address: the BTC it receives and the BTC it sends in step t are
#      exactly the original amounts; its input edges in original transactions are unchanged; it is never an input of
#      a new transaction.
#   C7 authorship: an original transaction in which a is not an input may change only by giving one of a's outputs
#      to a new attacker address with the same value (A1 receive); otherwise only transactions with a as input change.
#   C8 attacker balance: the net step-t balance change of all attacker addresses (a and the new ones) equals minus the
#      net fee change (state.extra_fee), and that equals the change of the total fee of the step-t transactions.
#   C9 budget: at most K new transactions and at most B satoshi of extra fees paid, where the extra fee paid is the
#      sum over step-t transactions of the fee of every new transaction plus every fee increase of an original one
#      (paid_fee). A fee decrease (A5) is never counted against other fees, so it cannot buy budget.
#   C10 funding: no attacker address ever spends coins it does not hold. Balances are followed block by block over
#      all of a's transactions up to the end of step t. Inside a block, transactions with no attacker input (payments
#      from other parties) come first; the others are processed one at a time, always the first one (original before
#      new, then by txId) whose attacker inputs are covered by the current balances; a transaction debits its inputs
#      before it credits its outputs. a's opening balance is the smallest balance with which its original history is
#      funded in this order (its coins from transactions outside Elliptic++) plus a fee reserve (default: the budget
#      B, i.e. the extra fees the attacker may pay; reserve=0 gives the strict variant); new addresses start with 0.
#   C11 every new attacker address takes part in at least one step-t transaction.
from collections import defaultdict

DUST_SAT = 546


def _step_flows(state, addresses=None):
    # {address: [received, sent]} over the step-t transactions
    f = defaultdict(lambda: [0, 0])
    for tx in state.txs.values():
        if tx.step != state.t:
            continue
        for k, v in tx.outs.items():
            if addresses is None or k in addresses:
                f[k][0] += v
        for k, v in tx.ins.items():
            if addresses is None or k in addresses:
                f[k][1] += v
    return f


def _blocks(state):
    by = defaultdict(list)
    for tx in state.txs.values():
        if tx.step <= state.t:
            by[tx.block].append(tx)
    return [by[b] for b in sorted(by)]


def _priority(tx):
    return (0 if tx.kind == 'orig' else 1, tx.txId)


def opening_need(orig):
    # smallest opening balance of a that funds its original history (processing order as in C10)
    a = orig.a
    bal, low = 0, 0
    for txs in _blocks(orig):
        credits = [tx for tx in txs if a not in tx.ins]
        others = sorted([tx for tx in txs if a in tx.ins], key=_priority)
        for tx in credits:
            bal += tx.outs.get(a, 0)
        for tx in others:
            bal -= tx.ins[a]
            low = min(low, bal)
            bal += tx.outs.get(a, 0)
    return -low


def funding_ok(s, opening):
    # C10 for the attacker addresses of s with the given opening balances {address: satoshi}
    att = set(s.attackers)
    bal = defaultdict(int, opening)
    for txs in _blocks(s):
        rest = []
        for tx in txs:
            if any(k in att for k in tx.ins):
                rest.append(tx)
            else:
                for k, v in tx.outs.items():
                    if k in att:
                        bal[k] += v
        rest.sort(key=_priority)
        while rest:
            for i, tx in enumerate(rest):
                if all(bal[k] >= v for k, v in tx.ins.items() if k in att):
                    break
            else:
                return False, f'block {txs[0].block}: transaction(s) {[tx.txId for tx in rest]} not funded'
            tx = rest.pop(i)
            for k, v in tx.ins.items():
                if k in att:
                    bal[k] -= v
            for k, v in tx.outs.items():
                if k in att:
                    bal[k] += v
    return True, ''


def paid_fee(orig, s):
    # extra fee paid (satoshi): fees of new transactions + fee increases of original transactions, step t
    tot = 0
    for txId, tx in s.txs.items():
        if tx.step != s.t:
            continue
        o = orig.txs.get(txId)
        if o is None:
            tot += tx.fee
        elif tx is not o:
            tot += max(0, tx.fee - o.fee)
    return tot


def check(orig, s, K, B_sat, opening_a=None, reserve=None):
    v = []
    t, a = s.t, s.a
    att = set(s.attackers)
    new_set = set(s.new_addresses)
    lo, hi = s.block_range
    # C1, C2, C3 (original transactions)
    for txId, o in orig.txs.items():
        n = s.txs.get(txId)
        if n is None or not n.ins or not n.outs:
            v.append(f'C2 transaction {txId} removed or emptied')
            continue
        if o.step < t and not (n is o or n.same_as(o)):
            v.append(f'C1 transaction {txId} of step {o.step} < t changed')
        if n.block != o.block or n.step != o.step:
            v.append(f'C3 original transaction {txId} moved')
    for txId, n in s.txs.items():
        if txId in orig.txs:
            continue
        if n.kind != 'new':
            v.append(f'C1 unknown original transaction {txId}')
        if n.step != t or not lo <= n.block <= hi:
            v.append(f'C3 new transaction {txId} at step {n.step} block {n.block} outside step {t} [{lo}, {hi}]')
        if n.fee <= 0:
            v.append(f'C4 new transaction {txId} pays fee {n.fee}')
        for k, val in n.outs.items():
            if val < DUST_SAT:
                v.append(f'C5 output {val} sat to {k} in new transaction {txId} below dust')
        for k in n.ins:
            if k not in att:
                v.append(f'C6 non-attacker {k} is an input of new transaction {txId}')
    # C4, C5, C6, C7 (changed original transactions)
    for txId, o in orig.txs.items():
        n = s.txs.get(txId)
        if n is None or n is o:
            continue
        if n.fee < 0:
            v.append(f'C4 transaction {txId} has negative fee {n.fee}')
        for k, val in n.outs.items():
            if o.outs.get(k) != val and val < DUST_SAT:
                v.append(f'C5 changed output {val} sat to {k} in transaction {txId} below dust')
        if {k: x for k, x in n.ins.items() if k not in att} != {k: x for k, x in o.ins.items() if k not in att}:
            v.append(f'C6 inputs of other parties changed in transaction {txId}')
        if a not in o.ins:
            # only allowed change: a's output relabelled to new attacker address(es) with the same total value
            same_rest = ({k: x for k, x in n.outs.items() if k not in att} == {k: x for k, x in o.outs.items() if k != a}
                         and n.ins == o.ins and n.other == o.other)
            moved = sum(x for k, x in n.outs.items() if k in new_set)
            if not (same_rest and a in o.outs and a not in n.outs and moved == o.outs[a]):
                v.append(f'C7 transaction {txId} without a as input changed beyond relabelling a\'s output')
    fo, fn = _step_flows(orig), _step_flows(s)
    for k in set(fo) | set(fn):
        if k in att:
            continue
        if fo.get(k, [0, 0]) != fn.get(k, [0, 0]):
            v.append(f'C6 non-attacker {k}: step-{t} received/sent {fo.get(k, [0, 0])} -> {fn.get(k, [0, 0])}')
    # C8
    bal_o = sum(fo[k][0] - fo[k][1] for k in fo if k in att)
    bal_n = sum(fn[k][0] - fn[k][1] for k in fn if k in att)
    fee_o = sum(tx.fee for tx in orig.txs.values() if tx.step == t)
    fee_n = sum(tx.fee for tx in s.txs.values() if tx.step == t)
    if bal_n - bal_o != -s.extra_fee:
        v.append(f'C8 attacker balance change {bal_n - bal_o} != -extra fee {-s.extra_fee}')
    if fee_n - fee_o != s.extra_fee:
        v.append(f'C8 total fee change {fee_n - fee_o} != extra fee {s.extra_fee}')
    # C9
    if s.n_new_tx > K:
        v.append(f'C9 {s.n_new_tx} new transactions > K={K}')
    paid = paid_fee(orig, s)
    if paid > B_sat:
        v.append(f'C9 extra fee paid {paid} sat > B={B_sat}')
    # C11 every new attacker address takes part in at least one step-t transaction (it has a row to score)
    for k in s.new_addresses:
        if not any(k in tx.ins or k in tx.outs for tx in s.txs.values() if tx.step == t):
            v.append(f'C11 new address {k} has no transaction')
    # C10
    if opening_a is None:
        opening_a = opening_need(orig)
    ok, msg = funding_ok(s, {a: opening_a + (B_sat if reserve is None else reserve)})
    if not ok:
        v.append('C10 ' + msg)
    return v

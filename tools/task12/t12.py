# -*- coding: utf-8 -*-
# Task 12 helpers: re-applying the saved operations of an attack, and the balance of the attacked address as the funding check of
# the attack code (src\attack\feasibility, condition C10) follows it. Everything outside data\v13 is only read.
import os
import sys

sys.dont_write_bytecode = True
ROOT = r'D:\BitcoinAML_SGNN'
sys.path.insert(0, os.path.join(ROOT, 'tools', 'task11'))
from common import LOGS, MODELS, OUT, REVIEW_ATTACKS, REVIEW_EVAL, RSE_DATA, ROBUST, FINAL, NA, out  # noqa: E402,F401
from step3_example import apply  # noqa: E402,F401

K, B = 10, 1_000_000
LEVEL = 'fpr0.01'


def run_attacks(d, m, S):
    # folder and successful attacks at the 1% level of one model and strategy, in the order of data\v13\attack_costs.csv
    import pandas as pd
    from final.evalcommon import short
    p = os.path.join(REVIEW_ATTACKS, f's4_{short(m)}_K10') if S == 'S4' else d.run_dir(m, S)
    a = pd.read_csv(os.path.join(p, 'attacks.csv'))
    if S == 'S4':
        return p, a[(a.level == LEVEL) & a.success & (a.queries <= 1000)]
    t = d.thr[(m, LEVEL)]
    sc = pd.Series(d.scores[m], index=d.tree_index)
    return p, a[(sc.loc[a.tree_index].values >= t) & (a.score_min < t)]


def balance(s0):
    # the attacked address in the original transactions, in the order of feasibility.opening_need (per block: payments from others
    # first, then the transactions it spends in, each debited before it is credited), starting from the opening balance:
    # (opening balance, balance at the start of step t, highest balance in step t, balance at the end of step t), in satoshi
    from attack.feasibility import _blocks, _priority, opening_need
    a = s0.a
    op = opening_need(s0)
    bal = start = peak = op
    inside = False
    for txs in _blocks(s0):
        if txs[0].step == s0.t and not inside:
            inside, start, peak = True, bal, bal
        for tx in txs:
            if a not in tx.ins:
                bal += tx.outs.get(a, 0)
        if inside:
            peak = max(peak, bal)
        for tx in sorted([x for x in txs if a in x.ins], key=_priority):
            bal -= tx.ins[a]
            assert bal >= 0
            bal += tx.outs.get(a, 0)
            if inside:
                peak = max(peak, bal)
    assert inside
    return op, start, peak, bal


def needs_reserve(s0, st, opening):
    # False if the change passes the whole checker without the fee reserve B; True if only the funding condition C10 then fails
    from attack.feasibility import check
    assert not check(s0, st, K, B, opening_a=opening, reserve=None)
    v = check(s0, st, K, B, opening_a=opening, reserve=0)
    assert all(x.startswith('C10') for x in v)
    return bool(v)

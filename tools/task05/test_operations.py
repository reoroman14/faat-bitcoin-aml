# -*- coding: utf-8 -*-
# Task 5, step 3: unit tests of src\attack\operations.py and src\attack\feasibility.py on small hand-made examples.
# Fee table stub: every shape costs 1,000 sat at the median (p10 500, p90 2,000), plus 300 sat per extra input or
# output beyond 1x1. Step 40 covers blocks 1000..1099. Run: venv\Scripts\python.exe tools\task05\test_operations.py
import sys
import traceback

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from attack.state import Tx, AttackState  # noqa: E402
from attack import operations as O  # noqa: E402
from attack.feasibility import check, opening_need, funding_ok  # noqa: E402

T, LO, HI = 40, 1000, 1099
K_BIG, B_BIG = 10, 10_000_000


class StubFees:
    def lookup(self, step, n_in, n_out):
        med = 1000 + 300 * (n_in - 1) + 300 * (n_out - 1)
        return med // 2, med, 2 * med, (n_in, n_out), True

    def median(self, step, n_in, n_out):
        return self.lookup(step, n_in, n_out)[1]


F = StubFees()


def make_state(txs, a='A'):
    return AttackState(a, T, {tx.txId: tx for tx in txs}, (LO, HI), {tx.txId: i for i, tx in enumerate(txs)})


def base():
    # history: step 39, P pays A 1,000,000 (block 990). Step 40: Q pays A 500,000 (tx 2, block 1010);
    # A pays C 1,200,000 with change 290,000 to D (tx 3, block 1020, fee 10,000); A pays E 5,000 with change 3,000 to
    # A itself (tx 4, block 1030, fee 2,000).
    return make_state([
        Tx(1, 990, 39, {'P': 1_001_000}, {'A': 1_000_000}),
        Tx(2, 1010, 40, {'Q': 501_000}, {'A': 500_000}),
        Tx(3, 1020, 40, {'A': 1_500_000}, {'C': 1_200_000, 'D': 290_000}),
        Tx(4, 1030, 40, {'A': 10_000}, {'E': 5_000, 'A': 3_000}),
    ])


tests = []


def test(fn):
    tests.append(fn)
    return fn


@test
def t_original_is_feasible():
    s = base()
    assert check(s, s, 0, 0) == [], check(s, s, 0, 0)
    # A needs 0 at the start: it receives 1,000,000 + 500,000 and spends 1,500,000 + 10,000 -> opening 10,000
    assert opening_need(s) == 10_000, opening_need(s)


@test
def t_a1_receive():
    s0 = base()
    s, c = O.a1_receive_hop(s0, F, 2)
    n = c['new_addresses'][0]
    assert c == {'new_txs': 1, 'extra_fee_sat': 1000, 'new_addresses': [n]}
    assert s.txs[2].outs == {n: 500_000} and s.txs[2].ins == {'Q': 501_000} and not s.txs[2].changed
    y = s.txs[s.new_txs[0]]
    assert y.ins == {n: 500_000} and y.outs == {'A': 499_000} and y.fee == 1000 and y.block == 1010
    assert s0.txs[2].outs == {'A': 500_000}, 'original state modified'
    assert check(s0, s, 1, 1000) == [], check(s0, s, 1, 1000)
    # not applicable where A is an input
    assert O.a1_receive_hop(s0, F, 3) is None


@test
def t_a1_spend():
    s0 = base()
    s, c = O.a1_spend_hop(s0, F, 3)
    n = c['new_addresses'][0]
    assert s.txs[3].ins == {n: 1_500_000} and s.txs[3].outs == {'C': 1_200_000, 'D': 290_000}
    y = s.txs[s.new_txs[0]]
    assert y.ins == {'A': 1_501_000} and y.outs == {n: 1_500_000}
    assert check(s0, s, 1, 1000) == [], check(s0, s, 1, 1000)


@test
def t_a2_split_self_change():
    s0 = base()
    s, c = O.a2_split(s0, F, 4, 'A', 3)
    news = c['new_addresses']
    z = s.txs[4]
    # shape 1x2 -> 1x4: median 1,900 > old fee 2,000? no: old fee 2,000 is kept (max), extra 0
    assert z.fee == 2000 and c['extra_fee_sat'] == 0 and z.changed
    assert sorted(z.outs[n] for n in news) == [1000, 1000, 1000] and 'A' not in z.outs and z.outs['E'] == 5000
    assert check(s0, s, 0, 0) == [], check(s0, s, 0, 0)
    # splitting into outputs below dust is refused
    assert O.a2_split(s0, F, 4, 'A', 4) is not None
    assert O.a2_split(s0, F, 4, 'E', 2) is None, 'E is not an attacker address'


@test
def t_a2_split_hop_address():
    s0 = base()
    s1, _ = O.a1_spend_hop(s0, F, 3)            # A -> n (new tx y), n spends in tx 3
    n = s1.new_addresses[0]
    y = s1.new_txs[0]
    s, c = O.a2_split(s1, F, y, n, 2)
    news = c['new_addresses']
    z3 = s.txs[3]
    assert n not in z3.ins and set(z3.ins) == set(news) and sum(z3.ins.values()) == 1_500_000 + (z3.fee - 10_000)
    assert z3.outs == {'C': 1_200_000, 'D': 290_000} and z3.changed
    # y: 1x1 -> 1x2 (median 1,300 > fee 1,000: +300); tx 3: 1x2 -> 2x2 (median 1,600 < fee 10,000: +0)
    assert c['extra_fee_sat'] == 300, c
    assert check(s0, s, 1, 1300) == [], check(s0, s, 1, 1300)
    assert any(x.startswith('C9') for x in check(s0, s, 1, 1299)), 'fee budget must bind'
    # the split hop address n has no transaction left and is no longer an attacker address; names are not reused
    assert n not in s.attackers and s.new_addresses == news and len(set(s.new_addresses)) == 2
    s4, c4 = O.a1_receive_hop(s, F, 2)
    assert c4['new_addresses'][0] not in news and c4['new_addresses'][0] != n


@test
def t_a3_hop():
    s0 = base()
    s, c = O.a3_hop(s0, F, 3, 'C')
    h = c['new_addresses'][0]
    z = s.txs[3]
    assert z.ins == {'A': 1_501_000} and z.outs == {h: 1_201_000, 'D': 290_000} and z.fee == 10_000 and z.changed
    y = s.txs[s.new_txs[0]]
    assert y.ins == {h: 1_201_000} and y.outs == {'C': 1_200_000}
    assert check(s0, s, 1, 1000) == [], check(s0, s, 1, 1000)
    assert O.a3_hop(s0, F, 4, 'A') is None, 'A is not a counterpart'


@test
def t_a4_decoy():
    s0 = base()
    s, c = O.a4_decoy(s0, F, 20_000, 2, 1015)
    y1, y2 = (s.txs[i] for i in s.new_txs)
    assert c['new_txs'] == 2 and c['extra_fee_sat'] == 1300 + 1300
    assert y1.ins == {'A': 41_300} and all(v == 20_000 for v in y1.outs.values())
    assert y2.outs == {'A': 38_700} and y2.ins == y1.outs
    assert check(s0, s, 2, 2600) == [], check(s0, s, 2, 2600)
    assert any(x.startswith('C9') for x in check(s0, s, 1, 2600)), 'K must bind'
    # a decoy larger than what A holds at block 1015 (opening 10,000 + reserve + 500,000 received at 1010 ... ) fails
    s_big, _ = O.a4_decoy(s0, F, 2_000_000, 1, 1015)
    assert any(x.startswith('C10') for x in check(s0, s_big, 2, 10_000)), check(s0, s_big, 2, 10_000)


@test
def t_a5_fee():
    s0 = base()
    s, c = O.a5_fee(s0, F, 4, 'p10')          # 1x2: p10 = 650, fee 2,000 -> 650; change +1,350
    assert s.txs[4].fee == 650 and s.txs[4].outs['A'] == 4_350 and c['extra_fee_sat'] == -1350
    assert check(s0, s, 0, 0) == [], check(s0, s, 0, 0)
    s, c = O.a5_fee(s0, F, 4, 'p90')          # 2,600: +600 from the change
    assert s.txs[4].fee == 2600 and s.txs[4].outs['A'] == 2_400 and check(s0, s, 0, 600) == []
    assert O.a5_fee(s0, F, 3, 'p50') is None, 'no attacker change in tx 3'


@test
def t_a6_move():
    s0 = base()
    s1, _ = O.a4_decoy(s0, F, 20_000, 1, 1015)
    y1, y2 = s1.new_txs
    s, _ = O.a6_move(s1, F, y2, HI)
    # the return now comes after A's spends at blocks 1020 and 1030: A needs 21,000 more than its history needs, so a
    # reserve (budget) of 10,000 is not enough, 100,000 is
    assert s.txs[y2].block == HI and check(s0, s, 2, 100_000) == []
    assert any(x.startswith('C10') for x in check(s0, s, 2, 10_000))
    # moving the return before the send breaks funding of the new address
    s_bad, _ = O.a6_move(s1, F, y1, HI)
    assert any(x.startswith('C10') for x in check(s0, s_bad, 2, 10_000))
    assert O.a6_move(s1, F, y2, HI + 1) is None, 'outside step t'
    assert O.a6_move(s1, F, 3, LO) is None, 'only new transactions move'


@test
def t_checker_catches_violations():
    s0 = base()
    s, _ = O.a3_hop(s0, F, 3, 'C')
    y = s.new_txs[0]
    bad = s.copy()
    bad.mutable_tx(y).outs['C'] -= 1                     # counterpart receives 1 sat less
    assert any(x.startswith('C6') for x in check(s0, bad, 1, 10_000))
    bad = s.copy()
    bad.mutable_tx(y).block = HI + 5                     # outside step t
    assert any(x.startswith('C3') for x in check(s0, bad, 1, 10_000))
    bad = s.copy()
    bad.mutable_tx(1).outs['A'] += 1                     # history changed
    assert any(x.startswith('C1') for x in check(s0, bad, 1, 10_000))
    bad = s.copy()
    bad.mutable_tx(2).outs['A'] += 5                     # another party's payment changed
    assert any(x.startswith('C7') for x in check(s0, bad, 1, 10_000))
    bad = s.copy()
    yy = bad.mutable_tx(y)
    yy.outs['C'] = 1_201_001                             # outputs > inputs
    assert any(x.startswith('C4') for x in check(s0, bad, 1, 10_000))
    bad = s.copy()
    del bad.txs[2]                                       # removed transaction
    assert any(x.startswith('C2') for x in check(s0, bad, 1, 10_000))
    bad = s.copy()
    bad.mutable_tx(y).ins = {'C': 1_201_000}             # a non-attacker as input of a new transaction
    assert any(x.startswith('C6') for x in check(s0, bad, 1, 10_000))
    bad = s.copy()
    bad.extra_fee = 0                                    # misreported fee
    assert any(x.startswith('C8') for x in check(s0, bad, 1, 10_000))
    bad = s.copy()
    bad.mutable_tx(y).outs = {'C': 1_200_000 - 999_500, 'Z': 999_500}  # dust ok, but C loses value
    assert any(x.startswith('C6') for x in check(s0, bad, 1, 10_000))
    assert O.a4_decoy(s0, F, 600, 1, 1015) is None, 'return of 600 - 1,000 fee would be below dust'
    s2, _ = O.a4_decoy(s0, F, 2_000, 1, 1015)
    bad = s2.copy()
    bad.mutable_tx(bad.new_txs[1]).outs = {'A': 100}     # below dust
    bad.mutable_tx(bad.new_txs[1]).other = 0
    assert any(x.startswith('C5') for x in check(s0, bad, 2, 10_000))


@test
def t_funding_order_inside_block():
    s0 = base()
    s, _ = O.a1_spend_hop(s0, F, 3)                       # y (new) must run before tx 3 (original) in block 1020
    ok, msg = funding_ok(s, {'A': opening_need(s0) + 1000})
    assert ok, msg
    ok, _ = funding_ok(s, {'A': opening_need(s0) + 999})   # one satoshi short of the fee
    assert not ok


@test
def t_fee_decrease_does_not_buy_budget():
    from attack.feasibility import paid_fee
    s0 = base()
    s1, _ = O.a3_hop(s0, F, 3, 'C')                       # new tx y pays 1,000
    s2, c = O.a5_fee(s1, F, 3, 'p10')                     # tx 3 fee 10,000 -> 650 (surplus to the hop address)
    assert c['extra_fee_sat'] == -9350 and s2.extra_fee == 1000 - 9350
    assert paid_fee(s0, s2) == 1000 and check(s0, s2, 1, 1000) == [], check(s0, s2, 1, 1000)
    s3, _ = O.a4_decoy(s2, F, 20_000, 1, 1015)            # +2,000 paid: the saving of 9,350 does not pay for it
    assert paid_fee(s0, s3) == 3000 and s3.extra_fee < 0
    assert any(x.startswith('C9') for x in check(s0, s3, 3, 1000))
    assert check(s0, s3, 3, 3000) == []


@test
def t_strict_variant_without_reserve():
    s0 = base()
    s, _ = O.a1_spend_hop(s0, F, 3)                       # A must pay 1,000 more than its history needs
    assert check(s0, s, 1, 1000) == []                    # default: reserve = budget
    assert any(x.startswith('C10') for x in check(s0, s, 1, 1000, reserve=0))


fails = 0
for fn in tests:
    try:
        fn()
        print(f'PASS {fn.__name__}')
    except Exception:
        fails += 1
        print(f'FAIL {fn.__name__}')
        traceback.print_exc()
print(f'{len(tests) - fails}/{len(tests)} tests passed')
sys.exit(1 if fails else 0)

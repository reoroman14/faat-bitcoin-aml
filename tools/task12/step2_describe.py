# -*- coding: utf-8 -*-
# Task 12, step 2c: plain-language description of data\v13\attack_example_v2.json. Output: data\v13\attack_example_v2.md.
import json
import os

from t12 import OUT, out

path = out('attack_example_v2.md')
j = json.load(open(os.path.join(OUT, 'attack_example_v2.json'), encoding='utf-8'))
assert len(j['operations']) == 1 and j['operations'][0]['type'] == 'A4' and not j['result']['needed_B'] and j['earlier_transactions'] == 1
o, s0, v = j['operations'][0], j['clean_scores'], j['address_value']
s1 = o['scores_after']
t1, t2 = (x['after'] for x in o['transactions_created_or_changed'])
c, w = 'CS-XGB', 'V2_r2 alone'
b, a = j['features']['addr_0_before'], j['features']['addr_0_after']
f = lambda x: f'{x:.4f}'  # noqa: E731
L = ['# Worked attack example (version 2)', '',
     f'**One decoy operation fools CS-XGB but not V2_r2 alone.** It adds two transactions and costs {j["result"]["total_fee_BTC"]:.8f} BTC in '
     f'fees, {j["result"]["fee_over_value"]:.1%} of what the address holds. The CS-XGB score falls from {f(s0[c]["max_score"])} to '
     f'{f(s1[c]["max_score"])}; the V2_r2 alone score rises from {f(s0[w]["max_score"])} to {f(s1[w]["max_score"])}.', '',
     '## The address', '',
     f'`addr_0` is an illicit address of test step {j["selection"]["step"]}. Up to that step the dataset shows two payments to it and none '
     'from it:', '',
     f'- an earlier step: it receives {v["balance_start_of_step_BTC"]:.8f} BTC.',
     f'- `tx_1`, step {j["selection"]["step"]}: it receives {v["address_value_BTC"] - v["balance_start_of_step_BTC"]:.8f} BTC.', '',
     f'So it holds {v["address_value_BTC"]:.8f} BTC in the balance record of the funding check. The dataset may miss payments it made '
     'elsewhere. Counting only the step-35 payment, the fee would still be '
     f'{j["result"]["total_fee_BTC"] / (v["address_value_BTC"] - v["balance_start_of_step_BTC"]):.1%} of its value.', '',
     '## The attack', '',
     'Setting: S2, D1 donors, K = 10, 1% validation FPR. The operation is an **A4 decoy**: the address pays itself through two new '
     'addresses of its own. All of it happens in the block of `tx_1`, and `tx_1` does not change.', '',
     '| transaction | from | to | fee (BTC) |', '|---|---|---|---|']
for t in (t1, t2):
    side = lambda q: ', '.join(f'`{x["address"]}` {x["BTC"]:.8f}' for x in q)  # noqa: E731
    L.append(f'| `{t["transaction"]}` | {side(t["inputs"])} | {side(t["outputs"])} | {t["fee_BTC"]:.8f} |')
n = lambda m, k: f(s1[m]['by_address'][k])  # noqa: E731
L += ['', f'| | threshold | before | `addr_0` after | `new_1` | `new_2` | decision after |', '|---|---|---|---|---|---|---|']
for m in (c, w):
    L.append(f'| {m} | {f(s0[m]["threshold"])} | {f(s0[m]["max_score"])} | {n(m, "addr_0")} | {n(m, "new_1")} | {n(m, "new_2")} | '
             f'{"flagged" if s1[m]["flagged"] else "**not flagged**"} |')
q = j['attack_on_V2_r2']
L += ['', '- **B was not needed.** The address pays the fees from its own coins.',
      f'- **The saved attack has a second operation.** It is left out because CS-XGB is already evaded at the 1% level.',
      f'- **A direct S2 attack on V2_r2 alone found nothing.** In {q["queries"]} queries no change lowered its score.', '',
      '## What changed in the features', '',
      f'{j["n_changed_address_features"]} of the 55 address features and {j["n_changed_transaction_mean_features"]} of the 182 '
      'transaction-mean features of `addr_0` change. The main ones:', '', '| feature | before | after |', '|---|---|---|']
for k, lab in (('total_txs', 'number of transactions'), ('num_txs_as_sender', 'transactions as sender'), ('btc_sent_total', 'BTC sent'),
               ('btc_transacted_median', 'median BTC per transaction'), ('btc_transacted_min', 'smallest BTC amount'),
               ('fees_mean', 'mean fee (BTC)'), ('blocks_btwn_txs_median', 'median blocks between transactions'),
               ('num_addr_transacted_multiple', 'addresses dealt with more than once')):
    L.append(f'| {lab} | {b[k]:.6g} | {a[k]:.6g} |')
L += ['', '## Could the address still be identified?', '',
      '**Yes.** Addresses and transaction ids are masked, but the exact step-35 payment occurs only once in the whole dataset, so the '
      'amount alone points to one address. The block position makes it easier still. Leaving out block numbers and rounding '
      'amounts in the paper makes this harder, but does not rule it out.', '',
      'All feature values, scores and exact amounts: `attack_example_v2.json`.']
open(path, 'w', encoding='utf-8').write('\n'.join(L) + '\n')

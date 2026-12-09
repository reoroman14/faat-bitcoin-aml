# -*- coding: utf-8 -*-
# Task 11, step 3: plain-language description of data\v13\attack_example.json. Output: data\v13\attack_example.md.
import json
import os

from common import OUT, out

path = out('attack_example.md')
j = json.load(open(os.path.join(OUT, 'attack_example.json'), encoding='utf-8'))
ops = j['operations']
assert [o['type'] for o in ops] == ['A4'] * 4 and j['result']['total_fee_BTC'] == 0.00374698
c, v = 'CS-XGB', 'V2_r2 alone'
sc = [j['clean_scores']] + [o['scores_after'] for o in ops]
f = lambda x: 'above 0.9999' if x >= 0.99995 else f'{x:.4f}'  # noqa: E731
L = ['# One worked attack', '',
     f'**The same four operations fool CS-XGB but not V2_r2 alone.** They add 8 transactions and cost 0.00375 BTC in fees. The CS-XGB '
     f'score falls from {f(sc[0][c]["max_score"])} to {f(sc[-1][c]["max_score"])}, while the V2_r2 score stays at 0.9998 or higher.', '',
     '## The address', '',
     f'`addr_0` is an illicit address of test step {j["selection"]["step"]}. It is the first of the {j["selection"]["rows_meeting_the_rule"]} '
     'sampled addresses that meet the conditions of the task, ordered by step and then address id. Real addresses and transaction '
     'ids are replaced by labels.', '', 'It has only two transactions:', '',
     '- `tx_1` (block 2 of the step): it receives 0.002 BTC, as one of 18 outputs.',
     '- `tx_2` (block 6): it spends the 0.002 BTC, as one of 186 inputs that are swept into a single output.', '',
     '## The attack', '',
     'Setting: S2, D1 donors, K = 10, B = 0.01 BTC. All four operations are **A4 decoys**: `addr_0` sends a small amount to one or two new '
     'addresses of its own, and they send it straight back. The two original transactions do not change.', '',
     '| operation | block | `addr_0` pays | to | gets back | fee (BTC) | CS-XGB score | V2_r2 score |', '|---|---|---|---|---|---|---|---|',
     f'| none (clean) | | | | | | {f(sc[0][c]["max_score"])} | {f(sc[0][v]["max_score"])} |']
for o in ops:
    t1, t2 = (x['after'] for x in o['transactions_created_or_changed'])
    assert [x['address'] for x in t1['inputs']] == ['addr_0'] and [x['address'] for x in t2['outputs']] == ['addr_0']
    s = o['scores_after']
    L.append(f'| {o["number"]}. A4 | {t1["block_in_step"]} | {t1["inputs"][0]["BTC"]:.8f} | '
             + ', '.join(f'`{x["address"]}` ({x["BTC"]:.3f})' for x in t1['outputs'])
             + f' | {t2["outputs"][0]["BTC"]:.8f} | {o["fee_change_BTC"]:.8f} | {f(s[c]["max_score"])}'
             + ('' if s[c]['flagged'] else ' **(not flagged)**') + f' | {f(s[v]["max_score"])} |')
a = j['attack_on_V2_r2']
L += ['', f'Scores are the highest over `addr_0` and its new addresses. Thresholds at the 1% level: CS-XGB {sc[0][c]["threshold"]:.4f}, '
      f'V2_r2 alone {sc[0][v]["threshold"]:.4f}. Blocks are counted from the first block of the step.', '',
      '- **Three operations are enough at the 1% level.** The search went on to a fourth because it only stops below the lowest '
      'threshold studied (0.2200).',
      '- **V2_r2 recognises the new addresses.** It scores each of them at 0.9998. CS-XGB scores them below 0.001.',
      f'- **A direct S2 attack on V2_r2 alone also fails.** After {a["queries"]:,} queries its best plan ({a["operations_of_best_plan"]} '
      f'operations) reaches {a["lowest_max_score"]:.4f}, far above the threshold.',
      '- **The attack costs more than the address holds.** The fees (0.00375 BTC) are almost twice the 0.002 BTC it received. The '
      'attack is feasible only because the threat model gives the attacker a fee reserve of B = 0.01 BTC.', '',
      '## What changed in the features', '',
      f'{j["n_changed_address_features"]} of the 55 address features of `addr_0` changed, and {j["n_changed_transaction_mean_features"]} of '
      'the 182 transaction-mean features, whose values for new transactions come from D1 donors. In short, an address with one payment in '
      'and one payment out now looks like an active one: 10 transactions instead of 2, smaller typical amounts and lower typical fees.', '',
      '| address feature | before | after | changed |', '|---|---|---|---|']
g = lambda x: f'{x:.8g}'  # noqa: E731
L += [f'| {x["feature"]} | {g(x["before"])} | {g(x["after"])} | {"**yes**" if x["changed"] else ""} |' for x in j['address_features_addr_0']]
open(path, 'w', encoding='utf-8').write('\n'.join(L) + '\n')
assert all(x['by_address'] for m in sc for x in m.values())
new_v = [p for m in sc[1:] for k, p in m[v]['by_address'].items() if k != 'addr_0']
new_c = [p for m in sc[1:] for k, p in m[c]['by_address'].items() if k != 'addr_0']
print('new addresses: V2_r2', min(new_v), max(new_v), '| CS-XGB', min(new_c), max(new_c), '| V2 max scores', [m[v]['max_score'] for m in sc])

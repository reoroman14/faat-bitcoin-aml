# -*- coding: utf-8 -*-
# Task 5, step 9: two worked successful attacks, shown transaction by transaction, for the report.
# Example A: the simplest successful attack against XGBoost at the smallest budget (K=2) that uses one operation
#   (a single hop, A3), fewest new transactions, smallest fee.
# Example B: a multi-operation successful attack against cost-sensitive XGBoost at K=5.
# For each: the original step-t transactions of a (from the cached edge table) and the final transactions (from the
# attack's saved edges), with values in BTC, plus the operation sequence, cost, and the score before/after for every
# scored address. Output: tools\task05\out\examples.json and a human-readable tools\task05\out\examples.md.
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from attack.data import load_edges  # noqa: E402
from attack.models import load_models  # noqa: E402

ATT = r'D:\BitcoinAML_SGNN\data\attacks\main_all'
OUT = r'D:\BitcoinAML_SGNN\tools\task05\out'
SAT = 1e8
for f in ['examples.json', 'examples.md']:
    if os.path.exists(os.path.join(OUT, f)):
        sys.exit(f'refusing to run: {os.path.join(OUT, f)} exists')
att = pd.read_csv(os.path.join(ATT, 'attacks.csv'))
edges = load_edges()
ae = pd.read_csv(os.path.join(ATT, 'edges.csv'))
rows = np.load(os.path.join(ATT, 'rows.npz'))
models = load_models()
hist = {}
with open(os.path.join(ATT, 'history.jsonl'), encoding='utf-8') as f:
    for line in f:
        o = json.loads(line)
        hist[o['attack_id']] = o['history']


def short(a):
    return a if a.startswith('atk_') else a[:8] + '…'


def tx_lines(txs):
    out = []
    for txId, g in txs.groupby('txId'):
        ins = {r.address: v for r, v in zip(g[g.direction == 'in'].itertuples(), g[g.direction == 'in'].value_btc)}
        outs = {r.address: v for r, v in zip(g[g.direction == 'out'].itertuples(), g[g.direction == 'out'].value_btc)}
        tag = 'new' if txId >= 10_000_000_000 else 'orig'
        out.append({'txId': int(txId), 'kind': tag, 'block': int(g.block_number.iloc[0]),
                    'inputs': {short(k): round(v, 8) for k, v in ins.items()},
                    'outputs': {short(k): round(v, 8) for k, v in outs.items()}})
    return sorted(out, key=lambda x: (x['block'], x['txId']))


def build(aid):
    info = att.set_index('attack_id').loc[aid]
    a, t = info['address'], int(info['step'])
    orig_t = edges[(edges.address == a) & (edges.time_step == t)]
    orig_txs = edges[edges.txId.isin(set(orig_t.txId)) & (edges.time_step == t)].copy()
    orig_txs['value_btc'] = orig_txs['value_sat'] / SAT
    fe = ae[ae.attack_id == aid].copy()
    fe['value_btc'] = fe['value_sat'] / SAT
    # final step-t transactions of a and its new addresses: original ones not touched + the saved final ones
    att_addrs = [a] + json.loads(info['new_addresses'])
    touched = set(fe.txId)
    final = []
    for txId, g in orig_txs.groupby('txId'):
        if txId not in touched and any(x in set(g.address) for x in att_addrs):
            final.append(g[['txId', 'address', 'direction', 'value_btc', 'block_number']])
    fin_df = pd.concat(final + [fe[['txId', 'address', 'direction', 'value_btc', 'block_number']]], ignore_index=True) \
        if final or len(fe) else fe
    scores = {}
    for m in ['RF', 'XGB', 'CS-XGB']:
        pass
    model = models[info['model']]
    fr = rows['X'][(rows['attack_id'] == aid) & (rows['role'] >= 0)]
    fr0 = rows['X'][(rows['attack_id'] == aid) & (rows['role'] == -1)]
    return {'attack_id': int(aid), 'address': a, 'step': t, 'model': info['model'], 'K': int(info['K']),
            'B_BTC': info['B_sat'] / SAT, 'success': bool(info['success']),
            'extra_fee_BTC': info['extra_fee_sat'] / SAT, 'n_new_tx': int(info['n_new_tx']),
            'new_addresses': json.loads(info['new_addresses']),
            'score_initial_a': float(model.score(fr0)[0]), 'score_final_max': float(model.score(fr).max()),
            'threshold': model.threshold, 'operations': json.loads(info['ops']),
            'history': [{'iter': h['iter'], 'op': h.get('op'), 'max_score': round(h['max_score'], 4)} for h in hist[aid]],
            'original_transactions': tx_lines(orig_txs), 'final_transactions': tx_lines(fin_df)}


succ = att[att.success].copy()
succ['n_addr'] = succ['new_addresses'].map(lambda z: len(json.loads(z)))
succ['n_ops'] = succ['ops'].map(lambda z: len(json.loads(z)))
# example A: XGB, K=2, one operation = A3, fewest new tx + addresses + fee
a_pool = succ[(succ.model == 'XGB') & (succ.K == 2) & (succ.n_ops == 1)
              & succ.ops.map(lambda z: json.loads(z)[0]['op'] == 'A3')]
ex_a = a_pool.sort_values(['n_new_tx', 'n_addr', 'extra_fee_sat']).iloc[0]['attack_id']
# example B: CS-XGB, K=5, 2-3 operations of different kinds
b_pool = succ[(succ.model == 'CS-XGB') & (succ.K == 5) & (succ.n_ops >= 2)]
b_pool = b_pool[b_pool.ops.map(lambda z: len(set(x['op'] for x in json.loads(z))) >= 2)]
ex_b = b_pool.sort_values(['n_ops', 'extra_fee_sat']).iloc[0]['attack_id']
examples = {'A': build(ex_a), 'B': build(ex_b)}
with open(os.path.join(OUT, 'examples.json'), 'w', encoding='utf-8') as f:
    json.dump(examples, f, indent=1)

md = []
for key, e in examples.items():
    md.append(f"### Example {key}: {e['model']} attacked at step {e['step']}, budget K={e['K']}, "
              f"B={e['B_BTC']:.4f} BTC\n")
    md.append(f"- Attacked address `{e['address']}` (illicit). Score before the attack: "
              f"**{e['score_initial_a']:.3f}** (threshold {e['threshold']:.3f}), so it is flagged.")
    md.append(f"- Operations applied: {' then '.join(h['op'] for h in e['history'] if h['op'])}. "
              f"New transactions: {e['n_new_tx']}; new addresses: {len(e['new_addresses'])}; "
              f"extra fee: {e['extra_fee_BTC']:.6f} BTC.")
    md.append(f"- Maximum score over the attacked address and the new addresses after the attack: "
              f"**{e['score_final_max']:.3f}** < threshold, so all evade.")
    md.append('\n**Original step-%d transactions of the address:**\n' % e['step'])
    for tx in e['original_transactions']:
        md.append(f"- tx {tx['txId']} (block {tx['block']}): inputs {tx['inputs']} → outputs {tx['outputs']}")
    md.append('\n**After the attack:**\n')
    for tx in e['final_transactions']:
        md.append(f"- tx {tx['txId']} [{tx['kind']}] (block {tx['block']}): inputs {tx['inputs']} → outputs {tx['outputs']}")
    md.append('\n**Score after each iteration:** ' + ', '.join(
        f"{h['op'] or 'start'}={h['max_score']}" for h in e['history']) + '\n')
with open(os.path.join(OUT, 'examples.md'), 'w', encoding='utf-8') as f:
    f.write('\n'.join(md))
print(f'example A attack_id {ex_a}, example B attack_id {ex_b}')
print('\n'.join(md))

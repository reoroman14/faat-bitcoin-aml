# -*- coding: utf-8 -*-
# Task 9, step 2: scores of every labelled P2 row for SGNN trained with another seed (baseline\SGNN_seeds), computed
# with the corrected task-7 scorer (src\rse\sgnn_fast, full forward on every unmodified step graph), and the check
# against the predictions written by the training run (validation and test rows of the validation-selected epoch).
# Also checks the attack-time fast path on 50 random nodes of every test step (RandomState(1)).
# Usage: python sgnn_seed_base.py <seed>
# Outputs: data\final\eval\sgnn_seed<seed>_base.npz, sgnn_seed<seed>_check.json. Refuses to overwrite.
import glob
import json
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from final.common import EVAL, RSE_DATA, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def main():
    seed = int(sys.argv[1])
    outs = [os.path.join(EVAL, f'sgnn_seed{seed}_base.npz'), os.path.join(EVAL, f'sgnn_seed{seed}_check.json')]
    refuse_if_exists(*outs)
    os.makedirs(EVAL, exist_ok=True)
    from final.models import SGNN_SEEDS, SUB, load_sgnn_seed, sgnn_seed_pth
    c = np.load(os.path.join(RSE_DATA, 'base_components.npz'), allow_pickle=False)
    step, addr, split = c['step'].astype('int64'), c['address'], c['split']
    sgnn = load_sgnn_seed(seed, max_steps=1)
    prob = np.full(len(step), np.nan)
    full, fast = {}, []
    rng = np.random.RandomState(1)
    for t in range(1, 50):
        p, _ = sgnn.full_forward(t)
        full[t] = p
        pos = sgnn.step(t).addr_pos
        k = np.where(step == t)[0]
        prob[k] = p[[pos[a] for a in addr[k].tolist()]]
        if t >= 35:
            j = rng.choice(len(p), 50, replace=False)
            fast.append(np.abs(sgnn.score_nodes_fast(t, j.tolist())[0] - p[j]).max())
    assert np.isfinite(prob).all()
    info = {'seed': seed, 'pth': sgnn_seed_pth(seed), 'fast_vs_full_max_abs_diff': float(max(fast))}
    for sp in ('val', 'test'):
        f = glob.glob(os.path.join(SGNN_SEEDS, 'results', SUB.format(seed), f'*_pred_val_loss_e*_{sp}.csv'))
        assert len(f) == 1, f
        q = pd.read_csv(f[0])
        mine = np.array([full[t][r] for t, r in zip(q.time_step.values, q.row.values)])
        info[sp] = {'file': os.path.basename(f[0]), 'rows': len(q),
                    'max_abs_diff': float(np.abs(mine - q.prob_illicit.values).max()),
                    'decisions_differing': int(((mine >= 0.5) != (q.pred.values == 1)).sum())}
        assert len(q) == (split == sp).sum()
    np.savez_compressed(outs[0], prob=prob)
    json.dump(info, open(outs[1], 'w'), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == '__main__':
    main()

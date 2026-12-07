# -*- coding: utf-8 -*-
# Task 9, step 1: shows that the small differences between the attack-time GraphSAGE rescorer (float64) and the saved
# predictions (float32) are float32 rounding: the PyG model run in float64 on the whole unmodified step graph must agree
# with the rescorer. 200 random labelled rows per step 35..49 (RandomState(1)), all three seeds.
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from final.common import RSE_DATA, SAGE  # noqa: E402
import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import torch  # noqa: E402
from final.sage import SageScorer, load_net, load_step, scale, torch_adj  # noqa: E402

for seed in (1, 2, 3):
    sc, net = SageScorer(seed), load_net(seed).double()
    rng, worst = np.random.RandomState(1), 0.0
    for t in range(35, 50):
        d = load_step(t)
        C = sp.load_npz(os.path.join(SAGE, 'graphs', f'step_{t:02d}.npz'))
        with torch.no_grad():
            o = net(torch.as_tensor(scale(d['Xaddr'], sc.mn, sc.sc)).double(), torch_adj(C).double())
            p = torch.softmax(o, 1)[:, 1].numpy()
        g = sc.step(t)
        for v in rng.choice(len(p), 200, replace=False):
            s = sc.score_delta(g, [], [d['addr'][v]], d['Xaddr'][v][None, :])[0]
            worst = max(worst, abs(s - p[v]))
    print(f'seed {seed}: max |rescorer - PyG float64| = {worst:.1e}')

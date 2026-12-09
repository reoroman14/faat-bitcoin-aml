# -*- coding: utf-8 -*-
# Task 14, part 3: a small MLP that predicts the logit of a target model from the 237 features.
# Training rows: all 193,663 P2 rows of steps 1-34 (data\rse\p2_rows.npz: the 45,571 fit rows, the 21,602 validation rows and the
# 126,490 rows of steps 1-30 that the detectors leave out), labelled only by the score of the target model. Features standardised with
# the statistics of these rows, cut to [-10, 10]. 237-256-128-1, SiLU, MSE on the standardised logit, Adam 1e-3 with cosine decay,
# weight decay 1e-5, batch 1024, 60 epochs, seed 1, CPU; a random 10% of the training rows chooses the epoch. No test row is used.
# Fidelity on the P2 test rows: R2 of the logit and agreement of the flag decision (surrogate logit >= logit of the saved threshold).
# The surrogate of CS-XGB (same network, CS-XGB scores) is for the sanity run on CS-XGB.
# Output: data\v15\work\surrogate_<short>.npz, data\v15\surrogate_fidelity.csv. Refuses to overwrite.
import os
import sys

os.environ['OMP_NUM_THREADS'] = '12'
sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task14')
from t14 import LV, LVTXT, MODELS, RSE, V15, WORK, refuse_if_exists, thresholds  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from attack.data import load_tree_data  # noqa: E402
from rse.views import load_booster  # noqa: E402
from sur14 import CUT, FILE, Surrogate  # noqa: E402

EPOCHS, BATCH = 60, 1024


def r2(y, p):
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def main():
    out = os.path.join(V15, 'surrogate_fidelity.csv')
    refuse_if_exists(out, *[FILE.format(sh) for _, (sh, _) in MODELS.items()])
    torch.set_num_threads(12)
    z = np.load(os.path.join(RSE, 'p2_rows.npz'))
    D = load_tree_data()
    X = D['X'][z['tree_index']].astype(np.float64)
    step, split = z['step'].astype(int), z['split']
    tr, te = step <= 34, split == 'test'
    assert tr.sum() == 193663 and te.sum() == 97756 and (step[te] >= 35).all() and not (tr & te).any() and np.isfinite(X).all()
    mean, std = X[tr].mean(0), X[tr].std(0)
    std = np.where(std > 0, std, 1.0)
    Z = np.clip((X - mean) / std, -CUT, CUT).astype(np.float32)
    hold = np.zeros(len(X), bool)
    idx = np.where(tr)[0]
    hold[np.random.RandomState(1).choice(idx, len(idx) // 10, replace=False)] = True
    fit = tr & ~hold
    recs = []
    for lab, (sh, spec) in MODELS.items():
        b = load_booster(os.path.join(RSE, 'models', spec.split(':')[1]), 12)
        y = b.inplace_predict(X, predict_type='margin').astype(np.float64)
        ym, ys = y[fit].mean(), y[fit].std()
        torch.manual_seed(1)
        net = torch.nn.Sequential(torch.nn.Linear(237, 256), torch.nn.SiLU(), torch.nn.Linear(256, 128), torch.nn.SiLU(),
                                  torch.nn.Linear(128, 1))
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
        Zt, yt = torch.from_numpy(Z[fit]), torch.from_numpy(((y[fit] - ym) / ys).astype(np.float32))[:, None]
        gen = torch.Generator().manual_seed(1)
        best = (-np.inf, None, 0)
        for ep in range(1, EPOCHS + 1):
            for k in torch.randperm(len(Zt), generator=gen).split(BATCH):
                opt.zero_grad()
                ((net(Zt[k]) - yt[k]) ** 2).mean().backward()
                opt.step()
            sch.step()
            with torch.no_grad():
                rh = r2(y[hold], net(torch.from_numpy(Z[hold])).numpy()[:, 0] * ys + ym)
            if rh > best[0]:
                best = (rh, {k: v.clone() for k, v in net.state_dict().items()}, ep)
        net.load_state_dict(best[1])
        sd = [best[1][f'{i}.{w}'].numpy().astype(np.float64) for i in (0, 2, 4) for w in ('weight', 'bias')]
        os.makedirs(WORK, exist_ok=True)
        np.savez(FILE.format(sh), mean=mean, std=std, ym=ym, ys=ys, W0=sd[0], b0=sd[1], W1=sd[2], b1=sd[3], W2=sd[4], b2=sd[5])
        # the numpy copy: same logit as the network, gradient checked by central differences
        s = Surrogate(sh)
        q = s.z(X[te][:200])
        with torch.no_grad():
            assert np.abs(s.g(q) - (net.double()(torch.from_numpy(q)).numpy()[:, 0] * ys + ym)).max() < 1e-6
        g, gr = s.g_grad(q[:20])
        for j in np.random.RandomState(1).choice(237, 10, replace=False):
            e = np.zeros(237)
            e[j] = 1e-5
            assert np.abs((s.g(q[:20] + e) - s.g(q[:20] - e)) / 2e-5 - gr[:, j]).max() < 1e-4
        p = s.g(s.z(X[te]))
        th = thresholds(lab)
        ill = z['y'][te] == 1
        for lv in LV:
            t = np.log(th[lv] / (1 - th[lv]))
            f, fs = b.inplace_predict(X[te]).astype(np.float64) >= th[lv], p >= t
            recs.append({'model': lab, 'level': LVTXT[lv], 'threshold': th[lv], 'training_rows': int(tr.sum()), 'epoch': best[2],
                         'R2_logit_held_out_training_rows': best[0], 'test_rows': int(te.sum()), 'R2_logit_test': r2(y[te], p),
                         'R2_logit_test_illicit_rows': r2(y[te][ill], p[ill]), 'flag_agreement_test': float((f == fs).mean()),
                         'flagged_by_model': int(f.sum()), 'flagged_by_surrogate': int(fs.sum()), 'flagged_by_both': int((f & fs).sum()),
                         'flag_agreement_on_rows_flagged_by_model': float(fs[f].mean())})
    d = pd.DataFrame(recs)
    d.to_csv(out, index=False)
    print(d.T.to_string())


if __name__ == '__main__':
    main()

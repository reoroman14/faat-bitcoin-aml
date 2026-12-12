# -*- coding: utf-8 -*-
# Task 21, part E: the task-14 defence-aware search (attack ii, search14 part 2) and surrogate-guided search (attack iii, search14 part 3)
# against the selected licit ratio r* (seed 1) on the task-14 subset of 100 illicit P2 test addresses (data\v15\subset.csv, read only).
# Copy of tools\task20\e20.py; changes: the model is r* (data\v21\selection.csv) under the short name 'sel', outputs in data\v21.
# The task-15 code is imported unchanged; at import this module
#   - adds r* to the task-15 model registry (t15.MODELS['sel']; thresholds from its _info.json, as for V2_x4),
#   - points the task-15 surrogate file (sur15.FILE15) and the run15 output folders (run15.ATTACKS16, run15.WORK16) to data\v21.
# Both happen at import, so the worker processes (spawned on Windows) see them too. Nothing in data\v15, v16 or v20 is written.
#   python e21.py surrogate            the surrogate of r*: copy of tools\task15\surrogate15.main (same rows of steps 1-34, network,
#                                      optimiser, seed, threads, epochs); target = logit of the r* score. No test row is used to
#                                      train it or to choose the epoch. Output: data\v21\work\surrogate_sel.npz, data\v21\e_surrogate_fidelity.csv
#   python e21.py run <run> <p2|p3> <workers> [--rows n]   tools\task15\run15.main on the subset, K=10. Output: data\v21\attacks\<run>\
# Refuses to overwrite.
import os
import sys

os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task21')
from t21 import ATTACKS21 as ATTACKS20, V21 as V20, WORK21 as WORK20, key_of, model_file, TABLE_NAME  # noqa: E402
from far21 import selected  # noqa: E402

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task15')
import t15  # noqa: E402
import sur15  # noqa: E402

_SEL = selected()
t15.MODELS['sel'] = (TABLE_NAME[_SEL], model_file(_SEL, 2, 1))
sur15.FILE15 = os.path.join(WORK20, 'surrogate_{}.npz')
import run15  # noqa: E402

run15.ATTACKS16 = ATTACKS20
run15.WORK16 = WORK20
SUBSET = t15.SUB_R2


def surrogate(sh='sel'):
    import numpy as np
    import pandas as pd
    import torch
    from attack.data import load_tree_data
    from sur14 import CUT
    from surrogate15 import BATCH, EPOCHS, r2
    from t15 import LV, LVTXT, MODELS, RSE, booster, refuse_if_exists, thresholds
    torch.set_num_threads(12)
    out, fw = os.path.join(V20, 'e_surrogate_fidelity.csv'), sur15.FILE15.format(sh)
    refuse_if_exists(out, fw)
    os.makedirs(WORK20, exist_ok=True)
    z = np.load(os.path.join(RSE, 'p2_rows.npz'))
    X = load_tree_data()['X'][z['tree_index']].astype(np.float64)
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
    b = booster(sh, 12)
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
        print(f'epoch {ep}: R2 on held-out training rows {rh:.4f}', flush=True)
    net.load_state_dict(best[1])
    sd = [best[1][f'{i}.{w}'].numpy().astype(np.float64) for i in (0, 2, 4) for w in ('weight', 'bias')]
    np.savez(fw, mean=mean, std=std, ym=ym, ys=ys, W0=sd[0], b0=sd[1], W1=sd[2], b1=sd[3], W2=sd[4], b2=sd[5])
    s = sur15.load(sh)
    q = s.z(X[te][:200])
    with torch.no_grad():
        assert np.abs(s.g(q) - (net.double()(torch.from_numpy(q)).numpy()[:, 0] * ys + ym)).max() < 1e-6
    p = s.g(s.z(X[te]))
    th, ill, recs = thresholds(sh), z['y'][te] == 1, []
    for lv in LV:
        t = np.log(th[lv] / (1 - th[lv]))
        f, fs = b.inplace_predict(X[te]).astype(np.float64) >= th[lv], p >= t
        recs.append({'model': MODELS[sh][0], 'level': LVTXT[lv], 'threshold': th[lv], 'training_rows': int(tr.sum()), 'epoch': best[2],
                     'R2_logit_held_out_training_rows': best[0], 'test_rows': int(te.sum()), 'R2_logit_test': r2(y[te], p),
                     'R2_logit_test_illicit_rows': r2(y[te][ill], p[ill]), 'flag_agreement_test': float((f == fs).mean()),
                     'flagged_by_model': int(f.sum()), 'flagged_by_surrogate': int(fs.sum()), 'flagged_by_both': int((f & fs).sum()),
                     'flag_agreement_on_rows_flagged_by_model': float(fs[f].mean())})
    d = pd.DataFrame(recs)
    d.to_csv(out, index=False)
    print(d.T.to_string())


def run():
    # python e21.py run <run> <p2|p3> <workers> [--rows n]  ->  run15.main(<run>, sel, <attack>, subset, <workers>, --K 10)
    name, attack, workers = sys.argv[2], sys.argv[3], sys.argv[4]
    assert attack in ('p2', 'p3') and int(workers) <= 6
    rest = sys.argv[5:]
    sys.argv = [sys.argv[0], name, 'sel', attack, SUBSET, workers, '--K', '10'] + rest
    os.makedirs(ATTACKS20, exist_ok=True)
    run15.main()


if __name__ == '__main__':
    {'surrogate': surrogate, 'run': run}[sys.argv[1]]()

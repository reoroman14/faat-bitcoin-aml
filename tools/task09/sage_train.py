# -*- coding: utf-8 -*-
# Task 9, step 1: train GraphSAGE (src\final\sage.SageNet) on P2 with one seed.
# Full-batch per step: one epoch = one Adam update per train step 1..30 (in step order), each on the whole step graph
# with the loss on that step's P2 fit rows (the same 45,571 rows as the trees and SGNN seed 1). Loss = cross entropy
# with class weights licit 1, illicit = licit / illicit ratio of the P2 fit rows. Adam lr 0.001, no weight decay, up to
# 200 epochs; the saved model is the epoch with the minimum validation loss (same weighted loss over all P2 validation
# rows of steps 31-34). No test row is read before the epoch is chosen.
# Usage: python sage_train.py <seed> <device> <threads> [--epochs n] [--pilot]
# Outputs: data\final\sage\seed<seed>\ model.pth, curve.csv, info.json, pred.npz (illicit probability of every labelled
# P2 row, aligned with data\rse\base_components.npz). Refuses to overwrite.
import json
import os
import random
import sys
import time

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from final.common import SAGE, RSE_DATA, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402


def main():
    seed, device, threads = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    epochs = int(sys.argv[sys.argv.index('--epochs') + 1]) if '--epochs' in sys.argv else 200
    pilot = '--pilot' in sys.argv
    out = os.path.join(SAGE, f'seed{seed}')
    if not pilot:
        refuse_if_exists(out)
        os.makedirs(out)
    torch.set_num_threads(threads)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    from final.sage import SageNet, load_scaler, load_step, scale, torch_adj
    c = np.load(os.path.join(RSE_DATA, 'base_components.npz'), allow_pickle=False)
    step, node, split, y = (c['step'].astype('int64'), c['node'].astype('int64'), c['split'],
                            c['y'].astype('int64'))
    mn, sc = load_scaler()

    t0 = time.time()
    data, offset = {}, 0
    for t in range(1, 50):
        d = load_step(t)
        C = sp.load_npz(os.path.join(SAGE, 'graphs', f'step_{t:02d}.npz'))
        k = np.where(step == t)[0]
        # base_components 'node' is an index over all step nodes in step order; make it step-local
        node[k] -= offset
        offset += len(d['addr'])
        assert (d['addr'][node[k]] == c['address'][k]).all()
        data[t] = (torch.as_tensor(scale(d['Xaddr'], mn, sc)).to(device), torch_adj(C, device),
                   torch.as_tensor(node[k]).to(device), torch.as_tensor(y[k]).to(device), k)
    fit = split == 'fit'
    w1 = float((fit & (y == 0)).sum()) / float((fit & (y == 1)).sum())
    w = torch.tensor([1.0, w1], device=device)
    print(f'seed {seed}, device {device}, {threads} threads; data loaded in {time.time() - t0:.0f} s; class weights '
          f'1 / {w1:.6f}; fit {fit.sum()} val {(split == "val").sum()} test {(split == "test").sum()} rows', flush=True)
    net = SageNet().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=0.001)
    curve, best = [], (np.inf, None, None)
    # the labelled rows of train steps are exactly the fit rows, those of steps 31-34 the validation rows
    for t in range(1, 50):
        want = 'fit' if t <= 30 else 'val' if t <= 34 else 'test'
        assert (split[data[t][4]] == want).all()
    for ep in range(1, epochs + 1):
        te = time.time()
        net.train()
        tl = tw = 0.0
        for t in range(1, 31):
            X, A, nd, yy, _ = data[t]
            if len(nd) == 0:
                continue
            opt.zero_grad()
            loss = F.cross_entropy(net(X, A)[nd], yy, weight=w)
            loss.backward()
            opt.step()
            sw = float(w[yy].sum())
            tl += loss.item() * sw
            tw += sw
        net.eval()
        vl = vw = 0.0
        with torch.no_grad():
            for t in range(31, 35):
                X, A, nd, yy, _ = data[t]
                vl += F.cross_entropy(net(X, A)[nd], yy, weight=w, reduction='sum').item()
                vw += float(w[yy].sum())
        vl /= vw
        if vl < best[0]:
            best = (vl, ep, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()})
        curve.append({'epoch': ep, 'train_loss': tl / tw, 'val_loss': vl, 'seconds': time.time() - te})
        if ep <= 3 or ep % 10 == 0:
            print(f'epoch {ep}: train {tl / tw:.5f} val {vl:.5f} (best {best[0]:.5f} at {best[1]}) '
                  f'{time.time() - te:.1f} s', flush=True)
    if pilot:
        return
    pd.DataFrame(curve).to_csv(os.path.join(out, 'curve.csv'), index=False)
    torch.save({'model': best[2]}, os.path.join(out, 'model.pth'))
    net.load_state_dict(best[2])
    net.eval()
    prob = np.full(len(y), np.nan)
    with torch.no_grad():
        for t in range(1, 50):
            X, A, nd, _, k = data[t]
            prob[k] = torch.softmax(net(X, A), dim=1)[nd, 1].cpu().numpy()
    assert np.isfinite(prob).all()
    np.savez_compressed(os.path.join(out, 'pred.npz'), prob=prob)
    info = {'seed': seed, 'device': device, 'epochs': epochs, 'best_epoch': best[1], 'best_val_loss': best[0],
            'class_weight_illicit': w1, 'seconds_total': time.time() - t0, 'torch': torch.__version__}
    json.dump(info, open(os.path.join(out, 'info.json'), 'w'), indent=1)
    print(info, flush=True)


if __name__ == '__main__':
    main()

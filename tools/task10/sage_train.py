# -*- coding: utf-8 -*-
# Task 10, step 9b: train GraphSAGE-FAAT. Copy of tools\task09\sage_train.py (same model, optimiser, epochs, epoch choice, seed,
# CPU threads); changes (reports\task_10_changes.md):
#   - extra illicit nodes from data\review\sage\<aug> (tools\task10\sage_aug_build) are added to the train-step graphs; their
#     first-layer inputs are fixed (features and neighbour mean after the attack), their second-layer neighbours are clean
#     nodes or extra nodes; clean nodes do not read extra nodes. The weights, dropout and loss are shared;
#   - the loss of a train step is over its P2 fit rows and its added attacked addresses (label illicit, weight as any illicit
#     row); class weight illicit = licit / (illicit + added) as scale_pos_weight in V2_r1 / V2_r2 (it is also used in the
#     validation loss that chooses the epoch, as in task 9; the validation rows are the clean ones);
#   - output folder data\review\sage\<name>.
# Without runs (the word none) nothing is added: this must reproduce the task-9 model.
# Usage: python sage_train.py <name> <seed> <device> <threads> <aug folder> <runs, comma | none> [--epochs n]
import json
import os
import random
import sys
import time

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from final.common import SAGE, RSE_DATA  # noqa: E402
from review.common import REVIEW, refuse_if_exists  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402


def load_extra(aug, runs, t):
    # (X, M, row-normalised CSR matrix target x (clean nodes + extra nodes), target positions among the extra nodes)
    Xs, Ms, tg, ptr, idx, off, n = [], [], [], [np.zeros(1, dtype='int64')], [], 0, None
    for r in runs:
        p = os.path.join(REVIEW, 'sage', aug, f'{r}_step_{t:02d}.npz')
        if not os.path.exists(p):
            continue
        z = np.load(p)
        n = int(z['n'])
        Xs.append(z['X'])
        Ms.append(z['M'])
        tg.append(z['target'] + off)
        ix = z['indices'].copy()
        ix[ix >= n] += off
        idx.append(ix)
        ptr.append(z['indptr'][1:] + ptr[-1][-1])
        off += len(z['X'])
    if n is None:
        return None
    ptr, idx = np.concatenate(ptr), np.concatenate(idx)
    cnt = np.diff(ptr)
    val = np.repeat(1.0 / np.maximum(cnt, 1), cnt).astype(np.float32)
    A2 = torch.sparse_csr_tensor(torch.as_tensor(ptr), torch.as_tensor(idx), torch.as_tensor(val),
                                 size=(len(ptr) - 1, n + off))
    return torch.as_tensor(np.vstack(Xs)), torch.as_tensor(np.vstack(Ms)), A2, torch.as_tensor(np.concatenate(tg))


def forward_extra(net, X, A, e):
    # the forward of src\final\sage.SageNet on the clean graph, with the extra nodes beside it
    Xe, Me, A2, tg = e
    c1, c2 = net.conv1, net.conv2
    h = torch.cat([c1(X, A), c1.lin_l(Me) + c1.lin_r(Xe)])
    h = F.dropout(F.relu(h), 0.3, net.training)
    hc = h[:len(X)]
    he = c2.lin_l(A2 @ h) + c2.lin_r(h[len(X):][tg])
    h2 = F.dropout(F.relu(torch.cat([c2(hc, A), he])), 0.3, net.training)
    o = net.lin(h2)
    return o[:len(X)], o[len(X):]


def main():
    name, seed, device, threads, aug = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), sys.argv[5]
    runs = [] if sys.argv[6] == 'none' else sys.argv[6].split(',')
    epochs = int(sys.argv[sys.argv.index('--epochs') + 1]) if '--epochs' in sys.argv else 200
    pilot = '--pilot' in sys.argv
    out = os.path.join(REVIEW, 'sage', name)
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
    extra, n_add = {}, 0
    for t in range(1, 31):
        e = load_extra(aug, runs, t)
        if e is not None:
            extra[t] = e
            n_add += len(e[3])
    fit = split == 'fit'
    w1 = float((fit & (y == 0)).sum()) / float((fit & (y == 1)).sum() + n_add)
    w = torch.tensor([1.0, w1], device=device)
    print(f'seed {seed}, device {device}, {threads} threads; data loaded in {time.time() - t0:.0f} s; class weights '
          f'1 / {w1:.6f}; fit {fit.sum()} val {(split == "val").sum()} test {(split == "test").sum()} rows', flush=True)
    print(f'added attacked addresses {n_add} in {len(extra)} steps ({runs})', flush=True)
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
            if t in extra:
                out_c, out_x = forward_extra(net, X, A, extra[t])
                o, yl = torch.cat([out_c[nd], out_x]), torch.cat([yy, torch.ones(len(out_x), dtype=yy.dtype, device=device)])
            else:
                o, yl = net(X, A)[nd], yy
            loss = F.cross_entropy(o, yl, weight=w)
            loss.backward()
            opt.step()
            sw = float(w[yl].sum())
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
            'class_weight_illicit': w1, 'added_nodes': n_add, 'runs': runs, 'seconds_total': time.time() - t0, 'torch': torch.__version__}
    json.dump(info, open(os.path.join(out, 'info.json'), 'w'), indent=1)
    print(info, flush=True)


if __name__ == '__main__':
    main()

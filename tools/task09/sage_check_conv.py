# -*- coding: utf-8 -*-
# Task 9, step 1: check that SAGEConv on the sparse CSR adjacency gives the same output and the same gradients as
# SAGEConv on a plain edge_index (step 14, random weights, seed 1).
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\src')
from final.common import SAGE  # noqa: E402
import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import torch  # noqa: E402
from final.sage import SageNet, load_scaler, load_step, scale, torch_adj  # noqa: E402

torch.manual_seed(1)
C = sp.load_npz(os.path.join(SAGE, 'graphs', 'step_14.npz'))
X = torch.as_tensor(scale(load_step(14)['Xaddr'], *load_scaler()))
net = SageNet().eval()
coo = C.tocoo()
ei = torch.as_tensor(np.vstack([coo.row, coo.col]).astype(np.int64))
grads = []
for A in (torch_adj(C), ei):
    net.zero_grad()
    o = net(X, A)
    o.square().mean().backward()
    grads.append((o.detach(), [p.grad.clone() for p in net.parameters()]))
print('max |output diff|', float((grads[0][0] - grads[1][0]).abs().max()))
print('max relative grad diff', max(float((a - b).abs().max() / b.abs().max()) for a, b in zip(grads[0][1], grads[1][1])))

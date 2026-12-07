# -*- coding: utf-8 -*-
# Task 6, step 3 (part 1): load the task-4 causal SGNN model (validation-selected epoch 10) and reproduce the task-4
# P2 test predictions using SGNN's OWN data loaders (built from baseline\SGNN_attack, a read-only copy of
# SGNN_causal with a data junction). This validates that the saved weights, the forward pass and the decision rule
# (argmax over the two class logits = prob_illicit >= 0.5) are handled correctly, before any from-edges rebuild.
# Compares per-row prob_illicit (within 1e-6) and the hard prediction against the saved prediction file
#   results\...\..._pred_val_loss_e10_test.csv
# Output: prints a summary; writes tools\task06\out\clean_check_loaders.csv (refuses to overwrite).
import os
import sys

os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
os.environ.setdefault('SGNN_PROTOCOL', 'P2')

SGNN = r'D:\BitcoinAML_SGNN\baseline\SGNN_attack'
sys.path.insert(0, SGNN)

import numpy as np
import pandas as pd
import torch

OUT = r'D:\BitcoinAML_SGNN\tools\task06\out'
os.makedirs(OUT, exist_ok=True)
OUT_CSV = os.path.join(OUT, 'clean_check_loaders.csv')
if os.path.exists(OUT_CSV):
    sys.exit(f'refusing to run: {OUT_CSV} exists')

RESULTS = os.path.join(SGNN, 'results', 'addr', 'SGNN_addr_att')
SUB = '128128_128128_128128_128_12864_t3549_sTrue5.0_f1r1_P2tr1-30v31-34_val_loss'
STEM = 'd0.3b1_t1000_112819262641st_0edge_cw0.50.5l0.0010.2e100'
# the model weights live in SGNN_causal (read only); SGNN_attack\results is empty
PTH = os.path.join(r'D:\BitcoinAML_SGNN\baseline\SGNN_causal', 'results', 'addr', 'SGNN_addr_att', 'paras', SUB,
                   f'{STEM}_10.pth')
PRED = os.path.join(r'D:\BitcoinAML_SGNN\baseline\SGNN_causal', 'results', 'addr', 'SGNN_addr_att', 'results', SUB,
                    f'{STEM}_pred_val_loss_e10_test.csv')

from train.train_config import creat_SGNN_addr_att, device, periods, rs_NP_ratio  # noqa: E402
from dataloader.hetero_loader import get_hetero_train_val_test_loader  # noqa: E402
from dataloader.hyper_loader import get_hyper_train_val_test_loader  # noqa: E402

print(f'device {device}, periods {periods}', flush=True)
model = creat_SGNN_addr_att()
state = torch.load(PTH, map_location=device)
model.load_state_dict(state['model'])
model.to(device)
model.eval()
print(f'loaded {PTH}', flush=True)

_, _, hetero_test = get_hetero_train_val_test_loader(rs_NP_ratio)
_, _, hyper_test = get_hyper_train_val_test_loader()
first_step = periods['test'][0]
rows = []
with torch.no_grad():
    for i in range(len(hetero_test)):
        hd = hetero_test[i].to(device)
        yd = hyper_test[i].to(device)
        mask = hd['address'].test_mask
        out = model(hetero_data=hd, hyper_data=yd)[mask]
        prob = torch.softmax(out, dim=1)[:, 1].detach().cpu().numpy()
        pred = out.argmax(dim=1).detach().cpu().numpy()
        ridx = torch.where(mask)[0].detach().cpu().numpy()
        y = hd['address'].y[mask].detach().cpu().numpy()
        rows.append(pd.DataFrame({'time_step': first_step + i, 'row': ridx, 'y': y,
                                  'prob_illicit': prob, 'pred': pred}))
mine = pd.concat(rows, ignore_index=True)
ref = pd.read_csv(PRED)
print(f'my rows {len(mine)}, ref rows {len(ref)}', flush=True)

m = mine.merge(ref, on=['time_step', 'row'], suffixes=('_mine', '_ref'))
assert len(m) == len(ref) == len(mine), f'row mismatch: merged {len(m)}'
dprob = np.abs(m['prob_illicit_mine'].values - m['prob_illicit_ref'].values)
dpred = (m['pred_mine'].values != m['pred_ref'].values).sum()
dy = (m['y_mine'].values != m['y_ref'].values).sum()
print(f'rows compared {len(m)}')
print(f'max |prob diff| {dprob.max():.3e}, mean {dprob.mean():.3e}')
print(f'prediction mismatches {int(dpred)}; label mismatches {int(dy)}')
m.to_csv(OUT_CSV, index=False)
ok = dprob.max() < 1e-6 and dpred == 0 and dy == 0
print(f'CLEAN CHECK (loaders): {"PASS" if ok else "FAIL"}', flush=True)

# -*- coding: utf-8 -*-
# Task 3: P1 predictions of the task 2 SGNN model (no retraining). Loads the saved epoch-47 model of the task 2
# run (SGNN_work results, read only), builds the P1 graphs with the SGNN_temporal loader (SGNN_PROTOCOL=P1,
# identical masks to SGNN_work), and writes P(illicit) for every P1 test row, so that AUPRC can be computed.
# Usage: python -B p1_inference.py <out_csv>
import os
import sys
import time

os.environ['SGNN_PROTOCOL'] = 'P1'
SGNN_TEMPORAL = r'D:\BitcoinAML_SGNN\baseline\SGNN_temporal'
MODEL_PATH = (r'D:\BitcoinAML_SGNN\baseline\SGNN_work\results\addr\SGNN_addr_att\paras'
              r'\128128_128128_128128_128_12864_t149_sTrue5.0_f1r1'
              r'\d0.3b1_t1000_112819262641st_0edge_cw0.50.5l0.0010.2e100_47.pth')
out_csv = os.path.abspath(sys.argv[1])
sys.path.insert(0, SGNN_TEMPORAL)
os.chdir(os.path.join(SGNN_TEMPORAL, 'train'))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from dataloader.hetero_loader import get_hetero_train_val_test_loader
from dataloader.hyper_loader import get_hyper_train_val_test_loader
from train.train_config import creat_SGNN_addr_att, criterion_weight, device, rs_NP_ratio
from utils.criterion_utils import get_indicators

t0 = time.time()
hetero_train, hetero_val, hetero_test = get_hetero_train_val_test_loader(rs_NP_ratio)
hyper_train, hyper_val, hyper_test = get_hyper_train_val_test_loader()
assert len(hetero_val) == 0 and len(hetero_test) == 49
print(f'loaders built in {time.time() - t0:.1f} s', flush=True)

model = creat_SGNN_addr_att()
model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu')['model'])
model.to(device)
model.eval()
criterion = torch.nn.CrossEntropyLoss(weight=torch.FloatTensor(criterion_weight)).to(device)

rows = []
loss_sum, n = 0.0, 0
with torch.no_grad():
    for i in range(len(hetero_test)):
        # move a copy to the GPU so that the CPU graphs are not kept on the device
        h = hetero_test[i].clone().to(device)
        g = hyper_test[i].clone().to(device)
        mask = h['address'].test_mask
        out = model(hetero_data=h, hyper_data=g)[mask]
        y = h['address'].y[mask]
        loss_sum += criterion(out, y).item() * y.size()[0]
        n += y.size()[0]
        rows.append(pd.DataFrame({'time_step': i + 1, 'row': torch.where(mask)[0].cpu().numpy(),
                                  'y': y.cpu().numpy(), 'prob_illicit': torch.softmax(out, 1)[:, 1].cpu().numpy(),
                                  'pred': out.argmax(1).cpu().numpy()}))
        del h, g
preds = pd.concat(rows, ignore_index=True)
preds.to_csv(out_csv, index=False)
acc, precision, recall, F1, AUC = get_indicators(preds['y'].to_numpy(), preds['pred'].to_numpy())
print(f'P1 test rows {len(preds)}, illicit {int(preds["y"].sum())}')
print(f'test loss {loss_sum / n:.6f}, precision {precision[1]:.6f}, recall {recall[1]:.6f}, F1 {F1[1]:.6f}, '
      f'accuracy {acc:.6f}, AUC(hard) {AUC:.6f}, AUPRC {average_precision_score(preds["y"], preds["prob_illicit"]):.6f}')
print(f'peak GPU memory allocated {torch.cuda.max_memory_allocated() / 1024 ** 2:.1f} MiB; {time.time() - t0:.1f} s')

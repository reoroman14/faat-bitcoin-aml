# -*- coding: utf-8 -*-
# Task 2, step 6: summarise the results files shipped with SGNN (results/addr/SGNN_addr_att in SGNN_original)
# and, if given, a per-epoch results CSV from our own run, using the code's model-selection rule
# (epoch with minimum test loss).
# Usage: python shipped_results.py [our_results_csv]
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

BASE = r'D:\BitcoinAML_SGNN\baseline\SGNN_original\results\addr\SGNN_addr_att'
COLS = ['epoch', 'test_loss', 'test_acc', 'test_precision_pos', 'test_recall_pos', 'test_F1_pos', 'test_AUC']


def summarise_epochs(path, label):
    df = pd.read_csv(path)
    best = df.loc[df['test_loss'].idxmin()]
    last = df.iloc[-1]
    print(f'== {label}: {path}')
    print(f'epochs: {len(df)}')
    print('best epoch (minimum test loss):')
    print(best[COLS].to_string())
    print('last epoch:')
    print(last[COLS].to_string())
    print('epoch with maximum test F1 (for reference only, not the code rule):')
    print(df.loc[df['test_F1_pos'].idxmax()][COLS].to_string())


summarise_epochs(BASE + r'\results\now\SGNN.csv', 'shipped per-epoch results')

for part in ['train', 'test']:
    df = pd.read_csv(BASE + rf'\paras\now\SGNN\addr_analysis_{part}.csv')
    y = df['class'].astype(int).to_numpy()
    p = df['class_pred'].astype(int).to_numpy()
    print(f'== shipped addr_analysis_{part}.csv: rows {len(df)}, illicit {int((y == 1).sum())}, licit {int((y == 0).sum())}, '
          f'time steps {df["Time step"].nunique()}')
    print(f'accuracy {accuracy_score(y, p):.6f}, precision(illicit) {precision_score(y, p):.6f}, '
          f'recall(illicit) {recall_score(y, p):.6f}, F1(illicit) {f1_score(y, p):.6f}, AUC {roc_auc_score(y, p):.6f}')
    counts = df.groupby('Time step').size()
    print('rows per time step: ' + ' '.join(str(int(c)) for c in counts.to_numpy()))

if len(sys.argv) > 1:
    summarise_epochs(sys.argv[1], 'our run')

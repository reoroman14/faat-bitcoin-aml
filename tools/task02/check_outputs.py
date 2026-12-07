# -*- coding: utf-8 -*-
# Task 2, step 3: report size and row count of the output files of one preprocessing step.
# Usage: python check_outputs.py <step_number>
# Rows are data rows (lines minus the header line) for CSV files; npz files are listed with their arrays.
import json
import os
import sys

import numpy as np

DATA = r'D:\BitcoinAML_SGNN\baseline\SGNN_work\data'
OUTPUTS = {
    1: ['process/input_sent_value.csv', 'process/output_recevied_value.csv'],
    2: ['process/input_sent_value_new.csv', 'process/output_recevied_value_new.csv'],
    3: ['txs_classes_new.csv'],
    4: ['txs_time_new.csv', 'txs_features_new.csv', 'txs_edgelist_new.csv'],
    5: ['AddrTxValue_edgelist.csv', 'TxAddrValue_edgelist.csv'],
    6: ['AddrAddr_edgelist_new.csv'],
    7: ['wallets_features_with_tx_features.csv'],
    8: ['wallets_features_with_tx_features_mean.csv'],
    9: ['np/addr0_tx_mean/addr_feature_np_list.npz', 'np/addr0_tx_mean/addr_class_np_list.npz',
        'np/addr0_tx_mean/tx_np_list.npz', 'np/addr0_tx_mean/hyperedge_np_list.npz',
        'np/addr0_tx_mean/addr_edge_np_list.npz', 'np/addr0_tx_mean/idx_np_list.npz',
        'np/addr0_tx_mean/time_step_size.csv'],
}


def count_lines(path):
    # Count newline characters in 16 MB blocks
    n = 0
    with open(path, 'rb') as f:
        while True:
            block = f.read(1 << 24)
            if not block:
                break
            n += block.count(b'\n')
    return n


def main():
    step = int(sys.argv[1])
    for rel in OUTPUTS[step]:
        path = os.path.join(DATA, rel)
        info = {'step': step, 'file': rel, 'exists': os.path.exists(path)}
        if info['exists']:
            info['bytes'] = os.path.getsize(path)
            if rel.endswith('.csv'):
                info['rows'] = count_lines(path) - 1
                with open(path, 'r', encoding='utf-8') as f:
                    header = f.readline().strip().split(',')
                info['n_columns'] = len(header)
                info['header_first'] = header[:6]
            else:
                data = np.load(path, allow_pickle=True)
                info['arrays'] = {k: list(data[k].shape) for k in data.files}
        print('[check] ' + json.dumps(info), flush=True)


if __name__ == '__main__':
    main()

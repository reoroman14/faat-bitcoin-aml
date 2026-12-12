# -*- coding: utf-8 -*-
# Task 20: run one attack against one model on a list of rows (greedy for FAAT training, S1 / S2 for robustness), with a donor rule.
# This is tools\task19\run19.py, imported unchanged; only its output folders are set to data\v20 and the task-20 models are added to the
# registry (tools\task20\t20.py). Both happen at import, so the worker processes (spawned on Windows) see them too.
# Usage: python run20.py <run> <model key> <greedy|S1|S2> <targets.csv> <workers> [--K 5,10] [--donor D1|D4] [--rows n]
# Output: data\v20\attacks\<run>\ (attacks.csv, edges.csv, donors.csv, rows.npz). Refuses to overwrite.
import os
import sys

sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task20')
import t20  # noqa: E402,F401
import run19  # noqa: E402

run19.ATTACKS19 = t20.ATTACKS20
run19.WORK19 = t20.WORK20

if __name__ == '__main__':
    os.makedirs(t20.ATTACKS20, exist_ok=True)
    run19.main()

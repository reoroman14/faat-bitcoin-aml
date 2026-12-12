# -*- coding: utf-8 -*-
# Task 21: run one attack against one model on a list of rows (greedy for FAAT round 2, S1 / S2 for robustness), with a donor rule.
# This is tools\task19\run19.py, imported unchanged, as in task 20 (tools\task20\run20.py); only its output folders are set to data\v21
# and the task-21 models are added to the registry (tools\task21\t21.py). Both happen at import, so the worker processes (spawned on
# Windows) see them too.
# Usage: python run21.py <run> <model key> <greedy|S1|S2> <targets.csv> <workers> [--K 5,10] [--donor D1|D4] [--rows n]
# Output: data\v21\attacks\<run>\ (attacks.csv, edges.csv, donors.csv, rows.npz). Refuses to overwrite.
import os
import sys

os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True
sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task21')
import t21  # noqa: E402,F401
import run19  # noqa: E402

run19.ATTACKS19 = t21.ATTACKS21
run19.WORK19 = t21.WORK21

if __name__ == '__main__':
    os.makedirs(t21.ATTACKS21, exist_ok=True)
    run19.main()

# -*- coding: utf-8 -*-
# Task 12: list of every protected file (path, size, mtime), as tools\task11\protected_manifest.py, with the task-11 files of
# data\v13 added. Usage: python protected_manifest.py <out> | --compare <a> <b>
import glob
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task10')
import protected_manifest as P  # noqa: E402

V13 = r'D:\BitcoinAML_SGNN\data\v13'
TASK11 = ('attack_costs.csv', 'attack_example.json', 'attack_example.md', 'compute_cost.csv', 'gpu_errors_by_run.csv', 'stable_drift.csv',
          'threshold_sensitivity.csv')
P.NAMES += ['src/review', 'data/review']
if sys.argv[1] != '--compare':
    assert all(os.path.exists(os.path.join(V13, f)) for f in TASK11)
_walk = os.walk
P.os.walk = lambda d: _walk(d) if d != V13 else iter([(V13, [], list(TASK11))])
_dirs = P.dirs
P.dirs = lambda: sorted(_dirs() + [V13])
P.main()

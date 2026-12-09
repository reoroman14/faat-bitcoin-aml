# -*- coding: utf-8 -*-
# Task 14: list (relative path, size, mtime) of every file in the protected folders. Imports tools\task10\protected_manifest.py
# (unchanged) with the folder list of task 13 plus data\v14 and tools\task13.
# Usage: python protected_manifest.py <out> | --compare <a> <b>
import glob
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task10')
import protected_manifest as P  # noqa: E402

P.NAMES = ['src', 'tools/task13'] + [f'data/{d}' for d in ('causal_features', 'attacks', 'attacks_task06', 'rse', 'robust', 'final',
                                                           'review', 'v13', 'v14')]
_dirs = P.dirs


def dirs():
    d = _dirs() + [x for x in glob.glob(os.path.join(P.ROOT, '*_original')) if os.path.isdir(x)]
    return sorted(set(d))


P.dirs = dirs
P.main()

# -*- coding: utf-8 -*-
# Task 11: list of every protected file (path, size, mtime), as tools\task10\protected_manifest.py, with src\review and
# data\review added. Usage: python protected_manifest.py <out> | --compare <a> <b>
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task10')
import protected_manifest as P  # noqa: E402

P.NAMES += ['src/review', 'data/review']
P.main()

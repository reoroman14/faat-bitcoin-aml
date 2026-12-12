# -*- coding: utf-8 -*-
# Task 21: list (relative path, size, mtime) of every file in the protected folders. Runs tools\task10\protected_manifest.py (imported,
# unchanged) with the task-21 folder list: src, every data folder and file except data\v21 (data\v20 is now protected), every tools\task* folder except tools\task21 (tools\task20 is now protected),
# every *_original folder (root and data), every baseline folder and every paper* folder.
# Usage: python protected_manifest.py <out.csv> | --compare <a> <b>
import glob
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, r'D:\BitcoinAML_SGNN\tools\task10')
import protected_manifest as P  # noqa: E402

R = P.ROOT


def dirs():
    d = [os.path.join(R, 'src')]
    d += [x for x in glob.glob(os.path.join(R, 'data', '*')) if os.path.isdir(x) and os.path.basename(x) != 'v21']
    d += [x for x in glob.glob(os.path.join(R, 'tools', 'task*')) if os.path.isdir(x) and os.path.basename(x) != 'task21']
    d += [x for x in glob.glob(os.path.join(R, '*_original')) if os.path.isdir(x)]
    d += [x for x in glob.glob(os.path.join(R, 'paper*')) if os.path.isdir(x)]
    d += [x for x in glob.glob(os.path.join(R, 'baseline*')) if os.path.isdir(x)]
    return sorted(set(d))


_walk = os.walk


def walk(top, *a, **k):
    # the loose files directly in data\ are listed with the first data folder
    yield from _walk(top, *a, **k)
    if os.path.dirname(top) == os.path.join(R, 'data') and top == min(x for x in dirs() if os.path.dirname(x) == os.path.join(R, 'data')):
        yield os.path.join(R, 'data'), [], [f for f in os.listdir(os.path.join(R, 'data')) if os.path.isfile(os.path.join(R, 'data', f))]


P.dirs = dirs
os.walk = walk
P.main()

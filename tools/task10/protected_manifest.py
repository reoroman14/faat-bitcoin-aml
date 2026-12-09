# -*- coding: utf-8 -*-
# Task 10: list (relative path, size, mtime) of every file in the protected folders, to show at the end of the task that
# none of them changed. Copy of tools\task09\protected_manifest.py; changes: the folder list is found by name (every
# paper* folder, every baseline folder, src and data of tasks 4-9, every *_original folder) and __pycache__ is listed too.
# Usage: python protected_manifest.py <out.csv>            write the manifest (refuses to overwrite)
#        python protected_manifest.py --compare <a> <b>    compare two manifests
import csv
import glob
import os
import sys

ROOT = r'D:\BitcoinAML_SGNN'
NAMES = ['src/features', 'src/attack', 'src/attack2', 'src/rse', 'src/robust', 'src/final', 'data/causal_features',
         'data/attacks', 'data/attacks_task06', 'data/rse', 'data/robust', 'data/final']


def dirs():
    out = [os.path.join(ROOT, *n.split('/')) for n in NAMES]
    for p in ('paper*', os.path.join('baseline', '*'), os.path.join('data', '*_original')):
        out += [d for d in glob.glob(os.path.join(ROOT, p)) if os.path.isdir(d)]
    return sorted(set(out))


def main():
    if sys.argv[1] == '--compare':
        a, b = [{r[0]: r[1:] for r in csv.reader(open(p, encoding='utf-8'))} for p in sys.argv[2:4]]
        diff = [k for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]
        print(f'{len(a)} files before, {len(b)} after, {len(diff)} differ')
        for k in diff[:50]:
            print(k, a.get(k), b.get(k))
        return
    out = sys.argv[1]
    if os.path.exists(out):
        sys.exit(f'refusing to run: {out} exists')
    rows = []
    for d in dirs():
        for dp, dn, fn in os.walk(d):
            dn[:] = [x for x in dn if not os.path.isjunction(os.path.join(dp, x))]
            for f in fn:
                st = os.stat(os.path.join(dp, f))
                rows.append((os.path.relpath(os.path.join(dp, f), ROOT), st.st_size, st.st_mtime_ns))
    rows.sort()
    with open(out, 'w', encoding='utf-8', newline='') as fh:
        csv.writer(fh).writerows(rows)
    print(len(rows), 'files in', len(dirs()), 'folders')


if __name__ == '__main__':
    main()

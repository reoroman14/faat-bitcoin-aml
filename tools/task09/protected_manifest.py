# -*- coding: utf-8 -*-
# Task 9: list (relative path, size, mtime) of every file in the protected folders, to show at the end of the task
# that none of them changed. __pycache__ folders are skipped. Refuses to overwrite.
# Usage: python protected_manifest.py <out.csv>            write the manifest
#        python protected_manifest.py --compare <a> <b>    compare two manifests
import csv
import os
import sys

ROOT = r'D:\BitcoinAML_SGNN'
DIRS = ['paper', 'paper_v8', r'baseline\SGNN_original', r'baseline\SGNN_work', r'baseline\SGNN_temporal',
        r'baseline\SGNN_causal', r'baseline\SGNN_attack', r'src\features', r'src\attack', r'src\attack2', r'src\rse',
        r'src\robust', r'data\causal_features', r'data\attacks', r'data\attacks_task06', r'data\rse', r'data\robust',
        r'data\BigQuery_original', r'data\EllipticPlusPlus_original', r'data\Kaggle_txId2hash_original']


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
    for d in DIRS:
        for dp, dn, fn in os.walk(os.path.join(ROOT, d)):
            dn[:] = [x for x in dn if x != '__pycache__' and not os.path.isjunction(os.path.join(dp, x))]
            for f in fn:
                st = os.stat(os.path.join(dp, f))
                rows.append((os.path.relpath(os.path.join(dp, f), ROOT), st.st_size, st.st_mtime_ns))
    rows.sort()
    with open(out, 'w', encoding='utf-8', newline='') as fh:
        csv.writer(fh).writerows(rows)
    print(len(rows), 'files')


if __name__ == '__main__':
    main()

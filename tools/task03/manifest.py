# -*- coding: utf-8 -*-
# Task 3: write a manifest (relative path, size, mtime, SHA-256 for files < 50 MB) of a folder,
# used to prove that baseline\SGNN_work is not changed by task 3.
# Usage: python manifest.py <folder> <output_csv>
import hashlib
import os
import sys

root, out = sys.argv[1], sys.argv[2]
rows = []
for dirpath, dirnames, filenames in os.walk(root):
    # skip byte-code caches, which Python may rewrite on import
    dirnames[:] = [d for d in dirnames if d != '__pycache__']
    for fn in filenames:
        p = os.path.join(dirpath, fn)
        st = os.stat(p)
        sha = ''
        if st.st_size < 50 * 1024 * 1024:
            with open(p, 'rb') as f:
                sha = hashlib.sha256(f.read()).hexdigest()
        rows.append((os.path.relpath(p, root), st.st_size, int(st.st_mtime), sha))
rows.sort()
with open(out, 'w', encoding='utf-8') as f:
    f.write('path,size,mtime,sha256\n')
    for r in rows:
        f.write(f'"{r[0]}",{r[1]},{r[2]},{r[3]}\n')
print(f'{len(rows)} files, {sum(r[1] for r in rows)} bytes -> {out}')

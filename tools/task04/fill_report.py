# -*- coding: utf-8 -*-
# Task 4, step 7: replace the [[...]] placeholders of reports\task_04_report.md with the tables of
# tools\task04\out\md_tables.md, tools\task04\out\affected_rows.csv and the texts in tools\task04\out\report_texts\*.md.
# Refuses to run if no placeholder is left (so it cannot overwrite a finished report twice).
import os
import re

import pandas as pd

ROOT = r'D:\BitcoinAML_SGNN'
OUT = os.path.join(ROOT, 'tools', 'task04', 'out')
REP = os.path.join(ROOT, 'reports', 'task_04_report.md')

with open(os.path.join(OUT, 'md_tables.md'), encoding='utf-8') as f:
    md = f.read()
# split md_tables.md into its "## name" sections
sections = {}
for block in re.split(r'^## ', md, flags=re.M)[1:]:
    name, body = block.split('\n', 1)
    sections[name.strip()] = body.strip()

a = pd.read_csv(os.path.join(OUT, 'affected_rows.csv'))
rows = ['| P2 period | labelled rows | rows whose wallet features change | share | illicit rows | illicit rows that change |',
        '|---|---|---|---|---|---|']
for r in a.itertuples(index=False):
    v = list(r)
    rows.append(f'| {v[0]} | {v[1]:,} | {v[2]:,} | {100 * v[3]:.2f} % | {v[4]:,} | {v[5]:,} |')

fill = {'VALIDATION_TABLE': sections['validation table'],
        'VALIDATION_EXAMPLES': sections['validation examples'],
        'CAUSAL_PER_STEP': 'Per step (`data\\causal_features\\causal_build_per_step.csv`):\n\n' + sections['causal per step'],
        'AFFECTED_ROWS': '\n'.join(rows),
        'SUMMARY_TABLE': sections['summary (transposed)'],
        'ALL_GROUPS': sections['all groups, more metrics'],
        'PER_STEP': sections['per step']}
tdir = os.path.join(OUT, 'report_texts')
for fn in os.listdir(tdir):
    with open(os.path.join(tdir, fn), encoding='utf-8') as f:
        fill[os.path.splitext(fn)[0]] = f.read().strip()

with open(REP, encoding='utf-8') as f:
    rep = f.read()
keys = re.findall(r'\[\[([A-Z_]+)\]\]', rep)
assert keys, 'no placeholder left'
missing = [k for k in keys if k not in fill]
assert not missing, f'no text for {missing}'
for k in keys:
    rep = rep.replace(f'[[{k}]]', fill[k])
with open(REP, 'w', encoding='utf-8') as f:
    f.write(rep)
print(f'filled {len(keys)} placeholders: {keys}')

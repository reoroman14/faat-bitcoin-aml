# -*- coding: utf-8 -*-
# Task 4, step 7: re-render the "causal per step" table of reports\task_04_report.md with integer counts
# (make_md_tables.py printed them as floats because DataFrame.iterrows upcasts mixed rows).
import pandas as pd

REP = r'D:\BitcoinAML_SGNN\reports\task_04_report.md'
c = pd.read_csv(r'D:\BitcoinAML_SGNN\data\causal_features\causal_build_per_step.csv')
cols = list(c.columns)
new = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
for row in c.itertuples(index=False):
    new.append('| ' + ' | '.join(f'{v:.2f}' if k == 'seconds' else f'{int(v):,}' for k, v in zip(cols, row)) + ' |')
with open(REP, encoding='utf-8') as f:
    lines = f.read().split('\n')
start = lines.index('| ' + ' | '.join(cols) + ' |')
end = start
while end < len(lines) and lines[end].startswith('|'):
    end += 1
assert end - start == len(c) + 2, (start, end)
lines[start:end] = new
with open(REP, 'w', encoding='utf-8') as f:
    f.write('\n'.join(lines))
print(f'replaced {end - start} lines; total rows {c["rows"].sum():,}, later activity {c["rows_with_later_activity"].sum():,}')

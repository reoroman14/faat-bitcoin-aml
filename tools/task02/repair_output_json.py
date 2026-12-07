# -*- coding: utf-8 -*-
# Task 2, step 2d: repair the malformed lines of output_recevied_value.json.
# The malformed lines are multisig outputs whose address list lost its JSON brackets, e.g.
#   "output_address":"A","B","C","output_value":7800
# They are repaired to a JSON array, which is what BigQuery exports for ARRAY<STRING>:
#   "output_address":["A","B","C"],"output_value":7800
# pd.read_json then gives a Python list, to_csv writes "['A', 'B', 'C']", and
# get_received_value() strips the brackets and quotes, which is the behaviour the authors coded.
# Usage: python repair_output_json.py <original_json> <repaired_json> <report_txt>
import json
import re
import sys

src_path, dst_path, report_path = sys.argv[1], sys.argv[2], sys.argv[3]

# Pattern: the output_address value followed by one or more extra quoted strings before output_value
pattern = re.compile(r'"output_address":("[^"]*"(?:,"[^"]*")+),"output_value"')

repaired = []
n_lines = 0
with open(src_path, 'r', encoding='utf-8', newline='') as fin, \
        open(dst_path, 'w', encoding='utf-8', newline='') as fout:
    for line_no, line in enumerate(fin, 1):
        n_lines += 1
        body = line.rstrip('\n')
        try:
            json.loads(body)
            fout.write(line)
            continue
        except json.JSONDecodeError:
            pass
        new_body, n_sub = pattern.subn(r'"output_address":[\1],"output_value"', body)
        # Each repaired line must contain exactly one substitution and must parse afterwards
        assert n_sub == 1, f'line {line_no}: pattern not found'
        obj = json.loads(new_body)
        assert isinstance(obj['output_address'], list)
        repaired.append((line_no, body, new_body))
        fout.write(new_body + ('\n' if line.endswith('\n') else ''))

# Check that every line of the repaired file is valid JSON
with open(dst_path, 'r', encoding='utf-8') as f:
    for line_no, line in enumerate(f, 1):
        json.loads(line)

with open(report_path, 'w', encoding='utf-8') as rep:
    rep.write(f'lines read: {n_lines}\nlines repaired: {len(repaired)}\n')
    for line_no, old, new in repaired:
        rep.write(f'\nline {line_no}\nOLD: {old}\nNEW: {new}\n')
print(f'lines read: {n_lines}, lines repaired: {len(repaired)}')

#!/bin/bash
# Task 14 pilot: 5 rows per part
cd /d/BitcoinAML_SGNN
export PYTHONDONTWRITEBYTECODE=1
PY=venv/Scripts/python.exe
for x in "p1_v2r2 v2r2 1" "p2_v2r2 v2r2 2" "p3_v2r2 v2r2 3" "p3_csxgb csxgb 3"; do
  set -- $x
  $PY tools/task14/run14.py pilot_$1 $2 $3 5 --rows 5
done

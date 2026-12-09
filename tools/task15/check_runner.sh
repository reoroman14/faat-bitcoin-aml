#!/bin/bash
# Task 15: does the runner reproduce saved attacks on V2_r2 alone? Small runs, compared by check_runner.py.
cd /d/BitcoinAML_SGNN
export PYTHONDONTWRITEBYTECODE=1
for x in "S1 100" "S2 100" "S3 100" "wide 30" "S4 8" "p1 6" "p2 10" "p3 6"; do
  set -- $x
  venv/Scripts/python.exe -B tools/task15/run15.py check_v2r2_$1 v2r2 $1 data/v15/subset.csv 8 --rows $2 > logs/task15_check_v2r2_$1.log 2>&1
  tail -1 logs/task15_check_v2r2_$1.log
done

#!/bin/bash
# Task 14: all full runs, one after the other: part 1, part 2, part 3 (V2_r2 alone, then CS-XGB). Last number = worker processes.
cd /d/BitcoinAML_SGNN
export PYTHONDONTWRITEBYTECODE=1
for x in "p1_v2r2 v2r2 1 5" "p2_v2r2 v2r2 2 6" "p3_v2r2 v2r2 3 6" "p3_csxgb csxgb 3 6"; do
  set -- $x
  echo "$(date +%T) start $1"
  venv/Scripts/python.exe tools/task14/run14.py $1 $2 $3 $4 > logs/task14_$1.log 2>&1
  echo "$(date +%T) end   $1, exit code $?; $(tail -1 logs/task14_$1.log)"
done

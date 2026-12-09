#!/bin/bash
# Task 15, step 1: FAAT rounds 3 and 4. Last number = worker processes. Stops at the first error.
cd /d/BitcoinAML_SGNN
export PYTHONDONTWRITEBYTECODE=1
set -e
PY="venv/Scripts/python.exe -B"
run() { echo "$(date +%T) start $1"; $PY tools/task15/run15.py "$@" > logs/task15_$1.log 2>&1; echo "$(date +%T) end $1: $(tail -1 logs/task15_$1.log)"; }
for r in 3 4; do
  m=v2r2; [ $r = 4 ] && m=v2x3
  [ $r = 4 ] && $PY tools/task15/train15.py targets 4 2>&1 | tee logs/task15_targets4.log
  run x${r}_fit $m greedy data/v16/targets/x${r}_fit.csv 10 --K 5,10 --chunk 8
  run x${r}_val $m greedy data/v16/targets/x${r}_val.csv 10 --K 5,10 --chunk 8
  run x${r}_beam $m p2w8 data/v16/targets/x${r}_beam.csv 10
  $PY tools/task15/train15.py fit $r > logs/task15_fit$r.log 2>&1
  echo "$(date +%T) V2_x$r trained"
done
